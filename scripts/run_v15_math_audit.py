import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark.evaluator import _score_item
from causal.local_intervention import make_additive_local_hook
from models.guppy.loader import format_chatml, generate_reply, load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"
MORB_V2 = DATA_DIR / "validated_models" / "MorbLM_v0.2_LASER_win.pt"
if not MORB_V2.exists():
    MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"

LAYER_IDX = 3
KL_BUDGET = 0.004
DELTA_MARGIN = 0.05

def item_hash(it: dict) -> str:
    return hashlib.sha256((it["prompt"] + "|" + it["expected"]).encode("utf-8")).hexdigest()[:12]

def main():
    print("🧮 [v1.5 / Етап 1] Запуск Mathematical Audit (MorbLM v0.2, L3/6)...")
    raw = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    seen, diag = set(), []
    for it in raw:
        if it.get("split") == "diagnostic":
            h = item_hash(it)
            if h not in seen:
                seen.add(h)
                diag.append(it)

    model, cfg, tok, _ = load_guppy(MORB_V2)
    for p in model.parameters():
        p.requires_grad_(False)

    cases = []
    for it in diag:
        ids = tok.encode(format_chatml(it["prompt"])).ids[: cfg.max_seq_len]
        with torch.no_grad():
            out = model(torch.tensor([ids], dtype=torch.long))
            logits0 = (out[0][0, -1, :] if isinstance(out, tuple) else out[0, -1, :]).detach().float()
        rep = generate_reply(model, cfg, tok, it["prompt"], max_new_tokens=36)["text"]
        if _score_item(rep, it["expected"], it.get("eval_method", "contains_keyword")):
            continue
        exp_ids = tok.encode(it["expected"]).ids
        c_tid = exp_ids[0] if exp_ids else 0
        w_tid = int(logits0.argmax().item())
        rank = int((logits0 > logits0[c_tid]).sum().item()) + 1
        if 2 <= rank <= 5:
            margin0 = float(logits0[w_tid].item() - logits0[c_tid].item())
            cases.append({"id": it["id"], "ids": ids, "c_tid": c_tid, "w_tid": w_tid, "m0": margin0, "logits0": logits0})
        if len(cases) == 5:
            break

    jac_rows, vecs = [], []
    eps = 1e-3
    for c in cases:
        cap_h = []
        def _gh(_m, _i, o):
            h = o[0] if isinstance(o, tuple) else o
            h_req = h.detach().clone().requires_grad_(True)
            cap_h.append(h_req)
            return (h_req,) + o[1:] if isinstance(o, tuple) else h_req

        hh = model.blocks[LAYER_IDX].register_forward_hook(_gh)
        with torch.enable_grad():
            o2 = model(torch.tensor([_c["ids"]], dtype=torch.long))
            l_out = o2[0][0, -1, :] if isinstance(o2, tuple) else o2[0, -1, :]
            (l_out[c["c_tid"]] - l_out[c["w_tid"]]).backward()
        hh.remove()
        g = cap_h[0].grad[0, -1, :].detach().float()
        gn = float(g.norm().item())
        u = g / (gn + 1e-12)
        c["u"], c["gn"] = u, gn
        vecs.append(u)

        def eval_m_kl(alpha: float, _u=u, _c=c):
            hk = make_additive_local_hook(_u, alpha, last_token_only=True)
            h_reg = model.blocks[LAYER_IDX].register_forward_hook(hk) if hk is not None else None
            try:
                with torch.no_grad():
                    om = model(torch.tensor([_c["ids"]], dtype=torch.long))
                    lm = (om[0][0, -1, :] if isinstance(om, tuple) else om[0, -1, :]).detach().float()
                m_val = float(lm[_c["w_tid"]].item() - lm[_c["c_tid"]].item())
                kl_val = float(F.kl_div(F.log_softmax(lm, dim=-1), F.softmax(_c["logits0"], dim=-1), reduction="sum").item())
                return m_val, kl_val
            finally:
                if h_reg is not None:
                    h_reg.remove()

        m_plus, _ = eval_m_kl(+eps)
        m_minus, _ = eval_m_kl(-eps)
        fd_slope = (m_minus - m_plus) / (2.0 * eps)
        rel_err = abs(fd_slope - gn) / (gn + 1e-8)
        jac_rows.append({"id": c["id"], "gn": gn, "fd": fd_slope, "rel_err": rel_err, "eval_fn": eval_m_kl})

    U = torch.stack(vecs)
    u_shared_raw = U.mean(dim=0)
    u_shared_hat = u_shared_raw / (u_shared_raw.norm() + 1e-12)
    orth_rows = []
    for c in cases:
        u = c["u"]
        proj_coef = float(torch.dot(u, u_shared_hat).item())
        u_par = proj_coef * u_shared_hat
        u_perp = u - u_par
        dot_err = abs(float(torch.dot(u_par, u_perp).item()))
        pyth_err = abs(float(u.norm().item() ** 2) - (float(u_par.norm().item() ** 2) + float(u_perp.norm().item() ** 2)))
        orth_rows.append({
            "id": c["id"],
            "par_share": round(100.0 * float(u_par.norm().item() ** 2), 2),
            "perp_share": round(100.0 * float(u_perp.norm().item() ** 2), 2),
            "dot_err": dot_err,
            "pyth_err": pyth_err,
        })

    opt_rows = []
    for c, jr in zip(cases, jac_rows):
        eval_fn = jr["eval_fn"]
        a_heur = min(0.45, max(0.15, 1.2 * c["m0"] / c["gn"]))
        m_h, kl_h = eval_fn(a_heur)

        lo, hi = 0.0, 1.0
        best_a, best_m, best_kl = None, c["m0"], 0.0
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            m_mid, kl_mid = eval_fn(mid)
            if m_mid <= -DELTA_MARGIN:
                best_a, best_m, best_kl = mid, m_mid, kl_mid
                hi = mid
            else:
                lo = mid
        feasible = (best_a is not None) and (best_kl <= KL_BUDGET)
        opt_rows.append({
            "id": c["id"], "m0": round(c["m0"], 4),
            "a_heur": round(a_heur, 4), "m_heur": round(m_h, 4), "kl_heur": round(kl_h, 5),
            "a_opt": round(best_a, 4) if best_a is not None else "N/A",
            "m_opt": round(best_m, 4), "kl_opt": round(best_kl, 5),
            "ok_budget": "✅" if feasible else "⚠️ >KL",
        })

    lines = [
        "# 🧮 Звіт v1.5 / Етап 1: Mathematical Audit (`MorbLM v0.2`, `L3/6`)",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Параметри аудиту:** `ε = {eps}`, `δ = {DELTA_MARGIN}`, `KL_budget = {KL_BUDGET}`",
        "",
        "## 1. Перевірка Jacobian (Аналітичний `‖∇h‖` vs Finite-Difference)",
        "| ID | `‖∇h‖` (Autograd) | Finite-Diff Slope | Відносна похибка | Статус |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in jac_rows:
        st = "✅ PASS" if r["rel_err"] < 0.02 else "❌ FAIL"
        lines.append(f"| `{r['id']}` | `{r['gn']:.5f}` | `{r['fd']:.5f}` | `{r['rel_err']:.2e}` | {st} |")

    lines += [
        "",
        "## 2. Перевірка ортогонального розкладу (`‖u_i‖² = ‖u_∥‖² + ‖u_⊥‖²`, нормований `û_shared`)",
        "| ID | Частка `‖u_∥‖²` (%) | Частка `‖u_⊥‖²` (%) | `|u_∥ · u_⊥|` | Похибка Піфагора | Статус |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in orth_rows:
        st = "✅ PASS" if (r["dot_err"] < 1e-5 and r["pyth_err"] < 1e-5) else "❌ FAIL"
        lines.append(f"| `{r['id']}` | `{r['par_share']}%` | `{r['perp_share']}%` | `{r['dot_err']:.2e}` | `{r['pyth_err']:.2e}` | {st} |")

    lines += [
        "",
        f"## 3. Adaptive `α*` Optimizer (`m(α) ≤ -{DELTA_MARGIN}`, `KL ≤ {KL_BUDGET}`) vs Евристика `1.2·m/‖∇h‖`",
        "| ID | `m(0)` | Евристика `α` (`m` / `KL`) | Оптимальне `α*` (`m` / `KL`) | В межах KL-бюджету |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in opt_rows:
        lines.append(
            f"| `{r['id']}` | `{r['m0']}` | `{r['a_heur']}` (`{r['m_heur']}` / `{r['kl_heur']}`) "
            f"| `{r['a_opt']}` (`{r['m_opt']}` / `{r['kl_opt']}`) | {r['ok_budget']} |"
        )

    # 4. Multi-α E_pred Grid
    alpha_grid = [0.05, 0.10, 0.20, 0.35, 0.50]
    lines += [
        "",
        "## 4. Помилка лінійного прогнозу `E_pred = |Δm_actual - α·‖∇h‖|` на сітці `α`",
        "| ID | `α=0.05` | `α=0.10` | `α=0.20` | `α=0.35` | `α=0.50` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c, jr in zip(cases, jac_rows):
        eval_fn = jr["eval_fn"]
        errs = []
        for a in alpha_grid:
            m_a, _ = eval_fn(a)
            dm_act = c["m0"] - m_a
            e_p = abs(dm_act - a * c["gn"])
            errs.append(f"`{e_p:.4f}`")
        lines.append(f"| `{c['id']}` | " + " | ".join(errs) + " |")

    out_p = Path.home() / "CGE-Studio" / "reports" / "v15" / "Stage1_MathAudit_Report.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out_p.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
