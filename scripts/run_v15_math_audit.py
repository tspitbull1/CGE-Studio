import json
import math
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
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v2_clean.jsonl"
MORB_V2 = DATA_DIR / "validated_models" / "MorbLM_v0.2_LASER_win.pt"
if not MORB_V2.exists():
    MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"

LAYER_IDX = 3
KL_BUDGET = 0.004
DELTA_MARGIN = 0.05
EPS_LIST = [1e-4, 1e-3, 1e-2]
ALPHA_GRID = [round(i * 0.025, 4) for i in range(61)]  # 0.000 .. 1.500

def get_aligned_target(tok, prompt: str, expected: str, max_len: int):
    """GEO-01.1: Токенізація повного контексту разом із правильною відповіддю."""
    p_str = format_chatml(prompt)
    p_ids = tok.encode(p_str).ids
    f_ids = tok.encode(p_str + expected).ids
    div = 0
    while div < len(p_ids) and div < len(f_ids) and p_ids[div] == f_ids[div]:
        div += 1
    if div >= len(f_ids):
        return None
    ctx_ids = f_ids[:div][:max_len]
    c_tid = int(f_ids[div])
    standalone = tok.encode(expected).ids
    differs_from_standalone = (not standalone) or (int(standalone[0]) != c_tid)
    return ctx_ids, c_tid, (div != len(p_ids)), differs_from_standalone

def evaluate_split(model, cfg, tok, items: list[dict]):
    cases, vecs = [], []
    bpe_shifted, standalone_diff = 0, 0
    d_model = None

    for it in items:
        aligned = get_aligned_target(tok, it["prompt"], it["expected"], cfg.max_seq_len)
        if aligned is None:
            continue
        ctx_ids, c_tid, is_shifted, diff_sa = aligned
        if is_shifted:
            bpe_shifted += 1
        if diff_sa:
            standalone_diff += 1

        with torch.no_grad():
            out = model(torch.tensor([ctx_ids], dtype=torch.long))
            logits0 = (out[0][0, -1, :] if isinstance(out, tuple) else out[0, -1, :]).detach().float()

        rep = generate_reply(model, cfg, tok, it["prompt"], max_new_tokens=36)["text"]
        if _score_item(rep, it["expected"], it.get("eval_method", "contains_keyword")):
            continue

        w_tid = int(logits0.argmax().item())
        rank = int((logits0 > logits0[c_tid]).sum().item()) + 1
        if not (2 <= rank <= 5):
            continue

        m0 = float(logits0[w_tid].item() - logits0[c_tid].item())
        cap_h = []
        def _gh(_m, _i, o):
            h = o[0] if isinstance(o, tuple) else o
            h_req = h.detach().clone().requires_grad_(True)
            cap_h.append(h_req)
            return (h_req,) + o[1:] if isinstance(o, tuple) else h_req

        hh = model.blocks[LAYER_IDX].register_forward_hook(_gh)
        with torch.enable_grad():
            o2 = model(torch.tensor([ctx_ids], dtype=torch.long))
            l_out = o2[0][0, -1, :] if isinstance(o2, tuple) else o2[0, -1, :]
            (l_out[c_tid] - l_out[w_tid]).backward()
        hh.remove()

        g = cap_h[0].grad[0, -1, :].detach().float()
        d_model = int(g.shape[0])
        gn = float(g.norm().item())
        u = g / (gn + 1e-12)
        vecs.append(u)
        def eval_m_kl(alpha: float, _u=u, _ids=ctx_ids, _w=w_tid, _c=c_tid, _l0=logits0):
            hk = make_additive_local_hook(_u, alpha, last_token_only=True)
            hr = model.blocks[LAYER_IDX].register_forward_hook(hk) if hk is not None else None
            try:
                with torch.no_grad():
                    om = model(torch.tensor([_ids], dtype=torch.long))
                    lm = (om[0][0, -1, :] if isinstance(om, tuple) else om[0, -1, :]).detach().float()
                mv = float(lm[_w].item() - lm[_c].item())
                kv = float(F.kl_div(F.log_softmax(lm, dim=-1), F.softmax(_l0, dim=-1), reduction="sum").item())
                return mv, kv
            finally:
                if hr is not None:
                    hr.remove()

        # GEO-01.2: Multi-ε FD stability
        fd_errs = {}
        for eps in EPS_LIST:
            mp, _ = eval_m_kl(+eps)
            mm, _ = eval_m_kl(-eps)
            fd = (mm - mp) / (2.0 * eps)
            fd_errs[eps] = abs(fd - gn) / (gn + 1e-8)

        # GEO-01.4: Повна сітка (α, m(α), KL(α)) + перевірка монотонності
        grid_pts = [(a, *eval_m_kl(a)) for a in ALPHA_GRID]
        is_mono = all(grid_pts[i + 1][1] <= grid_pts[i][1] + 1e-5 for i in range(len(grid_pts) - 1))
        cross_pts = [p for p in grid_pts if p[1] <= -DELTA_MARGIN]
        feas_pts = [p for p in cross_pts if p[2] <= KL_BUDGET]

        if feas_pts:
            status = "SOLVED_IN_BUDGET"
            a_star, m_star, kl_star = feas_pts[0]
        elif cross_pts:
            status = "CROSSES_BOUNDARY_OVER_KL"
            a_star, m_star, kl_star = cross_pts[0]
        else:
            status = "NO_FEASIBLE_SOLUTION"
            a_star, m_star, kl_star = None, m0, 0.0

        epred_020 = abs((m0 - eval_m_kl(0.20)[0]) - 0.20 * gn)
        cases.append({
            "id": it["id"], "cat": it.get("category", "general"), "rank": rank, "m0": m0,
            "gn": gn, "fd_errs": fd_errs, "is_mono": is_mono, "status": status,
            "a_star": a_star, "m_star": m_star, "kl_star": kl_star, "epred_020": epred_020,
            "u": u,
        })

    # GEO-01.3: Leave-One-Out Orthogonality + Random Baseline
    n = len(vecs)
    if n >= 2:
        U = torch.stack(vecs)
        for i, c in enumerate(cases):
            others = torch.cat([U[:i], U[i + 1:]], dim=0).mean(dim=0)
            u_sh_loo = others / (others.norm() + 1e-12)
            u_par = float(torch.dot(c["u"], u_sh_loo).item()) * u_sh_loo
            u_perp = c["u"] - u_par
            c["loo_cos"] = float(torch.dot(c["u"], u_sh_loo).item())
            c["loo_orth_pct"] = 100.0 * float(u_perp.norm().item() ** 2)
            c["loo_dot_err"] = abs(float(torch.dot(u_par, u_perp).item()))
            c["loo_pyth_err"] = abs(1.0 - (float(u_par.norm().item() ** 2) + float(u_perp.norm().item() ** 2)))

    rand_abs_cos = math.sqrt(2.0 / (math.pi * d_model)) if d_model else 0.0
    return {
        "cases": cases, "bpe_shifted": bpe_shifted, "standalone_diff": standalone_diff,
        "d_model": d_model, "rand_abs_cos": rand_abs_cos,
    }

def main():
    print("🧮 [v1.5.4 / GEO-01.1–01.5] Повний Mathematical Audit на benchmark_v2_clean.jsonl...")
    raw = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    diag_items = [it for it in raw if it.get("split") == "diagnostic"]
    val_items = [it for it in raw if it.get("split") == "validation"]

    model, cfg, tok, _ = load_guppy(MORB_V2)
    for p in model.parameters():
        p.requires_grad_(False)

    res_diag = evaluate_split(model, cfg, tok, diag_items)
    res_val = evaluate_split(model, cfg, tok, val_items)

    def summarize(res: dict):
        cs = res["cases"]
        n = len(cs)
        max_fd = max(c["fd_errs"][1e-3] for c in cs)
        mono_cnt = sum(1 for c in cs if c["is_mono"])
        solved = sum(1 for c in cs if c["status"] == "SOLVED_IN_BUDGET")
        over_kl = sum(1 for c in cs if c["status"] == "CROSSES_BOUNDARY_OVER_KL")
        nofeas = sum(1 for c in cs if c["status"] == "NO_FEASIBLE_SOLUTION")
        mean_orth = sum(c["loo_orth_pct"] for c in cs) / n
        mean_abs_loo = sum(abs(c["loo_cos"]) for c in cs) / n
        max_pyth = max(c["loo_pyth_err"] for c in cs)
        return n, max_fd, mono_cnt, solved, over_kl, nofeas, mean_orth, mean_abs_loo, max_pyth

    sd = summarize(res_diag)
    sv = summarize(res_val)

    lines = [
        "# 🧮 Звіт v1.5.4 / GEO-01.1–01.5: Повний Mathematical Audit (`MorbLM v0.2`, `L3/6`)",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Датасет:** `benchmark_v2_clean.jsonl` (`diagnostic={len(diag_items)}`, `validation={len(val_items)}`)",
        f"- **Параметри:** `δ = {DELTA_MARGIN}`, `KL_budget = {KL_BUDGET}`, сітка `α ∈ [0.0..1.5]` (61 точка)",
        "",
        "## 1. Зведена порівняльна таблиця (`Diagnostic` vs Frozen `Validation`)",
        "| Метрика | `Diagnostic` (`N=75`) | `Validation` (`N=57`, Frozen) |",
        "| :--- | :---: | :---: |",
        f"| Відібрано `near-miss` (`Rank 2..5`) | **`{sd[0]}`** | **`{sv[0]}`** |",
        f"| Контекстний токен відрізняється від standalone (`GEO-01.1`) | `{res_diag['standalone_diff']}/{len(diag_items)}` | `{res_val['standalone_diff']}/{len(val_items)}` |",
        f"| Макс. відносна похибка Jacobian FD (`ε=1e-3`) | `{sd[1]:.2e}` | `{sv[1]:.2e}` |",
        f"| Монотонність `m(α)` на сітці `[0..1.5]` | `{sd[2]}/{sd[0]}` | `{sv[2]}/{sv[0]}` |",
        f"| `SOLVED_IN_BUDGET` (`m ≤ -0.05` & `KL ≤ 0.004`) | **`{sd[3]}/{sd[0]}`** | **`{sv[3]}/{sv[0]}`** |",
        f"| `CROSSES_BOUNDARY_OVER_KL` (`m ≤ -0.05`, але `KL > 0.004`) | **`{sd[4]}/{sd[0]}`** | **`{sv[4]}/{sv[0]}`** |",
        f"| `NO_FEASIBLE_SOLUTION` | **`{sd[5]}/{sd[0]}`** | **`{sv[5]}/{sv[0]}`** |",
        f"| Середня ортогональна частка LOO (`‖u_⊥,-i‖²`) | `{sd[6]:.2f}%` | `{sv[6]:.2f}%` |",
        f"| Середній `|cos(u_i, û_shared,-i)|` (Random baseline: `{res_diag['rand_abs_cos']:.4f}`) | `{sd[7]:.4f}` | `{sv[7]:.4f}` |",
        f"| Макс. похибка Піфагора LOO | `{sd[8]:.2e}` | `{sv[8]:.2e}` |",
        "",
        "## 2. Детальні результати по всіх `near-miss` (`Diagnostic`)",
        "| ID | Категорія | Rank | `m(0)` | FD Err (`1e-4` / `1e-3` / `1e-2`) | LOO `‖u_⊥‖²` | `α*` (`KL`) | Статус оптимізатора |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for c in res_diag["cases"]:
        e4, e3, e2 = c["fd_errs"][1e-4], c["fd_errs"][1e-3], c["fd_errs"][1e-2]
        astr = f"`{c['a_star']:.3f}` (`{c['kl_star']:.5f}`)" if c["a_star"] is not None else "`—`"
        lines.append(
            f"| `{c['id']}` | `{c['cat']}` | `{c['rank']}` | `{c['m0']:.4f}` | `{e4:.1e}` / `{e3:.1e}` / `{e2:.1e}` "
            f"| `{c['loo_orth_pct']:.1f}%` | {astr} | `{c['status']}` |"
        )

    out_p = Path.home() / "CGE-Studio" / "reports" / "v15" / "Stage1_MathAudit_Report.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out_p.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
