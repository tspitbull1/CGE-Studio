import json
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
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
TOP_K = 5
DELTA_MARGIN = 0.05
ALPHA_GRID = [round(i * 0.025, 4) for i in range(61)]  # 0.000 .. 1.500

def get_aligned_target(tok, prompt: str, expected: str, max_len: int):
    p_str = format_chatml(prompt)
    p_ids = tok.encode(p_str).ids
    f_ids = tok.encode(p_str + expected).ids
    div = 0
    while div < len(p_ids) and div < len(f_ids) and p_ids[div] == f_ids[div]:
        div += 1
    if div >= len(f_ids):
        return None
    return f_ids[:div][:max_len], int(f_ids[div])

def solve_least_norm_qp(G: np.ndarray, b: np.ndarray):
    """Dual QP: min 0.5*||d||^2 s.t. G@d >= b з обов'язковою перевіркою KKT."""
    M = G @ G.T + 1e-6 * np.eye(len(b))
    res = minimize(
        lambda l: 0.5 * float(l @ M @ l) - float(b @ l),
        np.zeros(len(b)),
        jac=lambda l: M @ l - b,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * len(b),
    )
    lam = res.x
    d = G.T @ lam
    primal_slack = float(np.min(G @ d - b))
    dual_min = float(np.min(lam))
    kkt_comp = abs(float(lam @ (G @ d - b)))
    ok = bool(res.success) and (primal_slack >= -1e-3) and (dual_min >= -1e-7) and (kkt_comp <= 1e-2)
    return d, ok, {"primal_slack": primal_slack, "kkt_comp": kkt_comp}

def risk_tier(kl: float) -> str:
    if kl <= 0.004:
        return "LOW_RISK"
    if kl <= 0.025:
        return "ELEVATED_RISK"
    return "HIGH_RISK"
def run_split(model, cfg, tok, items: list[dict]):
    rows = []
    for it in items:
        al = get_aligned_target(tok, it["prompt"], it["expected"], cfg.max_seq_len)
        if al is None:
            continue
        ctx_ids, c_tid = al
        with torch.no_grad():
            out = model(torch.tensor([ctx_ids], dtype=torch.long))
            logits0 = (out[0][0, -1, :] if isinstance(out, tuple) else out[0, -1, :]).detach().float()
        rep = generate_reply(model, cfg, tok, it["prompt"], max_new_tokens=36)["text"]
        if _score_item(rep, it["expected"], it.get("eval_method", "contains_keyword")):
            continue
        rank = int((logits0 > logits0[c_tid]).sum().item()) + 1
        if not (2 <= rank <= 5):
            continue

        comp_ids = [int(t) for t in torch.topk(logits0, TOP_K + 1).indices.tolist() if int(t) != c_tid][:TOP_K]
        grads, margins = [], []
        for w_tid in comp_ids:
            cap_h = []
            def _gh(_m, _i, o):
                h = o[0] if isinstance(o, tuple) else o
                hr = h.detach().clone().requires_grad_(True)
                cap_h.append(hr)
                return (hr,) + o[1:] if isinstance(o, tuple) else hr
            hh = model.blocks[LAYER_IDX].register_forward_hook(_gh)
            with torch.enable_grad():
                o2 = model(torch.tensor([ctx_ids], dtype=torch.long))
                lo = o2[0][0, -1, :] if isinstance(o2, tuple) else o2[0, -1, :]
                (lo[c_tid] - lo[w_tid]).backward()
            hh.remove()
            grads.append(cap_h[0].grad[0, -1, :].detach().float().numpy())
            margins.append(float(logits0[w_tid].item() - logits0[c_tid].item()))

        G = np.stack(grads, axis=0)
        b = np.maximum(0.0, np.array(margins) + DELTA_MARGIN)
        u_sp = torch.tensor(grads[0], dtype=torch.float32)
        u_sp = u_sp / (u_sp.norm() + 1e-12)

        d_qp, qp_ok, kkt = solve_least_norm_qp(G, b)
        u_qp = torch.tensor(d_qp, dtype=torch.float32)
        u_qp = u_qp / (u_qp.norm() + 1e-12)
        cos_dir = float(torch.dot(u_sp, u_qp).item())

        def search_top5_grid(u_vec: torch.Tensor):
            pts = []
            for a in ALPHA_GRID:
                hk = make_additive_local_hook(u_vec, a, last_token_only=True)
                hr = model.blocks[LAYER_IDX].register_forward_hook(hk) if hk is not None else None
                try:
                    with torch.no_grad():
                        om = model(torch.tensor([ctx_ids], dtype=torch.long))
                        lm = (om[0][0, -1, :] if isinstance(om, tuple) else om[0, -1, :]).detach().float()
                    wm = max(float(lm[w].item() - lm[c_tid].item()) for w in comp_ids)
                    rk = int((lm > lm[c_tid]).sum().item()) + 1
                    kv = float(F.kl_div(F.log_softmax(lm, dim=-1), F.softmax(logits0, dim=-1), reduction="sum").item())
                    pts.append((a, wm, rk, kv))
                finally:
                    if hr is not None:
                        hr.remove()
            mono = all(pts[i + 1][1] <= pts[i][1] + 1e-5 for i in range(len(pts) - 1))
            feas = [p for p in pts if p[1] <= -DELTA_MARGIN and p[2] == 1]
            return (feas[0][0], feas[0][3], mono) if feas else (None, 0.0, mono)

        a_sp, kl_sp, mono_sp = search_top5_grid(u_sp)
        a_qp, kl_qp, mono_qp = search_top5_grid(u_qp) if qp_ok else (None, 0.0, False)
        rows.append({
            "id": it["id"], "rank": rank, "m0": margins[0], "qp_ok": qp_ok, "cos": cos_dir,
            "a_sp": a_sp, "kl_sp": kl_sp, "mono_sp": mono_sp,
            "a_qp": a_qp, "kl_qp": kl_qp, "mono_qp": mono_qp,
            "tier_qp": risk_tier(kl_qp) if a_qp is not None else "NO_FEASIBLE",
        })
    return rows

def main():
    assert BENCH_FILE.exists(), f"Missing {BENCH_FILE}"
    raw = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    model, cfg, tok, _ = load_guppy(MORB_V2)
    for p in model.parameters():
        p.requires_grad_(False)

    r_diag = run_split(model, cfg, tok, [x for x in raw if x.get("split") == "diagnostic"])
    r_val = run_split(model, cfg, tok, [x for x in raw if x.get("split") == "validation"])

    def stats(rs):
        qp_pass = sum(1 for r in rs if r["qp_ok"])
        wins = [r for r in rs if r["a_sp"] and r["a_qp"] and r["kl_qp"] < r["kl_sp"] - 1e-5]
        mean_kl_sp = sum(r["kl_sp"] for r in rs if r["a_sp"]) / max(1, sum(1 for r in rs if r["a_sp"]))
        mean_kl_qp = sum(r["kl_qp"] for r in rs if r["a_qp"]) / max(1, sum(1 for r in rs if r["a_qp"]))
        low = sum(1 for r in rs if r["tier_qp"] == "LOW_RISK")
        elev = sum(1 for r in rs if r["tier_qp"] == "ELEVATED_RISK")
        high = sum(1 for r in rs if r["tier_qp"] == "HIGH_RISK")
        return len(rs), qp_pass, len(wins), mean_kl_sp, mean_kl_qp, low, elev, high

    sd, sv = stats(r_diag), stats(r_val)
    lines = [
        "# 🎯 Звіт v1.5.5 / GEO-03: Multi-Token Boundary Optimization (`MorbLM v0.2`, `L3/6`, Top-5)",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Датасет:** `benchmark_v2_clean.jsonl` (строго без fallback) | **Сітка:** `α ∈ [0.0..1.5]`, крок `0.025`",
        "- **Методологічне уточнення:** обидва напрямки (`Single-Pair Dir` проти `w_1` та `Multi-Token QP` проти `Top-5`) оцінюються за однаковим критерієм `Rank=1` із запасом `δ = 0.05` проти всіх `Top-5` конкурентів.",
        "",
        "## 1. Зведення по всіх `near-miss` (`Diagnostic N=22` vs Frozen `Validation N=11`)",
        "| Метрика | `Diagnostic` (`N=22`) | `Validation` (`N=11`, Frozen) |",
        "| :--- | :---: | :---: |",
        f"| KKT-верифікованих QP розв'язків (`QP_OK`) | **`{sd[1]}/{sd[0]}`** | **`{sv[1]}/{sv[0]}`** |",
        f"| Випадків, де `Multi-Token QP` зменшив `KL` проти `Single-Pair` | **`{sd[2]}/{sd[0]}`** | **`{sv[2]}/{sv[0]}`** |",
        f"| Середній мінімальний `KL` (`Single-Pair Dir`) | `{sd[3]:.5f}` | `{sv[3]:.5f}` |",
        f"| Середній мінімальний `KL` (`Multi-Token QP`) | **`{sd[4]:.5f}`** | **`{sv[4]:.5f}`** |",
        f"| Профіль ризику QP: `LOW` (≤0.004) / `ELEVATED` (≤0.025) / `HIGH` (>0.025) | `{sd[5]}` / `{sd[6]}` / `{sd[7]}` | `{sv[5]}` / `{sv[6]}` / `{sv[7]}` |",
        "",
        "## 2. Таблиця `Validation` (`N=11`, Frozen) — `Single-Pair Dir (Top-5 Eval)` vs `Multi-Token QP`",
        "| ID | Rank | `m_1(0)` | `cos(u_sp, u_qp)` | `Single-Pair` `α*` (`KL`) | `Multi-Token QP` `α*` (`KL`) | `ΔKL` | Risk Tier |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in r_val:
        dkl = f"{(r['kl_qp'] - r['kl_sp']):+.5f}" if (r["a_sp"] and r["a_qp"]) else "—"
        lines.append(
            f"| `{r['id']}` | `{r['rank']}` | `{r['m0']:.4f}` | `{r['cos']:+.3f}` "
            f"| `{r['a_sp']:.3f}` (`{r['kl_sp']:.5f}`) | `{r['a_qp']:.3f}` (`{r['kl_qp']:.5f}`) | `{dkl}` | `{r['tier_qp']}` |"
        )

    out_p = Path.home() / "CGE-Studio" / "reports" / "v15" / "Stage3_GEO03_MultiToken_Report.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out_p.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
