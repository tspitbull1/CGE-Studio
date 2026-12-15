import json
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import torch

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
ALPHA_GRID = [round(i * 0.025, 4) for i in range(61)]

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

def solve_qp_reg(G: np.ndarray, b: np.ndarray, reg: float = 1e-6):
    M = G @ G.T + reg * np.eye(len(b))
    res = minimize(
        lambda l: 0.5 * float(l @ M @ l) - float(b @ l),
        np.zeros(len(b)),
        jac=lambda l: M @ l - b,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * len(b),
    )
    lam = res.x
    d = G.T @ lam
    slack = float(np.min(G @ d - b))
    kkt = abs(float(lam @ (G @ d - b)))
    ok = bool(res.success) and (slack >= -1e-3) and (kkt <= 1e-2) and np.isfinite(d).all()
    return d, ok, slack, float(np.linalg.norm(d))
def analyze_split(model, cfg, tok, items: list[dict]):
    rng = np.random.default_rng(42)
    recs = []
    for it in items:
        al = get_aligned_target(tok, it["prompt"], it["expected"], cfg.max_seq_len)
        if al is None:
            continue
        ctx_ids, c_tid = al
        with torch.no_grad():
            out = model(torch.tensor([ctx_ids], dtype=torch.long))
            logits0 = (out[0][0, -1, :] if isinstance(out, tuple) else out[0, -1, :]).detach().float()
        rep0 = generate_reply(model, cfg, tok, it["prompt"], max_new_tokens=36)["text"]
        if _score_item(rep0, it["expected"], it.get("eval_method", "contains_keyword")):
            continue
        rank0 = int((logits0 > logits0[c_tid]).sum().item()) + 1
        if not (2 <= rank0 <= 5):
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
        Gn = G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-12)
        off_diag = (Gn @ Gn.T)[~np.eye(TOP_K, dtype=bool)]
        cond_num = float(np.linalg.cond(G @ G.T + 1e-6 * np.eye(TOP_K)))

        reg_ok = {r: solve_qp_reg(G, b, reg=r)[1] for r in [1e-8, 1e-6, 1e-4, 1e-2]}
        d_base, _, _, d_norm = solve_qp_reg(G, b, reg=1e-6)
        g_dup = 0.999 * G[0] + 0.001 * rng.standard_normal(G.shape[1])
        _, ok_stress, _, d_norm_stress = solve_qp_reg(np.vstack([G, g_dup]), np.append(b, b[0]), reg=1e-6)

        u_qp = torch.tensor(d_base / (d_norm + 1e-12), dtype=torch.float32)
        real_slack = None
        for a in ALPHA_GRID:
            hk = make_additive_local_hook(u_qp, a, last_token_only=True)
            hr = model.blocks[LAYER_IDX].register_forward_hook(hk) if hk is not None else None
            try:
                with torch.no_grad():
                    om = model(torch.tensor([ctx_ids], dtype=torch.long))
                    lm = (om[0][0, -1, :] if isinstance(om, tuple) else om[0, -1, :]).detach().float()
                slacks = [float(lm[c_tid].item() - lm[w].item() - DELTA_MARGIN) for w in comp_ids]
            finally:
                if hr is not None:
                    hr.remove()
            if min(slacks) >= 0.0:
                real_slack = min(slacks)
                break

        recs.append({
            "cond": cond_num, "max_cos": float(np.max(off_diag)), "neg_frac": float(np.mean(off_diag < 0.0)),
            "reg_ok": reg_ok, "ok_stress": ok_stress,
            "norm_drift": abs(d_norm_stress - d_norm) / (d_norm + 1e-8), "posthoc_ok": real_slack is not None,
        })
    return recs
def main():
    raw = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    model, cfg, tok, _ = load_guppy(MORB_V2)
    for p in model.parameters():
        p.requires_grad_(False)

    rd = analyze_split(model, cfg, tok, [x for x in raw if x.get("split") == "diagnostic"])
    rv = analyze_split(model, cfg, tok, [x for x in raw if x.get("split") == "validation"])

    def summ(rs):
        n = len(rs)
        return (
            n, float(np.median([r["cond"] for r in rs])), max(r["max_cos"] for r in rs),
            float(np.mean([r["neg_frac"] for r in rs])),
            sum(1 for r in rs if r["reg_ok"][1e-8]), sum(1 for r in rs if r["reg_ok"][1e-6]),
            sum(1 for r in rs if r["reg_ok"][1e-4]), sum(1 for r in rs if r["reg_ok"][1e-2]),
            sum(1 for r in rs if r["ok_stress"]), max(r["norm_drift"] for r in rs),
            sum(1 for r in rs if r["posthoc_ok"]),
        )

    sd, sv = summ(rd), summ(rv)
    lines = [
        "# 🛡️ Звіт v1.6 / GEO-05: Multi-Token QP Numerical Robustness & Stress Audit (`MorbLM v0.2`)",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Вибірка:** `Diagnostic N={sd[0]}` + Frozen `Validation N={sv[0]}` (`benchmark_v2_clean.jsonl`)",
        "",
        "## 1. Стійкість QP та геометрія матриці конкурентів `G` (`Top-5`)",
        "| Метрика стійкості | `Diagnostic` (`N=22`) | `Validation` (`N=11`, Frozen) |",
        "| :--- | :---: | :---: |",
        f"| Медіанне число обумовленості `κ(G G^T + 1e-6 I)` | `{sd[1]:.2f}` | `{sv[1]:.2f}` |",
        f"| Макс. схожість пари конкурентів `cos(g_i, g_j)` | `{sd[2]:+.4f}` | `{sv[2]:+.4f}` |",
        f"| Частка конфліктних пар (`cos(g_i, g_j) < 0`) | `{sd[3]*100:.1f}%` | `{sv[3]*100:.1f}%` |",
        f"| KKT Pass при регуляризації `λ = 1e-8` / `1e-6` | `{sd[4]}/{sd[0]}` / **`{sd[5]}/{sd[0]}`** | `{sv[4]}/{sv[0]}` / **`{sv[5]}/{sv[0]}`** |",
        f"| KKT Pass при регуляризації `λ = 1e-4` / `1e-2` | `{sd[6]}/{sd[0]}` / `{sd[7]}/{sd[0]}` | `{sv[6]}/{sv[0]}` / `{sv[7]}/{sv[0]}` |",
        f"| Стрес-тест дубльованого градієнта (`cos ≈ 0.999999`) | **`{sd[8]}/{sd[0]}`** (макс. зсув норми `{sd[9]:.2e}`) | **`{sv[8]}/{sv[0]}`** (макс. зсув норми `{sv[9]:.2e}`) |",
        f"| **Post-Hoc Feasibility на реальних логітах (`G_actual ≥ b`)** | **`{sd[10]}/{sd[0]}`** | **`{sv[10]}/{sv[0]}`** |",
    ]
    out_p = Path.home() / "CGE-Studio" / "reports" / "v16" / "Stage4_GEO05_QPRobustness_Report.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out_p.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
