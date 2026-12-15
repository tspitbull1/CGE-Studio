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
if not BENCH_FILE.exists():
    BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"

MORB_V2 = DATA_DIR / "validated_models" / "MorbLM_v0.2_LASER_win.pt"
if not MORB_V2.exists():
    MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"

LAYER_IDX = 3
TOP_K = 5
DELTA_MARGIN = 0.05

def solve_least_norm_qp(G: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Розв'язує min 0.5*||d||^2 s.t. G @ d >= b через дуальну QP (λ >= 0)."""
    M = G @ G.T + 1e-6 * np.eye(len(b))
    def obj(lam):
        return 0.5 * float(lam @ M @ lam) - float(b @ lam)
    def grad(lam):
        return M @ lam - b
    res = minimize(obj, np.zeros(len(b)), jac=grad, method="L-BFGS-B", bounds=[(0.0, None)] * len(b))
    return G.T @ res.x

def main():
    print("🎯 [v1.5 / GEO-03] Multi-Token Boundary Optimization (MorbLM v0.2, L3/6, Top-5)...")
    raw = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    diag = [it for it in raw if it.get("split") == "diagnostic"]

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
        rank = int((logits0 > logits0[c_tid]).sum().item()) + 1
        if 2 <= rank <= 5:
            top_ids = [int(t) for t in torch.topk(logits0, TOP_K + 1).indices.tolist() if int(t) != c_tid][:TOP_K]
            cases.append({"id": it["id"], "ids": ids, "c_tid": c_tid, "rank": rank, "comp_ids": top_ids, "logits0": logits0})
        if len(cases) == 5:
            break

    rows = []
    for c in cases:
        grads, margins = [], []
        for w_tid in c["comp_ids"]:
            cap_h = []
            def _gh(_m, _i, o):
                h = o[0] if isinstance(o, tuple) else o
                h_req = h.detach().clone().requires_grad_(True)
                cap_h.append(h_req)
                return (h_req,) + o[1:] if isinstance(o, tuple) else h_req

            hh = model.blocks[LAYER_IDX].register_forward_hook(_gh)
            with torch.enable_grad():
                o2 = model(torch.tensor([c["ids"]], dtype=torch.long))
                l_out = o2[0][0, -1, :] if isinstance(o2, tuple) else o2[0, -1, :]
                (l_out[c["c_tid"]] - l_out[w_tid]).backward()
            hh.remove()
            grads.append(cap_h[0].grad[0, -1, :].detach().float().numpy())
            margins.append(float(c["logits0"][w_tid].item() - c["logits0"][c["c_tid"]].item()))

        G = np.stack(grads, axis=0)  # (K, D)
        b = np.maximum(0.0, np.array(margins) + DELTA_MARGIN)

        # 1. Напрямок 1-vs-1 (тільки проти top-1 конкурента)
        u_1v1 = torch.tensor(grads[0], dtype=torch.float32)
        u_1v1 = u_1v1 / (u_1v1.norm() + 1e-12)

        # 2. Напрямок Multi-Token Least-Norm QP
        d_multi = solve_least_norm_qp(G, b)
        u_multi = torch.tensor(d_multi, dtype=torch.float32)
        u_multi = u_multi / (u_multi.norm() + 1e-12)
        cos_1v1_multi = float(torch.dot(u_1v1, u_multi).item())

        def find_min_alpha_rank1(u_vec: torch.Tensor):
            lo, hi = 0.0, 2.0
            best_a, best_kl, best_rank = None, 0.0, c["rank"]
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                hk = make_additive_local_hook(u_vec, mid, last_token_only=True)
                hr = model.blocks[LAYER_IDX].register_forward_hook(hk) if hk is not None else None
                try:
                    with torch.no_grad():
                        om = model(torch.tensor([c["ids"]], dtype=torch.long))
                        lm = (om[0][0, -1, :] if isinstance(om, tuple) else om[0, -1, :]).detach().float()
                    worst_m = max(float(lm[w].item() - lm[c["c_tid"]].item()) for w in c["comp_ids"])
                    rk = int((lm > lm[c["c_tid"]]).sum().item()) + 1
                    kv = float(F.kl_div(F.log_softmax(lm, dim=-1), F.softmax(c["logits0"], dim=-1), reduction="sum").item())
                finally:
                    if hr is not None:
                        hr.remove()
                if worst_m <= -DELTA_MARGIN and rk == 1:
                    best_a, best_kl, best_rank = mid, kv, rk
                    hi = mid
                else:
                    lo = mid
            return best_a, best_kl, best_rank

        a1, kl1, rk1 = find_min_alpha_rank1(u_1v1)
        am, klm, rkm = find_min_alpha_rank1(u_multi)

        rows.append({
            "id": c["id"], "rank": c["rank"], "m0": round(margins[0], 4),
            "cos": round(cos_1v1_multi, 3),
            "a1": f"{a1:.4f}" if a1 is not None else "N/A",
            "kl1": f"{kl1:.5f}" if a1 is not None else "—",
            "am": f"{am:.4f}" if am is not None else "N/A",
            "klm": f"{klm:.5f}" if am is not None else "—",
            "delta_kl": f"{(klm - kl1):+.5f}" if (a1 is not None and am is not None) else "—",
        })

    lines = [
        "# 🎯 Звіт v1.5 / GEO-03: Multi-Token Boundary Optimization (`MorbLM v0.2`, `L3/6`, Top-5)",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Датасет:** `{BENCH_FILE.name}` | **Конкурентів:** `Top-{TOP_K}` | **Ціль:** `Rank=1` із запасом `δ = {DELTA_MARGIN}`",
        "",
        "| ID | Base Rank | `m_1(0)` | `cos(u_1v1, u_multi)` | 1-vs-1 `α*` (`KL`) | Multi-Token `α*` (`KL`) | `ΔKL` (Multi − 1v1) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['id']}` | `{r['rank']}` | `{r['m0']}` | `{r['cos']:+.3f}` | `{r['a1']}` (`{r['kl1']}`) | `{r['am']}` (`{r['klm']}`) | `{r['delta_kl']}` |"
        )

    out_p = Path.home() / "CGE-Studio" / "reports" / "v15" / "Stage3_GEO03_MultiToken_Report.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out_p.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
