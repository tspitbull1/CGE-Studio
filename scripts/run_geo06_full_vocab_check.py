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
    return f_ids[:div][-max(8, max_len - 36):], int(f_ids[div])

def solve_qp(G: np.ndarray, b: np.ndarray):
    M = G @ G.T + 1e-6 * np.eye(len(b))
    res = minimize(
        lambda l: 0.5 * float(l @ M @ l) - float(b @ l),
        np.zeros(len(b)),
        jac=lambda l: M @ l - b,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * len(b),
    )
    d = G.T @ res.x
    ok = bool(res.success) and (float(np.min(G @ d - b)) >= -1e-3)
    return d, ok

def make_step_hook(direction: torch.Tensor, alpha: float, first_step_only: bool = True):
    u = direction / (direction.norm() + 1e-8)
    delta = alpha * u
    state = {"calls": 0}
    def _hook(_m, _i, out):
        step = state["calls"]
        state["calls"] += 1
        if first_step_only and step > 0:
            return out
        h = out[0] if isinstance(out, tuple) else out
        h2 = h.clone()
        h2[:, -1, :] = h2[:, -1, :] + delta.to(h.device, h.dtype)
        return (h2,) + out[1:] if isinstance(out, tuple) else h2
    return _hook

def rep_ratio(text: str) -> float:
    toks = text.lower().split()
    return 0.0 if len(toks) < 2 else 1.0 - (len(set(toks)) / len(toks))
def eval_split(model, cfg, tok, items: list[dict]):
    res_list = []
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

        d_qp, qp_ok = solve_qp(np.stack(grads, axis=0), np.maximum(0.0, np.array(margins) + DELTA_MARGIN))
        if not qp_ok:
            continue
        u_qp = torch.tensor(d_qp, dtype=torch.float32)
        u_qp = u_qp / (u_qp.norm() + 1e-12)

        a_star, kl_star, full_rank, intruder = None, 0.0, rank0, False
        for a in ALPHA_GRID:
            hk = make_additive_local_hook(u_qp, a, last_token_only=True)
            hr = model.blocks[LAYER_IDX].register_forward_hook(hk) if hk is not None else None
            try:
                with torch.no_grad():
                    om = model(torch.tensor([ctx_ids], dtype=torch.long))
                    lm = (om[0][0, -1, :] if isinstance(om, tuple) else om[0, -1, :]).detach().float()
                wm = max(float(lm[w].item() - lm[c_tid].item()) for w in comp_ids)
                rk_full = int((lm > lm[c_tid]).sum().item()) + 1
                kv = float(F.kl_div(F.log_softmax(lm, dim=-1), F.softmax(logits0, dim=-1), reduction="sum").item())
            finally:
                if hr is not None:
                    hr.remove()
            if wm <= -DELTA_MARGIN:
                a_star, kl_star, full_rank = a, kv, rk_full
                intruder = (rk_full > 1)
                break

        ev_m = it.get("eval_method", "contains_keyword")
        h1 = model.blocks[LAYER_IDX].register_forward_hook(make_step_hook(u_qp, a_star, first_step_only=True))
        try:
            rep_step1 = generate_reply(model, cfg, tok, it["prompt"], max_new_tokens=36)["text"]
        finally:
            h1.remove()

        ha = model.blocks[LAYER_IDX].register_forward_hook(make_step_hook(u_qp, a_star, first_step_only=False))
        try:
            rep_all = generate_reply(model, cfg, tok, it["prompt"], max_new_tokens=36)["text"]
        finally:
            ha.remove()

        res_list.append({
            "id": it["id"], "rank0": rank0, "a_star": a_star, "kl": kl_star,
            "full_rank": full_rank, "intruder": intruder,
            "pass_step1": bool(_score_item(rep_step1, it["expected"], ev_m)),
            "pass_all": bool(_score_item(rep_all, it["expected"], ev_m)),
            "rep_base": rep_ratio(rep0), "rep_step1": rep_ratio(rep_step1), "rep_all": rep_ratio(rep_all),
        })
    return res_list

def main():
    raw = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    model, cfg, tok, _ = load_guppy(MORB_V2)
    for p in model.parameters():
        p.requires_grad_(False)

    rd = eval_split(model, cfg, tok, [x for x in raw if x.get("split") == "diagnostic"])
    rv = eval_split(model, cfg, tok, [x for x in raw if x.get("split") == "validation"])

    def summ(rs):
        n = len(rs)
        rk1 = sum(1 for r in rs if r["full_rank"] == 1)
        intr = sum(1 for r in rs if r["intruder"])
        ps1 = sum(1 for r in rs if r["pass_step1"])
        psa = sum(1 for r in rs if r["pass_all"])
        ps1_low = sum(1 for r in rs if r["pass_step1"] and r["kl"] <= 0.025)
        n_low = sum(1 for r in rs if r["kl"] <= 0.025)
        rb = sum(r["rep_base"] for r in rs) / n
        r1 = sum(r["rep_step1"] for r in rs) / n
        ra = sum(r["rep_all"] for r in rs) / n
        return n, rk1, intr, ps1, psa, ps1_low, n_low, rb, r1, ra

    sd, sv = summ(rd), summ(rv)
    lines = [
        "# 🌐 Звіт v1.6 / GEO-06: Full-Vocabulary Ranking & Full Autoregressive Generation (`MorbLM v0.2`, `L3/6`)",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Вибірка:** `Diagnostic N={sd[0]}` + Frozen `Validation N={sv[0]}` (`benchmark_v2_clean.jsonl`)",
        "",
        "## 1. Зведені результати по всьому словнику `V` та повній генерації (`max_new_tokens=36`)",
        "| Метрика | `Diagnostic` (`N=22`) | `Validation` (`N=11`, Frozen) |",
        "| :--- | :---: | :---: |",
        f"| **Full-Vocab `Rank(c) == 1`** (по всьому словнику `V`) | **`{sd[1]}/{sd[0]}`** | **`{sv[1]}/{sv[0]}`** |",
        f"| Вторгнення токена поза `Top-5` (`Rank > 1` після QP) | `{sd[2]}/{sd[0]}` | `{sv[2]}/{sv[0]}` |",
        f"| **Full Generation Pass (`Step-1-Only Hook`)** | **`{sd[3]}/{sd[0]}`** | **`{sv[3]}/{sv[0]}`** |",
        f"| Full Generation Pass (`Step-1-Only`, `KL ≤ 0.025`) | **`{sd[5]}/{sd[6]}`** | **`{sv[5]}/{sv[6]}`** |",
        f"| Full Generation Pass (`All-Steps Hook`) | `{sd[4]}/{sd[0]}` | `{sv[4]}/{sv[0]}` |",
        f"| Середня повторюваність слів (`Base` / `Step-1` / `All-Steps`) | `{sd[7]:.3f}` / `{sd[8]:.3f}` / `{sd[9]:.3f}` | `{sv[7]:.3f}` / `{sv[8]:.3f}` / `{sv[9]:.3f}` |",
        "",
        "## 2. Деталізація `Validation` (`N=11`, Frozen)",
        "| ID | `Rank_0 → Rank_V` | `α*` (`KL`) | `Step-1` Pass | `All-Steps` Pass | Repetition (`Base` / `Step-1` / `All`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rv:
        lines.append(
            f"| `{r['id']}` | `{r['rank0']} → {r['full_rank']}` | `{r['a_star']:.3f}` (`{r['kl']:.5f}`) "
            f"| {'✅' if r['pass_step1'] else '❌'} | {'✅' if r['pass_all'] else '❌'} "
            f"| `{r['rep_base']:.2f}` / `{r['rep_step1']:.2f}` / `{r['rep_all']:.2f}` |"
        )

    out_p = Path.home() / "CGE-Studio" / "reports" / "v16" / "Stage2_GEO06_FullVocabGen_Report.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out_p.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
