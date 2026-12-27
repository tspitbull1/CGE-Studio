import json
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from benchmark.evaluator import _score_item
from causal.geometric_optimizer import make_step1_hook, solve_multitoken_qp
from models.guppy.loader import format_chatml, generate_reply, load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v2_clean.jsonl"
MORB_V2 = DATA_DIR / "validated_models" / "MorbLM_v0.2_LASER_win.pt"
if not MORB_V2.exists():
    MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"
_GUPPY_CANDS = [p for p in sorted(DATA_DIR.rglob("*Guppy*.pt")) if "Morb" not in p.name] if DATA_DIR.exists() else []
GUPPY_CKPT = _GUPPY_CANDS[0] if _GUPPY_CANDS else None
LAYER_IDX = 3
DELTA = 0.05

def aligned_tail(tok, prompt: str, expected: str, max_seq_len: int, max_new: int = 36):
    ps = format_chatml(prompt)
    pi, fi = tok.encode(ps).ids, tok.encode(ps + expected).ids
    d = 0
    while d < len(pi) and d < len(fi) and pi[d] == fi[d]:
        d += 1
    if d >= len(fi):
        return None
    return fi[:d][-max(8, max_seq_len - max_new):], int(fi[d])

def get_hidden_l3(model, ctx_ids: list[int]) -> np.ndarray:
    cap = []
    def _hk(_m, _i, o):
        h = o[0] if isinstance(o, tuple) else o
        cap.append(h[0, -1, :].detach().float().cpu().numpy())
        return o
    hh = model.blocks[LAYER_IDX].register_forward_hook(_hk)
    with torch.no_grad():
        model(torch.tensor([ctx_ids], dtype=torch.long))
    hh.remove()
    return cap[0]

def fit_subspace(Xa: np.ndarray, Xb: np.ndarray, k: int = 16):
    Ac, Bc = Xa - Xa.mean(axis=0), Xb - Xb.mean(axis=0)
    _, _, Vta = np.linalg.svd(Ac, full_matrices=False)
    _, _, Vtb = np.linalg.svd(Bc, full_matrices=False)
    Ua, Ub = Vta[:k].T, Vtb[:k].T
    Uk, _, Vtk = np.linalg.svd((Bc @ Ub).T @ (Ac @ Ua), full_matrices=False)
    P_sub = Ub @ (Uk @ Vtk) @ Ua.T
    cka_centered = float((np.linalg.norm(Bc @ Ac.T) ** 2) / (np.linalg.norm(Ac @ Ac.T) * np.linalg.norm(Bc @ Bc.T) + 1e-12))
    An = Ac / (np.linalg.norm(Ac, axis=1, keepdims=True) + 1e-12)
    Bn = Bc / (np.linalg.norm(Bc, axis=1, keepdims=True) + 1e-12)
    cka_row_norm = float((np.linalg.norm(Bn @ An.T) ** 2) / (np.linalg.norm(An @ An.T) * np.linalg.norm(Bn @ Bn.T) + 1e-12))
    return P_sub, cka_centered, cka_row_norm

def qp_fixed_boundary(model, layer_idx: int, ctx_ids: list[int], c_tid: int, comp_ids: list[int], b_target: np.ndarray):
    grads = []
    for w_tid in comp_ids:
        cap = []
        def _gh(_m, _i, o):
            h = o[0] if isinstance(o, tuple) else o
            hr = h.detach().clone().requires_grad_(True)
            cap.append(hr)
            return (hr,) + o[1:] if isinstance(o, tuple) else hr
        hh = model.blocks[layer_idx].register_forward_hook(_gh)
        with torch.enable_grad():
            o2 = model(torch.tensor([ctx_ids], dtype=torch.long))
            lo = o2[0][0, -1, :] if isinstance(o2, tuple) else o2[0, -1, :]
            (lo[c_tid] - lo[w_tid]).backward()
        hh.remove()
        grads.append(cap[0].grad[0, -1, :].detach().float().numpy())
    d, ok = solve_multitoken_qp(np.stack(grads, axis=0), b_target)
    if not ok or np.linalg.norm(d) < 1e-9:
        return None
    return d / np.linalg.norm(d)

def eval_direction(model, cfg, tok, it, ctx_ids, c_tid, comp_ids, l0, u_vec: np.ndarray, a_ref: float):
    w1 = int(l0.argmax().item())
    m0 = float(l0[w1].item() - l0[c_tid].item())
    p0 = F.softmax(l0, dim=-1)
    ut = torch.tensor(u_vec, dtype=torch.float32)

    def probe(a: float):
        hr = model.blocks[LAYER_IDX].register_forward_hook(make_step1_hook(ut, a))
        try:
            with torch.no_grad():
                om = model(torch.tensor([ctx_ids], dtype=torch.long))
                lm = (om[0][0, -1, :] if isinstance(om, tuple) else om[0, -1, :]).detach().float()
            wm = max(float(lm[w].item() - lm[c_tid].item()) for w in comp_ids)
            dm = m0 - float(lm[w1].item() - lm[c_tid].item())
            rk = int((lm > lm[c_tid]).sum().item()) + 1
            kv = float(F.kl_div(F.log_softmax(lm, dim=-1), p0, reduction="sum").item())
            return wm, dm, rk, kv
        finally:
            hr.remove()

    _, dm_fix, rk_fix, kl_fix = probe(a_ref)
    a_adp, kl_adp, rk_adp = None, 0.0, 99
    for i in range(1, 121):  # alpha in [0.025 .. 3.000]
        a = round(i * 0.025, 4)
        wm, _, rk, kv = probe(a)
        if wm <= -DELTA and rk == 1:
            a_adp, kl_adp, rk_adp = a, kv, rk
            break

    ev = it.get("eval_method", "contains_keyword")
    gen_ok = False
    if a_adp is not None:
        hg = model.blocks[LAYER_IDX].register_forward_hook(make_step1_hook(ut, a_adp))
        try:
            gen_ok = bool(_score_item(generate_reply(model, cfg, tok, it["prompt"], max_new_tokens=36)["text"], it["expected"], ev))
        finally:
            hg.remove()
    return {"dm_fix": dm_fix, "kl_fix": kl_fix, "rk1_fix": int(rk_fix == 1),
            "a_adp": a_adp, "kl_adp": kl_adp, "rk1_adp": int(rk_adp == 1),
            "safe_adp": int(a_adp is not None and kl_adp <= 0.025), "gen_adp": int(gen_ok)}

def main():
    raw = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    if GUPPY_CKPT is None:
        raise FileNotFoundError(f"Donor GuppyLM checkpoint (*Guppy*.pt) not found in {DATA_DIR}")
    m_donor, cfg_a, tok_a, _ = load_guppy(GUPPY_CKPT)
    m_target, cfg_b, tok_b, _ = load_guppy(MORB_V2)
    tok_match = (tok_a.get_vocab() == tok_b.get_vocab())
    for m in (m_donor, m_target):
        for p in m.parameters():
            p.requires_grad_(False)

    diag = [x for x in raw if x.get("split") == "diagnostic"]
    test_items = [x for x in raw if x.get("split") in ("validation", "heldout")]
    Xa, Xb = [], []
    for it in diag:
        al = aligned_tail(tok_b, it["prompt"], it["expected"], cfg_b.max_seq_len)
        if al is not None:
            Xa.append(get_hidden_l3(m_donor, al[0]))
            Xb.append(get_hidden_l3(m_target, al[0]))
    P_sub, cka_cent, cka_norm = fit_subspace(np.stack(Xa), np.stack(Xb), k=16)

    rng = np.random.default_rng(42)
    methods = ["Native Target QP", "Donor QP (Same Boundary)", "Subspace Procrustes (k=16)", "Random Control"]
    agg = {k: {"cos": [], "res": []} for k in methods}

    for it in test_items:
        al = aligned_tail(tok_b, it["prompt"], it["expected"], cfg_b.max_seq_len)
        if al is None:
            continue
        ctx_ids, c_tid = al
        ev = it.get("eval_method", "contains_keyword")
        if _score_item(generate_reply(m_target, cfg_b, tok_b, it["prompt"], max_new_tokens=36)["text"], it["expected"], ev):
            continue
        with torch.no_grad():
            o0 = m_target(torch.tensor([ctx_ids], dtype=torch.long))
            l0 = (o0[0][0, -1, :] if isinstance(o0, tuple) else o0[0, -1, :]).detach().float()
        rk0 = int((l0 > l0[c_tid]).sum().item()) + 1
        if not (2 <= rk0 <= 5):
            continue

        comp_ids = [int(t) for t in torch.topk(l0, 6).indices.tolist() if int(t) != c_tid][:5]
        b_tgt = np.maximum(0.0, np.array([float(l0[w].item() - l0[c_tid].item()) for w in comp_ids]) + DELTA)
        u_nat = qp_fixed_boundary(m_target, LAYER_IDX, ctx_ids, c_tid, comp_ids, b_tgt)
        u_don = qp_fixed_boundary(m_donor, LAYER_IDX, ctx_ids, c_tid, comp_ids, b_tgt)
        if u_nat is None or u_don is None:
            continue

        nat_eval = eval_direction(m_target, cfg_b, tok_b, it, ctx_ids, c_tid, comp_ids, l0, u_nat, 0.25)
        if nat_eval["a_adp"] is None:
            continue
        a_ref = nat_eval["a_adp"]
        u_sub = P_sub @ u_don
        u_sub = u_sub / (np.linalg.norm(u_sub) + 1e-12)
        u_rnd = rng.standard_normal(len(u_nat))
        u_rnd = u_rnd / (np.linalg.norm(u_rnd) + 1e-12)

        for name, uv in [("Native Target QP", u_nat), ("Donor QP (Same Boundary)", u_don),
                         ("Subspace Procrustes (k=16)", u_sub), ("Random Control", u_rnd)]:
            agg[name]["cos"].append(float(np.dot(u_nat, uv)))
            agg[name]["res"].append(eval_direction(m_target, cfg_b, tok_b, it, ctx_ids, c_tid, comp_ids, l0, uv, a_ref))

    n_ev = len(agg["Native Target QP"]["cos"])
    lines = [
        f"# 🔬 Звіт v1.7 / GEO-08c: Controlled Same-Boundary Cross-Model Transfer (`N={n_ev}` Frozen Near-Misses)",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Donor:** `{GUPPY_CKPT.name}` → **Target:** `{MORB_V2.name}` (`L{LAYER_IDX}/6`) | **Тотожність токенізаторів:** `{tok_match}`",
        f"- **Навчання (`Diagnostic N={len(Xa)}`):** `CKA_centered = {cka_cent:.4f}` | `CKA_row_norm = {cka_norm:.4f}`",
        "- **Контроль умов:** обидві моделі оптимізують **ідентичні конкуренти `comp_ids` та зазори `b_target`** цільової моделі.",
        "",
        "| Напрямок корекції | Mean `cos` | Fixed `α*`: `Δm` / `Rank=1` | Adaptive `α ≤ 3.0`: `Rank=1` | Safe (`KL ≤ 0.025`) | Mean `KL_adp` | Gen Pass |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name in methods:
        rs = agg[name]["res"]
        mc = float(np.mean(agg[name]["cos"]))
        dmf = float(np.mean([r["dm_fix"] for r in rs]))
        rkf = sum(r["rk1_fix"] for r in rs)
        rka = sum(r["rk1_adp"] for r in rs)
        sfa = sum(r["safe_adp"] for r in rs)
        kla = float(np.mean([r["kl_adp"] for r in rs if r["a_adp"] is not None])) if rka > 0 else 0.0
        gna = sum(r["gen_adp"] for r in rs)
        lines.append(
            f"| **{name}** | `{mc:+.4f}` | `{dmf:+.4f}` / `{rkf}/{n_ev}` | **`{rka}/{n_ev}`** | **`{sfa}/{n_ev}`** | `{kla:.5f}` | **`{gna}/{n_ev}`** |"
        )
    out = Path.home() / "CGE-Studio" / "reports" / "v17" / "Stage3_GEO08c_ControlledTransfer_Report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
