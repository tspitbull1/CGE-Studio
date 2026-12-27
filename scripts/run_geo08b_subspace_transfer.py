import json
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from benchmark.evaluator import _score_item
from causal.geometric_optimizer import make_step1_hook, optimize_local_boundary, solve_multitoken_qp
from models.guppy.loader import format_chatml, generate_reply, load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v2_clean.jsonl"
MORB_V2 = DATA_DIR / "validated_models" / "MorbLM_v0.2_LASER_win.pt"
if not MORB_V2.exists():
    MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"
_GUPPY_CANDS = [p for p in sorted(DATA_DIR.rglob("*Guppy*.pt")) if "Morb" not in p.name] if DATA_DIR.exists() else []
GUPPY_CKPT = _GUPPY_CANDS[0] if _GUPPY_CANDS else None
LAYER_IDX = 3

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

def fit_mappings(Xa: np.ndarray, Xb: np.ndarray, k: int = 16):
    Ac, Bc = Xa - Xa.mean(axis=0), Xb - Xb.mean(axis=0)
    # 1. Full-space Procrustes (D x D)
    U, _, Vt = np.linalg.svd(Bc.T @ Ac, full_matrices=False)
    R_full = U @ Vt
    # 2. Subspace Procrustes (rank-k SVD basis)
    _, _, Vta = np.linalg.svd(Ac, full_matrices=False)
    _, _, Vtb = np.linalg.svd(Bc, full_matrices=False)
    Ua, Ub = Vta[:k].T, Vtb[:k].T          # (D, k)
    Uk, _, Vtk = np.linalg.svd((Bc @ Ub).T @ (Ac @ Ua), full_matrices=False)
    Rk = Uk @ Vtk                           # (k, k)
    P_sub = Ub @ Rk @ Ua.T                  # (D, D) rank-k operator
    # Linear CKA (raw and L2-row-normalized)
    cka_raw = float((np.linalg.norm(Bc @ Ac.T) ** 2) / (np.linalg.norm(Ac @ Ac.T) * np.linalg.norm(Bc @ Bc.T) + 1e-12))
    An = Ac / (np.linalg.norm(Ac, axis=1, keepdims=True) + 1e-12)
    Bn = Bc / (np.linalg.norm(Bc, axis=1, keepdims=True) + 1e-12)
    cka_norm = float((np.linalg.norm(Bn @ An.T) ** 2) / (np.linalg.norm(An @ An.T) * np.linalg.norm(Bn @ Bn.T) + 1e-12))
    return R_full, P_sub, cka_raw, cka_norm

def get_donor_qp_dir(model, layer_idx: int, ctx_ids: list[int], c_tid: int, top_k: int = 5):
    with torch.no_grad():
        out = model(torch.tensor([ctx_ids], dtype=torch.long))
        logits0 = (out[0][0, -1, :] if isinstance(out, tuple) else out[0, -1, :]).detach().float()
    comp_ids = [int(t) for t in torch.topk(logits0, top_k + 1).indices.tolist() if int(t) != c_tid][:top_k]
    grads, margins = [], []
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
        margins.append(max(0.05, float(logits0[w_tid].item() - logits0[c_tid].item()) + 0.05))
    d, ok = solve_multitoken_qp(np.stack(grads, axis=0), np.array(margins))
    if not ok or np.linalg.norm(d) < 1e-9:
        return None
    return d / np.linalg.norm(d)

def main():
    raw = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    if GUPPY_CKPT is None:
        raise FileNotFoundError(f"Donor GuppyLM checkpoint (*Guppy*.pt) not found in {DATA_DIR}")
    m_donor, cfg_a, tok_a, _ = load_guppy(GUPPY_CKPT)
    m_target, cfg_b, tok_b, _ = load_guppy(MORB_V2)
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
    R_full, P_sub, cka_raw, cka_norm = fit_mappings(np.stack(Xa), np.stack(Xb), k=16)

    rng = np.random.default_rng(42)
    methods = ["Native Target QP", "Unmapped Donor (u_donor)", "Subspace Procrustes (k=16)",
               "Full-Space Procrustes (D×D)", "Random Control"]
    agg = {k: {"cos": [], "dm": [], "kl": [], "rk1": 0, "gen_pass": 0} for k in methods}
    n_eval = 0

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

        res_b = optimize_local_boundary(m_target, LAYER_IDX, ctx_ids, c_tid, max_kl_auto=1.0, blind_gate=False)
        u_don = get_donor_qp_dir(m_donor, LAYER_IDX, ctx_ids, c_tid)
        if res_b.direction is None or u_don is None or res_b.alpha <= 0:
            continue

        n_eval += 1
        w1 = int(l0.argmax().item())
        m0 = float(l0[w1].item() - l0[c_tid].item())
        p0 = F.softmax(l0, dim=-1)
        u_nat = res_b.direction.numpy()
        u_sub = P_sub @ u_don
        u_sub = u_sub / (np.linalg.norm(u_sub) + 1e-12)
        u_ful = R_full @ u_don
        u_ful = u_ful / (np.linalg.norm(u_ful) + 1e-12)
        u_rnd = rng.standard_normal(len(u_nat))
        u_rnd = u_rnd / (np.linalg.norm(u_rnd) + 1e-12)

        dirs = {"Native Target QP": u_nat, "Unmapped Donor (u_donor)": u_don,
                "Subspace Procrustes (k=16)": u_sub, "Full-Space Procrustes (D×D)": u_ful, "Random Control": u_rnd}
        for name, u_vec in dirs.items():
            ut = torch.tensor(u_vec, dtype=torch.float32)
            agg[name]["cos"].append(float(np.dot(u_nat, u_vec)))
            hr = m_target.blocks[LAYER_IDX].register_forward_hook(make_step1_hook(ut, res_b.alpha))
            try:
                with torch.no_grad():
                    om = m_target(torch.tensor([ctx_ids], dtype=torch.long))
                    lm = (om[0][0, -1, :] if isinstance(om, tuple) else om[0, -1, :]).detach().float()
                agg[name]["dm"].append(m0 - float(lm[w1].item() - lm[c_tid].item()))
                agg[name]["kl"].append(float(F.kl_div(F.log_softmax(lm, dim=-1), p0, reduction="sum").item()))
                agg[name]["rk1"] += int((int((lm > lm[c_tid]).sum().item()) + 1) == 1)
            finally:
                hr.remove()

            hg = m_target.blocks[LAYER_IDX].register_forward_hook(make_step1_hook(ut, res_b.alpha))
            try:
                ok_g = bool(_score_item(generate_reply(m_target, cfg_b, tok_b, it["prompt"], max_new_tokens=36)["text"], it["expected"], ev))
                agg[name]["gen_pass"] += int(ok_g)
            finally:
                hg.remove()

    lines = [
        "# 🌉 Звіт v1.7 / GEO-08b: Subspace vs Full-Space Cross-Model Transfer (`N=18` Frozen Near-Misses)",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Donor (Model A):** `{GUPPY_CKPT.name}` → **Target (Model B):** `{MORB_V2.name}` (`L{LAYER_IDX}/6`)",
        f"- **Навчання (`Diagnostic N={len(Xa)}`):** `CKA_raw = {cka_raw:.4f}` | `CKA_norm = {cka_norm:.4f}`",
        f"- **Тестова вибірка (`Validation + HeldOut`):** **`N={n_eval}`** `near-miss` конфліктів (інтервенція при `α*` цільової моделі)",
        "",
        "| Напрямок корекції | Mean `cos(u, u_native)` | Mean `Δm` (зсув межі) | Mean `KL` | Full-Vocab `Rank(c)=1` | Generation Pass |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name in methods:
        d = agg[name]
        lines.append(
            f"| **{name}** | `{np.mean(d['cos']):+.4f}` | `{np.mean(d['dm']):+.4f}` | `{np.mean(d['kl']):.5f}` "
            f"| **`{d['rk1']}/{n_eval}`** | **`{d['gen_pass']}/{n_eval}`** |"
        )
    out = Path.home() / "CGE-Studio" / "reports" / "v17" / "Stage2_GEO08b_SubspaceTransfer_Report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
