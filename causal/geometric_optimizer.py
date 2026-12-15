from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
import torch
import torch.nn.functional as F

@dataclass
class OptimizationResult:
    decision: str          # SOLVED | ABSTAIN_CONFIDENT | ABSTAIN_HIGH_RISK | QP_FAILED | NO_FEASIBLE
    risk_tier: str         # NONE | LOW_RISK | ELEVATED_RISK | HIGH_RISK
    gap12: float
    m0: float
    alpha: float
    kl_est: float
    kl_actual: float
    kkt_ok: bool
    direction: torch.Tensor | None

def solve_multitoken_qp(G: np.ndarray, b: np.ndarray, reg: float = 1e-6):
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
    q = M @ lam - b
    primal_viol = float(np.max(np.maximum(0.0, -q)))
    dual_viol = float(np.max(np.maximum(0.0, -lam)))
    comp_viol = float(np.max(np.abs(lam * q)))
    stat_viol = float(np.linalg.norm(q - np.maximum(0.0, q)))
    ok = (
        bool(res.success) and np.isfinite(d).all()
        and (primal_viol <= 1e-4) and (dual_viol <= 1e-7)
        and (comp_viol <= 1e-4) and (stat_viol <= 1e-4)
    )
    return d, ok

def make_step1_hook(direction: torch.Tensor, alpha: float):
    u = direction / (direction.norm() + 1e-8)
    delta = alpha * u
    state = {"step": 0}
    def _hook(_m, _i, out):
        s = state["step"]
        state["step"] += 1
        if s > 0:
            return out
        h = out[0] if isinstance(out, tuple) else out
        h2 = h.clone()
        h2[:, -1, :] = h2[:, -1, :] + delta.to(h.device, h.dtype)
        return (h2,) + out[1:] if isinstance(out, tuple) else h2
    return _hook

def optimize_local_boundary(
    model, layer_idx: int, ctx_ids: list[int], c_tid: int,
    top_k: int = 5, delta: float = 0.05, tau_gap: float = 0.25,
    max_kl_auto: float = 0.025, blind_gate: bool = True,
) -> OptimizationResult:
    with torch.no_grad():
        out = model(torch.tensor([ctx_ids], dtype=torch.long))
        logits0 = (out[0][0, -1, :] if isinstance(out, tuple) else out[0, -1, :]).detach().float()
    probs0 = F.softmax(logits0, dim=-1)
    top2 = torch.topk(logits0, 2).values
    gap12 = float(top2[0].item() - top2[1].item())
    w1 = int(logits0.argmax().item())
    m0 = float(logits0[w1].item() - logits0[c_tid].item())

    if blind_gate and gap12 > tau_gap:
        return OptimizationResult("ABSTAIN_CONFIDENT", "NONE", gap12, m0, 0.0, 0.0, 0.0, True, None)
    if m0 <= -delta:
        return OptimizationResult("SOLVED", "LOW_RISK", gap12, m0, 0.0, 0.0, 0.0, True, None)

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
        margins.append(float(logits0[w_tid].item() - logits0[c_tid].item()))

    d_qp, qp_ok = solve_multitoken_qp(np.stack(grads, axis=0), np.maximum(0.0, np.array(margins) + delta))
    if not qp_ok:
        return OptimizationResult("QP_FAILED", "NONE", gap12, m0, 0.0, 0.0, 0.0, False, None)
    u_qp = torch.tensor(d_qp, dtype=torch.float32)
    u_qp = u_qp / (u_qp.norm() + 1e-12)

    def eval_step(a: float):
        hk = make_step1_hook(u_qp, a)
        hr = model.blocks[layer_idx].register_forward_hook(hk)
        try:
            with torch.no_grad():
                om = model(torch.tensor([ctx_ids], dtype=torch.long))
                lm = (om[0][0, -1, :] if isinstance(om, tuple) else om[0, -1, :]).detach().float()
            wm = max(float(lm[w].item() - lm[c_tid].item()) for w in comp_ids)
            rk = int((lm > lm[c_tid]).sum().item()) + 1
            kv = float(F.kl_div(F.log_softmax(lm, dim=-1), probs0, reduction="sum").item())
            return wm, rk, kv
        finally:
            hr.remove()

    _, _, klp = eval_step(+0.02)
    _, _, klm = eval_step(-0.02)
    h_kl = (klp + klm) / (0.02 ** 2)

    for i in range(1, 61):
        a = round(i * 0.025, 4)
        wm, rk, kv = eval_step(a)
        if wm <= -delta and rk == 1:
            kl_est = 0.5 * h_kl * (a ** 2)
            tier = "LOW_RISK" if kv <= 0.004 else ("ELEVATED_RISK" if kv <= 0.025 else "HIGH_RISK")
            if kv > max_kl_auto:
                return OptimizationResult("ABSTAIN_HIGH_RISK", tier, gap12, m0, a, kl_est, kv, True, u_qp)
            return OptimizationResult("SOLVED", tier, gap12, m0, a, kl_est, kv, True, u_qp)
    return OptimizationResult("NO_FEASIBLE", "HIGH_RISK", gap12, m0, 0.0, 0.5 * h_kl * (1.5 ** 2), 0.0, True, None)
