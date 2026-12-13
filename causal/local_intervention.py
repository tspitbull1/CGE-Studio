import torch

def make_additive_local_hook(direction: torch.Tensor, alpha: float):
    """h' = h + alpha * u_local"""
    if abs(alpha) < 1e-7:
        return None
    u = direction / (direction.norm() + 1e-8)
    delta = alpha * u
    def _hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        h2 = h + delta.to(h.device, h.dtype)
        return (h2,) + out[1:] if isinstance(out, tuple) else h2
    return _hook

def compute_lcr(target_fixed: int, correct_degraded: int, eps: float = 0.5) -> float:
    return round(float(target_fixed) / (float(correct_degraded) + eps), 4)
