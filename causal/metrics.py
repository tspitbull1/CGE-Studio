import numpy as np

def compute_geometric_distance(acts_base: np.ndarray, acts_mod: np.ndarray, weight_delta_norm: float = 0.0) -> float:
    diff = np.linalg.norm(acts_mod - acts_base, axis=1)
    base_n = np.linalg.norm(acts_base, axis=1) + 1e-8
    return round(float(np.mean(diff / base_n)) + float(weight_delta_norm), 6)

def compute_gls(delta_acc_val: float, forget_rate: float, d_g: float, lam: float = 2.0, eps: float = 0.01) -> float:
    return round(float((delta_acc_val - lam * forget_rate) / (eps + max(d_g, 0.0))), 4)
