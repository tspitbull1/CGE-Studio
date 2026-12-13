import numpy as np
import torch

def build_local_cluster_direction(cluster_err_acts: np.ndarray, corr_acts: np.ndarray) -> torch.Tensor:
    """u_local = normalize(mu_correct - mu_cluster_error)"""
    mu_c = corr_acts.mean(axis=0)
    mu_e = cluster_err_acts.mean(axis=0)
    v = torch.tensor(mu_c - mu_e, dtype=torch.float32)
    return v / (v.norm() + 1e-8)
