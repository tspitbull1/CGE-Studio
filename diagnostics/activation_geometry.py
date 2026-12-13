import numpy as np

def compute_activation_metrics(acts: np.ndarray, mean_vec: np.ndarray, k_neighbors: int = 3) -> list[dict]:
    """Обчислює activation_norm, cosine_to_mean та local_density (середня cos-схожість до k найближчих сусідів)."""
    if len(acts) == 0:
        return []
    norms = np.linalg.norm(acts, axis=1) + 1e-8
    u = acts / norms[:, None]
    m_u = mean_vec / (np.linalg.norm(mean_vec) + 1e-8)
    cos_mean = u @ m_u

    sim = u @ u.T
    np.fill_diagonal(sim, -1.0)
    k = min(k_neighbors, max(len(acts) - 1, 1))

    out = []
    for i in range(len(acts)):
        top_k = np.sort(sim[i])[-k:] if len(acts) > 1 else np.array([0.0])
        out.append({
            "activation_norm": round(float(norms[i]), 4),
            "cosine_to_mean": round(float(cos_mean[i]), 4),
            "local_density": round(float(np.mean(top_k)), 4),
        })
    return out
