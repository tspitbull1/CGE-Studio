import numpy as np
from diagnostics.error_clustering import cosine_kmeans, cosine_silhouette

def _pair_agreement(l1: np.ndarray, l2: np.ndarray) -> float:
    """Rand-подібна узгодженість розбиттів (стабільність кластерів між різними seed)."""
    n = len(l1)
    if n < 2:
        return 1.0
    a1 = (l1[:, None] == l1[None, :])
    a2 = (l2[:, None] == l2[None, :])
    triu = np.triu_indices(n, k=1)
    return round(float(np.mean(a1[triu] == a2[triu])), 4)

def validate_error_clusters(err_acts: np.ndarray, corr_acts: np.ndarray, k: int = 2) -> dict:
    if len(err_acts) < 4:
        return {"k": 1, "err_sil": 0.0, "ctrl_sil": 0.0, "stability": 0.0, "labels": np.zeros(len(err_acts), dtype=int), "scenario": "Сценарій C (замало помилок)"}

    lbl_base = cosine_kmeans(err_acts, k=k, seed=42)
    err_sil = cosine_silhouette(err_acts, lbl_base)

    # Стабільність across seeds
    stabs = [_pair_agreement(lbl_base, cosine_kmeans(err_acts, k=k, seed=s)) for s in (7, 19, 101, 202)]
    stability = round(float(np.mean(stabs)), 4)

    # Контроль: випадкова підвибірка правильних прикладів того самого розміру
    rng = np.random.default_rng(42)
    m = min(len(err_acts), len(corr_acts))
    ctrl_sub = corr_acts[rng.choice(len(corr_acts), size=m, replace=False)] if m >= 4 else corr_acts
    ctrl_lbl = cosine_kmeans(ctrl_sub, k=k, seed=42)
    ctrl_sil = cosine_silhouette(ctrl_sub, ctrl_lbl)

    if err_sil > max(0.15, ctrl_sil + 0.05) and stability >= 0.75:
        scenario = "Сценарій A (стабільні кластери помилок)"
    elif err_sil > 0.08 and stability >= 0.65:
        scenario = "Сценарій B (слабка локальна структура)"
    else:
        scenario = "Сценарій C (кластери не підтверджені)"

    return {"k": k, "err_sil": err_sil, "ctrl_sil": ctrl_sil, "stability": stability, "labels": lbl_base, "scenario": scenario}
