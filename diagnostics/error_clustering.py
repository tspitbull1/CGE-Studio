import numpy as np

def cosine_kmeans(acts: np.ndarray, k: int = 2, seed: int = 42, iters: int = 25) -> np.ndarray:
    n = len(acts)
    if n <= k:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    u = acts / (np.linalg.norm(acts, axis=1, keepdims=True) + 1e-8)
    centers = u[rng.choice(n, size=k, replace=False)].copy()
    labels = np.zeros(n, dtype=int)
    for _ in range(iters):
        sims = u @ centers.T
        new_labels = np.argmax(sims, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            mask = labels == c
            if mask.any():
                m = u[mask].mean(axis=0)
                centers[c] = m / (np.linalg.norm(m) + 1e-8)
    return labels

def cosine_silhouette(acts: np.ndarray, labels: np.ndarray) -> float:
    n = len(acts)
    uniq = np.unique(labels)
    if n < 3 or len(uniq) < 2:
        return 0.0
    u = acts / (np.linalg.norm(acts, axis=1, keepdims=True) + 1e-8)
    dist = 1.0 - np.clip(u @ u.T, -1.0, 1.0)
    scores = []
    for i in range(n):
        same = (labels == labels[i])
        same[i] = False
        a_i = float(dist[i, same].mean()) if same.any() else 0.0
        b_i = min(float(dist[i, labels == c].mean()) for c in uniq if c != labels[i])
        denom = max(a_i, b_i, 1e-8)
        scores.append((b_i - a_i) / denom)
    return round(float(np.mean(scores)), 4)
