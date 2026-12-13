import math
import numpy as np

def mcnemar_exact_p(base_correct: list[int], mod_correct: list[int]) -> tuple[float, int, int]:
    b = sum(1 for x, y in zip(base_correct, mod_correct) if x == 0 and y == 1)
    c = sum(1 for x, y in zip(base_correct, mod_correct) if x == 1 and y == 0)
    n = b + c
    if n == 0:
        return 1.0, b, c
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return round(float(min(1.0, 2.0 * tail)), 5), b, c

def bootstrap_delta_ci(base_correct: list[int], mod_correct: list[int], n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    a = np.array(base_correct, dtype=np.float32)
    b = np.array(mod_correct, dtype=np.float32)
    n = len(a)
    if n == 0:
        return 0.0, 0.0
    idx = rng.integers(0, n, size=(n_boot, n))
    deltas = (b[idx].mean(axis=1) - a[idx].mean(axis=1)) * 100.0
    return round(float(np.percentile(deltas, 2.5)), 2), round(float(np.percentile(deltas, 97.5)), 2)

def holm_bonferroni(p_values: list[float], alpha: float = 0.05) -> list[bool]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    passed = [False] * m
    for rank, idx in enumerate(order):
        if p_values[idx] <= alpha / (m - rank):
            passed[idx] = True
        else:
            break
    return passed
