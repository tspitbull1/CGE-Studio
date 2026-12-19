#!/usr/bin/env python3
"""
CGE-Studio v1.18 — ATG & Second-Order Jet Minimal Reproduction.
Tests on synthetic exact/integer tensors with strict train/val/heldout splits,
random-direction controls, and permutation controls.
Does not touch frozen GEO-stack directories (v1.7.0..HEAD).
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np


def ridge_fit(X: np.ndarray, y: np.ndarray, lam: float = 1e-2) -> np.ndarray:
    """Closed-form Ridge regression with bias term."""
    Xb = np.hstack([X, np.ones((X.shape[0], 1))])
    d = Xb.shape[1]
    reg = lam * np.eye(d)
    reg[-1, -1] = 0.0
    return np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y)


def ridge_predict(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    Xb = np.hstack([X, np.ones((X.shape[0], 1))])
    return Xb @ w


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def run_jet_second_order_experiment(seed: int = 42, dim: int = 16) -> dict:
    """
    Tests (z1 + xi*y1)(z2 + xi*y2) = z1*z2 + xi*(z1*y2 + y1*z2) + xi^2*(y1*y2).
    Evaluates whether the cross-term (z1*y2 + y1*z2) beats 1st-order & controls.
    """
    rng = np.random.default_rng(seed)
    n_train, n_val, n_heldout = 400, 150, 150
    n_total = n_train + n_val + n_heldout

    z1 = rng.normal(0.0, 1.0, size=(n_total, dim))
    y1 = rng.normal(0.0, 1.0, size=(n_total, dim))
    z2 = rng.normal(0.0, 1.0, size=(n_total, dim))
    y2 = rng.normal(0.0, 1.0, size=(n_total, dim))

    w_base = rng.normal(0.0, 0.5, size=(dim,))
    w_cross = rng.normal(0.0, 1.0, size=(dim,))
    cross_term = z1 * y2 + y1 * z2
    quad_term = y1 * y2
    noise = rng.normal(0.0, 0.25, size=(n_total,))

    target = (z1 * z2) @ w_base + cross_term @ w_cross + noise

    X_first = np.hstack([z1, z2, y1, y2, z1 * z2])
    X_jet = np.hstack([X_first, cross_term, quad_term])

    rand_proj = rng.normal(0.0, 1.0, size=(X_first.shape[1], 2 * dim))
    rand_proj /= np.linalg.norm(rand_proj, axis=0, keepdims=True) + 1e-12
    rand_feats = X_first @ rand_proj
    X_rand_ctrl = np.hstack([X_first, rand_feats])

    perm_idx = rng.permutation(n_total)
    X_perm_ctrl = np.hstack([X_first, cross_term[perm_idx], quad_term[perm_idx]])

    sl_tr = slice(0, n_train)
    sl_va = slice(n_train, n_train + n_val)
    sl_ho = slice(n_train + n_val, n_total)

    results = {}
    for name, X in [
        ("first_order_baseline", X_first),
        ("jet_second_order", X_jet),
        ("random_control", X_rand_ctrl),
        ("permutation_control", X_perm_ctrl),
    ]:
        w = ridge_fit(X[sl_tr], target[sl_tr], lam=1e-1)
        results[name] = {
            "val_r2": round(r2_score(target[sl_va], ridge_predict(X[sl_va], w)), 6),
            "heldout_r2": round(r2_score(target[sl_ho], ridge_predict(X[sl_ho], w)), 6),
        }

    jet_ho = results["jet_second_order"]["heldout_r2"]
    base_ho = results["first_order_baseline"]["heldout_r2"]
    rand_ho = results["random_control"]["heldout_r2"]
    perm_ho = results["permutation_control"]["heldout_r2"]

    gate_pass = (jet_ho > base_ho + 0.15) and (jet_ho > rand_ho + 0.15) and (jet_ho > perm_ho + 0.15)
    return {
        "splits": {"train": n_train, "val": n_val, "heldout": n_heldout},
        "dim": dim,
        "metrics": results,
        "delta_heldout_vs_first_order": round(jet_ho - base_ho, 6),
        "gate_pass": gate_pass,
    }


def p_adic_valuation_and_deriv(x: int, p: int) -> tuple[int, int]:
    """
    For integer x = p^m * u (gcd(u, p) = 1):
    returns (m, leading_deriv_term = m * p^(m-1) * u).
    """
    if x == 0:
        return 0, 0
    m = 0
    u = x
    while u % p == 0:
        u //= p
        m += 1
    deriv = 0 if m == 0 else m * (p ** (m - 1)) * u
    return m, deriv


def run_padic_multiplicity_experiment(seed: int = 42, p: int = 3, dim: int = 8) -> dict:
    """
    Tests exact integer tensors where class depends on p-adic multiplicity:
      class 0: coprime to p (m = 0)
      class 1: simple multiplicity (m = 1)
      class 2: higher multiplicity (m >= 2)
    Magnitudes are matched across classes so naive float/norm baselines fail.
    """
    rng = np.random.default_rng(seed)
    n_train, n_val, n_heldout = 450, 150, 150
    n_total = n_train + n_val + n_heldout

    labels = rng.integers(0, 3, size=(n_total,))
    X_int = np.zeros((n_total, dim), dtype=np.int64)

    for i in range(n_total):
        cls = int(labels[i])
        for j in range(dim):
            if cls == 0:
                val = int(rng.integers(18, 90))
                while val % p == 0:
                    val += 1
            elif cls == 1:
                u = int(rng.integers(6, 30))
                while u % p == 0:
                    u += 1
                val = p * u
            else:
                u = int(rng.integers(2, 10))
                while u % p == 0:
                    u += 1
                val = (p ** 2) * u
            sign = -1 if rng.random() < 0.5 else 1
            X_int[i, j] = sign * val

    X_float = X_int.astype(np.float64)
    norms = np.linalg.norm(X_float, axis=1, keepdims=True)
    X_naive = np.hstack([X_float / 100.0, norms / 100.0])

    vals_m = np.zeros((n_total, dim), dtype=np.float64)
    derivs = np.zeros((n_total, dim), dtype=np.float64)
    for i in range(n_total):
        for j in range(dim):
            m, d_val = p_adic_valuation_and_deriv(int(X_int[i, j]), p)
            vals_m[i, j] = float(m)
            derivs[i, j] = np.log1p(abs(d_val))
    X_padic = np.hstack([vals_m, derivs])

    rand_mat = rng.normal(0.0, 1.0, size=(X_naive.shape[1], X_padic.shape[1]))
    X_rand = X_naive @ rand_mat

    scale = np.max(np.abs(X_float)) / 127.0
    X_q_int = np.round(X_float / scale).astype(np.int64)
    q_m = np.zeros((n_total, dim), dtype=np.float64)
    for i in range(n_total):
        for j in range(dim):
            m, _ = p_adic_valuation_and_deriv(int(X_q_int[i, j]), p)
            q_m[i, j] = float(m)
    X_quant_padic = np.hstack([q_m, X_naive])

    Y_oh = np.eye(3)[labels]
    sl_tr = slice(0, n_train)
    sl_va = slice(n_train, n_train + n_val)
    sl_ho = slice(n_train + n_val, n_total)

    def eval_acc(X: np.ndarray) -> dict:
        W = ridge_fit(X[sl_tr], Y_oh[sl_tr], lam=1e-1)
        val_pred = np.argmax(ridge_predict(X[sl_va], W), axis=1)
        ho_pred = np.argmax(ridge_predict(X[sl_ho], W), axis=1)
        return {
            "val_acc": round(float(np.mean(val_pred == labels[sl_va])), 6),
            "heldout_acc": round(float(np.mean(ho_pred == labels[sl_ho])), 6),
        }

    results = {
        "naive_float_baseline": eval_acc(X_naive),
        "exact_padic_atg": eval_acc(X_padic),
        "random_control": eval_acc(X_rand),
        "lossy_quantized_padic": eval_acc(X_quant_padic),
    }

    atg_ho = results["exact_padic_atg"]["heldout_acc"]
    naive_ho = results["naive_float_baseline"]["heldout_acc"]
    rand_ho = results["random_control"]["heldout_acc"]

    gate_pass = (atg_ho >= 0.95) and (atg_ho > naive_ho + 0.30) and (atg_ho > rand_ho + 0.30)
    return {
        "prime_p": p,
        "splits": {"train": n_train, "val": n_val, "heldout": n_heldout},
        "dim": dim,
        "metrics": results,
        "gate_pass": gate_pass,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CGE-Studio v1.18 ATG Reproduction")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prime", type=int, default=3)
    parser.add_argument(
        "--out",
        type=str,
        default="reports/atg/Stage18_ATG180_Reproduction.json",
    )
    args = parser.parse_args()

    jet_res = run_jet_second_order_experiment(seed=args.seed)
    padic_res = run_padic_multiplicity_experiment(seed=args.seed, p=args.prime)
    overall_pass = bool(jet_res["gate_pass"] and padic_res["gate_pass"])

    report = {
        "repo_version": (Path(__file__).resolve().parent.parent / "VERSION").read_text(encoding="utf-8").strip(),
        "version": "v1.18.0-draft",
        "experiment": "ATG180_Synthetic_Reproduction",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "jet_second_order": jet_res,
        "padic_multiplicity": padic_res,
        "overall_gate_pass": overall_pass,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=== CGE-Studio v1.18 ATG Reproduction ===")
    print(f"[JET]   1st-order heldout R2: {jet_res['metrics']['first_order_baseline']['heldout_r2']}")
    print(f"[JET]   2nd-order heldout R2: {jet_res['metrics']['jet_second_order']['heldout_r2']}")
    print(f"[JET]   Random ctrl heldout:  {jet_res['metrics']['random_control']['heldout_r2']}")
    print(f"[JET]   Gate PASS:            {jet_res['gate_pass']}")
    print(f"[PADIC] Naive float heldout:  {padic_res['metrics']['naive_float_baseline']['heldout_acc']}")
    print(f"[PADIC] Exact p-adic heldout: {padic_res['metrics']['exact_padic_atg']['heldout_acc']}")
    print(f"[PADIC] Lossy quant heldout:  {padic_res['metrics']['lossy_quantized_padic']['heldout_acc']}")
    print(f"[PADIC] Gate PASS:            {padic_res['gate_pass']}")
    print(f"Report saved to: {out_path}")


if __name__ == "__main__":
    main()
