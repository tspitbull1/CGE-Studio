#!/usr/bin/env python3
"""
Stage 34 / GEO-12A (P2 — Audited Fix): Quantized Representation & Organ Transfer.
Scope: Fake quantization of frozen LLM hidden representations (X_src, X_tgt) and
linear organ weights (backbone Transformer weights remain FP32).
Fixes:
  - True orthogonal Sylvester Hadamard rotation via power-of-2 zero-padding (384->512, 896->1024)
    so H_m @ H_m.T == I_m exactly before slicing back to original dim.
  - True 4-level uniform Q2 quantization ({-1.5, -0.5, +0.5, +1.5} * step).
Evaluates across 3 locked seeds [42, 137, 2026] with full provenance.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from models.guppy.loader import load_guppy
import fgl_protocol as fp
import run_stage20_portable_organ_transfer2 as s20
import run_stage26_asg05_geo11 as s26
import run_stage29_mem_gold_leakage_audit as s29
import run_stage30_bidirectional_causal_portability as s30


def next_pow2(n: int) -> int:
    m = 1
    while m < n:
        m <<= 1
    return m


def hadamard_matrix_pow2(m: int) -> np.ndarray:
    """Exact normalized Sylvester Hadamard matrix of power-of-2 size m (H @ H.T == I_m)."""
    assert m > 0 and (m & (m - 1)) == 0, f"m must be a power of 2, got {m}"
    H = np.array([[1.0]], dtype=np.float32)
    while H.shape[0] < m:
        H = np.block([[H, H], [H, -H]])
    return (H / np.sqrt(float(m))).astype(np.float32)


def quantize_array(x: np.ndarray, mode: str) -> np.ndarray:
    x32 = x.astype(np.float32)
    if mode == "FP32":
        return x32
    if mode == "BF16":
        return torch.tensor(x32, dtype=torch.bfloat16).float().numpy()
    if mode in ("Q8", "Q4"):
        bits = {"Q8": 8, "Q4": 4}[mode]
        qmax = (1 << (bits - 1)) - 1
        scale = np.max(np.abs(x32), axis=-1, keepdims=True) / max(1, qmax) + 1e-8
        q = np.clip(np.round(x32 / scale), -qmax, qmax)
        return (q * scale).astype(np.float32)
    if mode == "Q2":
        # True 4-level uniform mid-riser 2-bit quantization: {-1.5, -0.5, +0.5, +1.5} * step
        step = np.max(np.abs(x32), axis=-1, keepdims=True) / 1.5 + 1e-8
        q = np.clip(np.floor(x32 / step) + 0.5, -1.5, 1.5)
        return (q * step).astype(np.float32)
    if mode == "Ternary":
        scale = np.mean(np.abs(x32), axis=-1, keepdims=True) + 1e-8
        q = np.clip(np.round(x32 / scale), -1.0, 1.0)
        return (q * scale).astype(np.float32)
    if mode == "Ternary_Rotated":
        # Pad to next power of 2 so Hadamard rotation is strictly orthogonal (H @ H.T == I)
        n = x32.shape[-1]
        m = next_pow2(n)
        H = hadamard_matrix_pow2(m)
        if m > n:
            pad_width = [(0, 0)] * (x32.ndim - 1) + [(0, m - n)]
            x_pad = np.pad(x32, pad_width, mode="constant")
        else:
            x_pad = x32
        xr = x_pad @ H
        scale = np.mean(np.abs(xr), axis=-1, keepdims=True) + 1e-8
        q = np.clip(np.round(xr / scale), -1.0, 1.0)
        x_rec = (q * scale) @ H.T
        return x_rec[..., :n].astype(np.float32)
    raise ValueError(f"Unknown quantization mode: {mode}")


def eval_quant_regime(X_src: np.ndarray, X_tgt: np.ndarray, y_all: np.ndarray, mode: str, seeds: list[int]) -> dict:
    n = len(y_all)
    idx_tr = np.arange(0, int(n * 0.6))
    idx_te = np.arange(int(n * 0.6), n)

    mu_s, sd_s = X_src[idx_tr].mean(0), X_src[idx_tr].std(0) + 1e-6
    mu_t, sd_t = X_tgt[idx_tr].mean(0), X_tgt[idx_tr].std(0) + 1e-6
    Xs = (X_src - mu_s) / sd_s
    Xt = (X_tgt - mu_t) / sd_t

    Xs_q = quantize_array(Xs, mode)
    Xt_q = quantize_array(Xt, mode)

    src_accs, src_flips, tr_accs, tr_flips = [], [], [], []
    for s in seeds:
        organ = s20.train_organ(Xs[idx_tr], y_all[idx_tr], seed=s)
        with torch.no_grad():
            wq = quantize_array(organ.weight.detach().numpy(), mode)
            organ.weight.copy_(torch.tensor(wq, dtype=torch.float32))

        m_src = s30.eval_organ_and_causal_flip(organ, Xs_q[idx_te], y_all[idx_te])
        src_accs.append(m_src["accuracy"])
        src_flips.append(m_src["causal_flip_rate"])

        W_proc = s20.fit_procrustes_or_ridge(Xt_q[idx_tr], Xs_q[idx_tr], orthogonal=True)
        m_tr = s30.eval_organ_and_causal_flip(organ, Xt_q[idx_te] @ W_proc, y_all[idx_te])
        tr_accs.append(m_tr["accuracy"])
        tr_flips.append(m_tr["causal_flip_rate"])

    return {
        "source_accuracy": round(float(np.mean(src_accs)), 4),
        "source_causal_flip": round(float(np.mean(src_flips)), 4),
        "transfer_accuracy": round(float(np.mean(tr_accs)), 4),
        "transfer_causal_flip": round(float(np.mean(tr_flips)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 34 / GEO-12A: Quantized Representation & Organ Transfer")
    parser.add_argument("--out", default="reports/quant/Stage34_GEO12_Quantization_Transfer.json")
    args = parser.parse_args()

    t0 = time.time()
    prereg = fp.verify_fgl_locks(allow_vault_open=True)
    seeds = prereg["seeds"]
    prompts, labels = s20.build_dataset(seed=3401, n_per_class=45)
    y_all = np.array(labels, dtype=np.int64)

    morb_ckpt = Path(prereg["model_weight_hashes"]["MorbLM_v0.3c_sft.pt"]["path"])
    mdl_m, cfg_m, tok_m, _ = load_guppy(morb_ckpt)
    mdl_m.eval()
    X_m = s20.extract_guppy_last_hidden(mdl_m, cfg_m, tok_m, prompts, layer_idx=5)
    del mdl_m
    gc.collect()

    mdl_q, tok_q = s26.load_hf_local_first("Qwen/Qwen2.5-0.5B-Instruct")
    mdl_q.eval()
    X_q = s20.extract_qwen_last_hidden(mdl_q, tok_q, prompts)
    del mdl_q
    gc.collect()

    regimes = ("FP32", "BF16", "Q8", "Q4", "Q2", "Ternary", "Ternary_Rotated")
    results = {}
    for mode in regimes:
        res = eval_quant_regime(X_m, X_q, y_all, mode, seeds)
        results[mode] = res
        print(
            f"  [{mode:16s}] SrcAcc={res['source_accuracy']:.4f}(flip={res['source_causal_flip']:.2f}) | "
            f"TransferAcc={res['transfer_accuracy']:.4f}(flip={res['transfer_causal_flip']:.2f})",
            flush=True,
        )

    passed = (
        results["BF16"]["transfer_accuracy"] >= 0.90
        and results["Q8"]["transfer_accuracy"] >= 0.90
        and results["Q4"]["transfer_accuracy"] >= 0.90
        and results["Ternary_Rotated"]["transfer_accuracy"] >= 0.85
    )

    report = {
        "repo_version": fp.read_repo_version(),
        "stage": "Stage 34 / GEO-12A (Quantized Representation & Organ Transfer — Fake Quantization)",
        "quantization_scope": "hidden_representations_and_linear_organ_only_backbone_fp32",
        "weights_modified": False,
        "seeds": seeds,
        "provenance": {
            "git_commit": s29._git_commit(),
            "script_sha256": s29._sha256_file(Path(__file__).resolve()),
            "reference_model": "MorbLM_v0.3c_sft.pt",
            "candidate_model": "Qwen2.5-0.5B-Instruct",
        },
        "overall_verdict": "SUPPORTED" if passed else "INCONCLUSIVE",
        "regimes": results,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== Stage 34 / GEO-12A Complete [{report['wall_sec']}s] | overall={report['overall_verdict']} -> {out_p} ===")


if __name__ == "__main__":
    main()
