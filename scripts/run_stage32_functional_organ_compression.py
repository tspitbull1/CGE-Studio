#!/usr/bin/env python3
"""
Stage 32 (P2): Functional Organ Compression (Pack-of-Pups-inspired Pruning).
Compares activation_importance, fisher_importance, and ctrl_random_pruning
across sparsity levels [0.0, 0.25, 0.50, 0.75, 0.90] on frozen MorbLM_v0.3c_sft
and Qwen2.5-0.5B-Instruct (3 locked seeds [42, 137, 2026], full provenance).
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
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from models.guppy.loader import load_guppy
import fgl_protocol as fp
import run_stage20_portable_organ_transfer2 as s20
import run_stage26_asg05_geo11 as s26
import run_stage29_mem_gold_leakage_audit as s29

SPARSITIES = (0.0, 0.25, 0.50, 0.75, 0.90)


def apply_pruning_mask(weight: torch.Tensor, scores: torch.Tensor, sparsity: float) -> torch.Tensor:
    if sparsity <= 0.0:
        return weight.clone()
    flat_scores = scores.reshape(-1)
    n_prune = int(round(flat_scores.numel() * sparsity))
    if n_prune <= 0:
        return weight.clone()
    if n_prune >= flat_scores.numel():
        return torch.zeros_like(weight)
    thresh = torch.kthvalue(flat_scores, n_prune).values
    mask = (scores > thresh).float()
    return weight * mask


def compute_fisher_scores(organ: nn.Linear, X_tr: torch.Tensor, y_tr: torch.Tensor) -> torch.Tensor:
    organ.zero_grad()
    logits = organ(X_tr)
    loss = F.binary_cross_entropy_with_logits(logits, y_tr.unsqueeze(1))
    loss.backward()
    return organ.weight.grad.detach().pow(2)


def eval_compression(X_all: np.ndarray, y_all: np.ndarray, seeds: list[int]) -> dict:
    n = len(y_all)
    idx_tr = np.arange(0, int(n * 0.6))
    idx_te = np.arange(int(n * 0.6), n)
    mu, sd = X_all[idx_tr].mean(0), X_all[idx_tr].std(0) + 1e-6
    Xn = (X_all - mu) / sd
    X_tr_t = torch.tensor(Xn[idx_tr], dtype=torch.float32)
    y_tr_t = torch.tensor(y_all[idx_tr], dtype=torch.float32)
    X_te_t = torch.tensor(Xn[idx_te], dtype=torch.float32)
    y_te = y_all[idx_te]

    methods = ("activation_importance", "fisher_importance", "ctrl_random_pruning")
    out = {m: {} for m in methods}

    for sp in SPARSITIES:
        sp_key = f"{int(sp * 100)}%"
        for m in methods:
            accs = []
            for s in seeds:
                organ = s20.train_organ(Xn[idx_tr], y_all[idx_tr], seed=s)
                w_orig = organ.weight.detach().clone()
                if m == "activation_importance":
                    scores = w_orig.abs() * X_tr_t.abs().mean(dim=0, keepdim=True)
                elif m == "fisher_importance":
                    scores = compute_fisher_scores(organ, X_tr_t, y_tr_t)
                else:
                    gen = torch.Generator().manual_seed(s * 3209 + int(sp * 100))
                    scores = torch.rand(w_orig.shape, generator=gen)

                w_pruned = apply_pruning_mask(w_orig, scores, sp)
                with torch.no_grad():
                    organ.weight.copy_(w_pruned)
                    preds = (torch.sigmoid(organ(X_te_t)).squeeze(1) >= 0.5).long().numpy()
                    accs.append(float((preds == y_te).mean()))
            out[m][sp_key] = round(float(np.mean(accs)), 4)

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 32 (P2): Functional Organ Compression")
    parser.add_argument("--out", default="reports/compression/Stage32_Functional_Organ_Compression.json")
    args = parser.parse_args()

    t0 = time.time()
    prereg = fp.verify_fgl_locks(allow_vault_open=True)
    seeds = prereg["seeds"]
    prompts, labels = s20.build_dataset(seed=2026, n_per_class=45)
    y_all = np.array(labels, dtype=np.int64)

    models_out = {}
    morb_ckpt = Path(prereg["model_weight_hashes"]["MorbLM_v0.3c_sft.pt"]["path"])
    mdl_m, cfg_m, tok_m, _ = load_guppy(morb_ckpt)
    mdl_m.eval()
    X_m = s20.extract_guppy_last_hidden(mdl_m, cfg_m, tok_m, prompts, layer_idx=5)
    del mdl_m
    gc.collect()
    models_out["MorbLM_v0.3c_sft"] = eval_compression(X_m, y_all, seeds)

    mdl_q, tok_q = s26.load_hf_local_first("Qwen/Qwen2.5-0.5B-Instruct")
    mdl_q.eval()
    X_q = s20.extract_qwen_last_hidden(mdl_q, tok_q, prompts)
    del mdl_q
    gc.collect()
    models_out["Qwen2.5-0.5B-Instruct"] = eval_compression(X_q, y_all, seeds)

    all_pass = True
    for mname, res in models_out.items():
        a75 = res["activation_importance"]["75%"]
        f75 = res["fisher_importance"]["75%"]
        r75 = res["ctrl_random_pruning"]["75%"]
        a90 = res["activation_importance"]["90%"]
        r90 = res["ctrl_random_pruning"]["90%"]
        if max(a75, f75) < 0.90 or max(a90, res["fisher_importance"]["90%"]) <= r90 + 0.05:
            all_pass = False
        print(
            f"  [{mname:22s}] 75%: Act={a75:.2f} Fish={f75:.2f} Rand={r75:.2f} | "
            f"90%: Act={a90:.2f} Fish={res['fisher_importance']['90%']:.2f} Rand={r90:.2f}",
            flush=True,
        )

    report = {
        "repo_version": fp.read_repo_version(),
        "stage": "Stage 32 (Functional Organ Compression — Pack-of-Pups Pruning)",
        "weights_modified": False,
        "seeds": seeds,
        "provenance": {
            "git_commit": s29._git_commit(),
            "script_sha256": s29._sha256_file(Path(__file__).resolve()),
            "reference_model": "MorbLM_v0.3c_sft.pt",
            "candidate_model": "Qwen2.5-0.5B-Instruct",
        },
        "overall_verdict": "SUPPORTED" if all_pass else "INCONCLUSIVE",
        "models": models_out,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== Stage 32 Complete [{report['wall_sec']}s] | overall={report['overall_verdict']} -> {out_p} ===")


if __name__ == "__main__":
    main()
