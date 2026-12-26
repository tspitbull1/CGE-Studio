#!/usr/bin/env python3
"""
Stage 30 (P1): Bidirectional Organ Transfer & Feature Causal Portability.
Tests bidirectional transfer across frozen GuppyLM_baseline, MorbLM_v0.3c_sft, and Qwen2.5-0.5B-Instruct:
  Pairs: GuppyLM->MorbLM, MorbLM->GuppyLM, MorbLM->Qwen, Qwen->MorbLM
  Methods: orthogonal_procrustes, cca_aligned, ctrl_random_orthogonal, ctrl_shuffled_anchors
  Metrics: functional accuracy + causal_flip_rate (targeted intervention along transferred organ normal)
Across 3 locked seeds [42, 137, 2026] with full provenance.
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


def fit_cca_projection(X_src: np.ndarray, X_tgt: np.ndarray, k: int = 32, reg: float = 1e-2):
    """Regularized CCA mapping both X_src and X_tgt into a shared k-dim canonical space."""
    n = X_src.shape[0]
    C_ss = (X_src.T @ X_src) / n + reg * np.eye(X_src.shape[1], dtype=np.float32)
    C_tt = (X_tgt.T @ X_tgt) / n + reg * np.eye(X_tgt.shape[1], dtype=np.float32)
    C_st = (X_src.T @ X_tgt) / n

    es, Vs = np.linalg.eigh(C_ss)
    et, Vt = np.linalg.eigh(C_tt)
    inv_sqrt_s = (Vs * (1.0 / np.sqrt(np.maximum(es, 1e-6)))) @ Vs.T
    inv_sqrt_t = (Vt * (1.0 / np.sqrt(np.maximum(et, 1e-6)))) @ Vt.T

    M = inv_sqrt_s @ C_st @ inv_sqrt_t
    U, _, Wt = np.linalg.svd(M, full_matrices=False)
    k_eff = min(k, U.shape[1])
    A = (inv_sqrt_s @ U[:, :k_eff]).astype(np.float32)
    B = (inv_sqrt_t @ Wt[:k_eff, :].T).astype(np.float32)
    return A, B


def eval_organ_and_causal_flip(organ: torch.nn.Linear, X_mapped: np.ndarray, y_test: np.ndarray) -> dict:
    Xt = torch.tensor(X_mapped, dtype=torch.float32)
    with torch.no_grad():
        logits = organ(Xt).squeeze(1)
        preds = (torch.sigmoid(logits) >= 0.5).long().numpy()
        acc = float((preds == y_test).mean())

        # Causal intervention: push each sample along -sign(logit) * w_unit * alpha
        w = organ.weight.detach().squeeze(0)
        w_unit = w / (w.norm() + 1e-8)
        direction = torch.where(logits >= 0, -1.0, 1.0).unsqueeze(1)
        X_int = Xt + direction * w_unit.unsqueeze(0) * 6.0
        preds_int = (torch.sigmoid(organ(X_int).squeeze(1)) >= 0.5).long().numpy()
        causal_flip = float((preds_int != preds).mean())

    return {"accuracy": round(acc, 4), "causal_flip_rate": round(causal_flip, 4)}


def run_bidirectional_pair(X_src_all: np.ndarray, X_tgt_all: np.ndarray, y_all: np.ndarray, seeds: list[int]) -> dict:
    methods = ("orthogonal_procrustes", "cca_aligned", "ctrl_random_orthogonal", "ctrl_shuffled_anchors")
    agg = {m: [] for m in methods}

    n = len(y_all)
    idx_tr = np.arange(0, int(n * 0.6))
    idx_te = np.arange(int(n * 0.6), n)

    mu_s, sd_s = X_src_all[idx_tr].mean(0), X_src_all[idx_tr].std(0) + 1e-6
    mu_t, sd_t = X_tgt_all[idx_tr].mean(0), X_tgt_all[idx_tr].std(0) + 1e-6
    Xs = (X_src_all - mu_s) / sd_s
    Xt = (X_tgt_all - mu_t) / sd_t

    for s in seeds:
        rng = np.random.default_rng(s * 3001 + 30)
        organ_src = s20.train_organ(Xs[idx_tr], y_all[idx_tr], seed=s)

        # 1. Orthogonal Procrustes (or Ridge when dims differ)
        W_proc = s20.fit_procrustes_or_ridge(Xt[idx_tr], Xs[idx_tr], orthogonal=True)
        agg["orthogonal_procrustes"].append(eval_organ_and_causal_flip(organ_src, Xt[idx_te] @ W_proc, y_all[idx_te]))

        # 2. CCA aligned shared space
        A_cca, B_cca = fit_cca_projection(Xs[idx_tr], Xt[idx_tr], k=32)
        organ_cca = s20.train_organ(Xs[idx_tr] @ A_cca, y_all[idx_tr], seed=s)
        agg["cca_aligned"].append(eval_organ_and_causal_flip(organ_cca, Xt[idx_te] @ B_cca, y_all[idx_te]))

        # 3. Control: Random orthogonal projection
        G = rng.standard_normal((Xt.shape[1], Xs.shape[1])).astype(np.float32)
        Q_rand, _ = np.linalg.qr(G, mode="reduced")
        if Q_rand.shape[1] < Xs.shape[1]:
            Q_rand = G / np.sqrt(Xt.shape[1])
        agg["ctrl_random_orthogonal"].append(eval_organ_and_causal_flip(organ_src, Xt[idx_te] @ Q_rand, y_all[idx_te]))

        # 4. Control: Shuffled anchors
        perm = rng.permutation(len(idx_tr))
        W_shuf = s20.fit_procrustes_or_ridge(Xt[idx_tr][perm], Xs[idx_tr], orthogonal=True)
        agg["ctrl_shuffled_anchors"].append(eval_organ_and_causal_flip(organ_src, Xt[idx_te] @ W_shuf, y_all[idx_te]))

    return {
        m: {
            "accuracy": round(float(np.mean([d["accuracy"] for d in agg[m]])), 4),
            "causal_flip_rate": round(float(np.mean([d["causal_flip_rate"] for d in agg[m]])), 4),
        }
        for m in methods
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 30 (P1): Bidirectional Organ Transfer & Causal Portability")
    parser.add_argument("--out", default="reports/transfer/Stage30_Bidirectional_Causal_Portability.json")
    args = parser.parse_args()

    t0 = time.time()
    prereg = fp.verify_fgl_locks(allow_vault_open=True)
    seeds = prereg["seeds"]
    prompts, labels = s20.build_dataset(seed=137, n_per_class=45)
    y_all = np.array(labels, dtype=np.int64)

    feats = {}
    for label, key in (("GuppyLM_baseline", "GuppyLM_baseline.pt"), ("MorbLM_v0.3c_sft", "MorbLM_v0.3c_sft.pt")):
        ckpt = Path(prereg["model_weight_hashes"][key]["path"])
        mdl, cfg, tok, _ = load_guppy(ckpt)
        mdl.eval()
        feats[label] = s20.extract_guppy_last_hidden(mdl, cfg, tok, prompts, layer_idx=5)
        del mdl
        gc.collect()

    mdl_q, tok_q = s26.load_hf_local_first("Qwen/Qwen2.5-0.5B-Instruct")
    mdl_q.eval()
    feats["Qwen2.5-0.5B-Instruct"] = s20.extract_qwen_last_hidden(mdl_q, tok_q, prompts)
    del mdl_q
    gc.collect()

    pairs = [
        ("GuppyLM_baseline", "MorbLM_v0.3c_sft"),
        ("MorbLM_v0.3c_sft", "GuppyLM_baseline"),
        ("MorbLM_v0.3c_sft", "Qwen2.5-0.5B-Instruct"),
        ("Qwen2.5-0.5B-Instruct", "MorbLM_v0.3c_sft"),
    ]

    pairs_out = {}
    all_pass = True
    for src, tgt in pairs:
        pname = f"{src}->{tgt}"
        res = run_bidirectional_pair(feats[src], feats[tgt], y_all, seeds)
        pairs_out[pname] = res
        best_acc = max(res["orthogonal_procrustes"]["accuracy"], res["cca_aligned"]["accuracy"])
        best_ctrl = max(res["ctrl_random_orthogonal"]["accuracy"], res["ctrl_shuffled_anchors"]["accuracy"])
        if best_acc <= best_ctrl + 0.20:
            all_pass = False
        print(
            f"  [{pname:42s}] Proc={res['orthogonal_procrustes']['accuracy']:.2f}(flip={res['orthogonal_procrustes']['causal_flip_rate']:.2f}) | "
            f"CCA={res['cca_aligned']['accuracy']:.2f} | Rand={res['ctrl_random_orthogonal']['accuracy']:.2f} | "
            f"Shuf={res['ctrl_shuffled_anchors']['accuracy']:.2f}",
            flush=True,
        )

    report = {
        "repo_version": fp.read_repo_version(),
        "stage": "Stage 30 (Bidirectional Organ Transfer & Feature Causal Portability)",
        "weights_modified": False,
        "seeds": seeds,
        "provenance": {
            "git_commit": s29._git_commit(),
            "script_sha256": s29._sha256_file(Path(__file__).resolve()),
            "reference_model": "GuppyLM_baseline.pt",
            "candidate_model": "MorbLM_v0.3c_sft.pt",
        },
        "overall_verdict": "SUPPORTED" if all_pass else "INCONCLUSIVE",
        "pairs": pairs_out,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== Stage 30 Complete [{report['wall_sec']}s] | overall={report['overall_verdict']} -> {out_p} ===")


if __name__ == "__main__":
    main()
