#!/usr/bin/env python3
"""
Stage 20: Portable Organ Transfer 2.0 (Unified Cross-Model Protocol).
Tests transfer of a single functional organ (fact vs conflict/negation detector) across frozen
GuppyLM_baseline, MorbLM_v0.3c_sft, and Qwen2.5-0.5B-Instruct (3 seeds [42, 137, 2026]).
Modes: A_direct, B_procrustes, C_shared_latent, D_socket + ctrl_random_proj & ctrl_shuffled_anchors.
Metrics: accuracy, tpr, fpr, ece (calibration).
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy
import fgl_protocol as fp
import run_stage26_asg05_geo11 as s26

ENTITIES = ["Оріон", "Вега", "Сіріус", "Альтаїр", "Ліра", "Кастор", "Денеб", "Рігель", "Антарес", "Спіка"]
ATTRS = ["порт", "статус", "код", "режим", "вузол"]
VALUES = ["404", "8080", "ALPHA", "BETA", "GAMMA", "DELTA", "9119", "OMEGA", "200", "503"]


def build_dataset(seed: int, n_per_class: int = 40) -> tuple[list[str], list[int]]:
    rng = random.Random(seed * 2027 + 20)
    prompts, labels = [], []
    for _ in range(n_per_class):
        e, a = rng.choice(ENTITIES), rng.choice(ATTRS)
        v1, v2 = rng.sample(VALUES, 2)
        # Class 1: Consistent verified fact
        prompts.append(f"Факт: {e}.{a} = {v1} (SRC-A). Підтвердження: {e}.{a} = {v1} (SRC-B). Статус перевірки?")
        labels.append(1)
        # Class 0: Conflict / Negation
        prompts.append(f"Факт: {e}.{a} = {v1} (SRC-A). Суперечність: {e}.{a} не дорівнює {v1}, значення {v2} (SRC-B). Статус перевірки?")
        labels.append(0)
    return prompts, labels


def extract_guppy_last_hidden(mdl, cfg, tok, prompts: list[str], layer_idx: int = 5) -> np.ndarray:
    vecs = []
    buf = []

    def _hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        buf.append(h[:, -1, :].detach().float().cpu())

    handle = mdl.blocks[layer_idx].register_forward_hook(_hook)
    try:
        with torch.no_grad():
            for p in prompts:
                ids = tok.encode(format_chatml(p)).ids[: min(96, cfg.max_seq_len)]
                x = torch.tensor([ids], dtype=torch.long)
                buf.clear()
                mdl(x)
                vecs.append(buf[0].squeeze(0).numpy())
    finally:
        handle.remove()
    return np.stack(vecs, axis=0).astype(np.float32)


def extract_qwen_last_hidden(mdl, tok, prompts: list[str]) -> np.ndarray:
    vecs = []
    with torch.no_grad():
        for p in prompts:
            enc = tok(p, return_tensors="pt", truncation=True, max_length=96)
            out = mdl(**enc, output_hidden_states=True)
            h = out.hidden_states[-2][:, -1, :].detach().float().cpu().squeeze(0).numpy()
            vecs.append(h)
    return np.stack(vecs, axis=0).astype(np.float32)


def train_organ(X: np.ndarray, y: np.ndarray, seed: int) -> nn.Linear:
    torch.manual_seed(seed)
    organ = nn.Linear(X.shape[1], 1)
    opt = torch.optim.AdamW(organ.parameters(), lr=2e-2, weight_decay=1e-2)
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
    for _ in range(180):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(organ(Xt), yt)
        loss.backward()
        opt.step()
    return organ


def eval_probs(probs: np.ndarray, y: np.ndarray) -> dict:
    preds = (probs >= 0.5).astype(int)
    acc = float((preds == y).mean())
    pos = y == 1
    neg = y == 0
    tpr = float((preds[pos] == 1).mean()) if pos.any() else 0.0
    fpr = float((preds[neg] == 1).mean()) if neg.any() else 0.0
    # 5-bin ECE
    ece = 0.0
    for b in range(5):
        lo, hi = b * 0.2, (b + 1) * 0.2
        mask = (probs >= lo) & (probs <= hi if b == 4 else probs < hi)
        if mask.any():
            ece += (mask.mean()) * abs(float((preds[mask] == y[mask]).mean()) - float(probs[mask].mean()))
    return {"accuracy": round(acc, 4), "tpr": round(tpr, 4), "fpr": round(fpr, 4), "ece": round(float(ece), 4)}


def fit_procrustes_or_ridge(X_tgt: np.ndarray, X_src: np.ndarray, orthogonal: bool = True) -> np.ndarray:
    # Maps X_tgt (N, d_t) -> X_src (N, d_s)
    if orthogonal and X_tgt.shape[1] == X_src.shape[1]:
        U, _, Vt = np.linalg.svd(X_tgt.T @ X_src, full_matrices=False)
        return (U @ Vt).astype(np.float32)
    reg = 1e-2 * np.eye(X_tgt.shape[1], dtype=np.float32)
    return np.linalg.solve(X_tgt.T @ X_tgt + reg, X_tgt.T @ X_src).astype(np.float32)


def run_pair(
    X_src_all: np.ndarray,
    X_tgt_all: np.ndarray,
    y_all: np.ndarray,
    seeds: list[int],
) -> dict:
    modes = ("A_direct", "B_procrustes", "C_shared_latent", "D_socket", "ctrl_random_proj", "ctrl_shuffled_anchors")
    agg = {m: [] for m in modes}

    n = len(y_all)
    idx_train = np.arange(0, int(n * 0.5))
    idx_cal = np.arange(int(n * 0.5), int(n * 0.7))
    idx_test = np.arange(int(n * 0.7), n)

    # Standardize per model using train split only (no leakage)
    mu_s, sd_s = X_src_all[idx_train].mean(0), X_src_all[idx_train].std(0) + 1e-6
    mu_t, sd_t = X_tgt_all[idx_train].mean(0), X_tgt_all[idx_train].std(0) + 1e-6
    Xs = (X_src_all - mu_s) / sd_s
    Xt = (X_tgt_all - mu_t) / sd_t

    for s in seeds:
        rng = np.random.default_rng(s)
        organ = train_organ(Xs[idx_train], y_all[idx_train], seed=s)

        def _score(X_mapped: np.ndarray) -> dict:
            with torch.no_grad():
                p = torch.sigmoid(organ(torch.tensor(X_mapped, dtype=torch.float32))).squeeze(1).numpy()
            return eval_probs(p, y_all[idx_test])

        # A: Direct
        if Xs.shape[1] == Xt.shape[1]:
            agg["A_direct"].append(_score(Xt[idx_test]))
        else:
            agg["A_direct"].append({"accuracy": 0.0, "tpr": 0.0, "fpr": 0.0, "ece": 0.5})

        # B: Procrustes (unlabeled parallel anchors from train split)
        W_proc = fit_procrustes_or_ridge(Xt[idx_train], Xs[idx_train], orthogonal=True)
        agg["B_procrustes"].append(_score(Xt[idx_test] @ W_proc))

        # C: Shared Latent Space (SVD basis dim=64 on source, ridge from target)
        U_s, S_s, Vt_s = np.linalg.svd(Xs[idx_train], full_matrices=False)
        k_lat = min(64, Vt_s.shape[0])
        P_s = Vt_s[:k_lat].T  # (d_s, k_lat)
        Z_src_tr = Xs[idx_train] @ P_s
        W_t2z = fit_procrustes_or_ridge(Xt[idx_train], Z_src_tr, orthogonal=False)
        Z_tgt_te = Xt[idx_test] @ W_t2z
        organ_lat = train_organ(Z_src_tr, y_all[idx_train], seed=s)
        with torch.no_grad():
            p_lat = torch.sigmoid(organ_lat(torch.tensor(Z_tgt_te, dtype=torch.float32))).squeeze(1).numpy()
        agg["C_shared_latent"].append(eval_probs(p_lat, y_all[idx_test]))

        # D: Shared Latent + lightweight target Socket (calibrated on idx_cal)
        Z_tgt_cal = Xt[idx_cal] @ W_t2z
        socket = nn.Linear(k_lat, k_lat)
        with torch.no_grad():
            socket.weight.copy_(torch.eye(k_lat))
            socket.bias.zero_()
        opt_s = torch.optim.AdamW(socket.parameters(), lr=1e-2, weight_decay=1e-2)
        for p_o in organ_lat.parameters():
            p_o.requires_grad_(False)
        Z_cal_t = torch.tensor(Z_tgt_cal, dtype=torch.float32)
        y_cal_t = torch.tensor(y_all[idx_cal], dtype=torch.float32).unsqueeze(1)
        for _ in range(120):
            opt_s.zero_grad()
            loss = F.binary_cross_entropy_with_logits(organ_lat(socket(Z_cal_t)), y_cal_t)
            loss.backward()
            opt_s.step()
        with torch.no_grad():
            p_sock = torch.sigmoid(organ_lat(socket(torch.tensor(Z_tgt_te, dtype=torch.float32)))).squeeze(1).numpy()
        agg["D_socket"].append(eval_probs(p_sock, y_all[idx_test]))

        # Control 1: Random projection
        R = rng.standard_normal((Xt.shape[1], Xs.shape[1])).astype(np.float32) / np.sqrt(Xt.shape[1])
        agg["ctrl_random_proj"].append(_score(Xt[idx_test] @ R))

        # Control 2: Shuffled anchor correspondence
        perm = rng.permutation(len(idx_train))
        W_shuf = fit_procrustes_or_ridge(Xt[idx_train][perm], Xs[idx_train], orthogonal=True)
        agg["ctrl_shuffled_anchors"].append(_score(Xt[idx_test] @ W_shuf))

    summary = {}
    for m in modes:
        summary[m] = {
            k: round(float(np.mean([d[k] for d in agg[m]])), 4)
            for k in ("accuracy", "tpr", "fpr", "ece")
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 20: Portable Organ Transfer 2.0")
    parser.add_argument("--out", default="reports/transfer/Stage20_Portable_Organ_Transfer2.json")
    args = parser.parse_args()

    t0 = time.time()
    prereg = fp.verify_fgl_locks(allow_vault_open=True)
    seeds = prereg["seeds"]
    prompts, labels = build_dataset(seed=42, n_per_class=40)
    y_all = np.array(labels, dtype=np.int64)

    feats = {}
    for label, key in (("GuppyLM_baseline", "GuppyLM_baseline.pt"), ("MorbLM_v0.3c_sft", "MorbLM_v0.3c_sft.pt")):
        ckpt = Path(prereg["model_weight_hashes"][key]["path"])
        mdl, cfg, tok, _ = load_guppy(ckpt)
        mdl.eval()
        feats[label] = extract_guppy_last_hidden(mdl, cfg, tok, prompts, layer_idx=5)
        del mdl
        gc.collect()

    mdl_q, tok_q = s26.load_hf_local_first("Qwen/Qwen2.5-0.5B-Instruct")
    mdl_q.eval()
    feats["Qwen2.5-0.5B-Instruct"] = extract_qwen_last_hidden(mdl_q, tok_q, prompts)
    del mdl_q
    gc.collect()

    pairs = [
        ("GuppyLM_baseline", "MorbLM_v0.3c_sft"),
        ("GuppyLM_baseline", "Qwen2.5-0.5B-Instruct"),
        ("MorbLM_v0.3c_sft", "Qwen2.5-0.5B-Instruct"),
        ("Qwen2.5-0.5B-Instruct", "MorbLM_v0.3c_sft"),
    ]

    pairs_out = {}
    all_beat_controls = True
    for src, tgt in pairs:
        pname = f"{src}->{tgt}"
        res = run_pair(feats[src], feats[tgt], y_all, seeds)
        pairs_out[pname] = res
        best_transfer = max(res["B_procrustes"]["accuracy"], res["C_shared_latent"]["accuracy"], res["D_socket"]["accuracy"])
        best_ctrl = max(res["ctrl_random_proj"]["accuracy"], res["ctrl_shuffled_anchors"]["accuracy"])
        if best_transfer <= best_ctrl + 0.15:
            all_beat_controls = False
        print(
            f"  [{pname:42s}] Direct={res['A_direct']['accuracy']:.2f} | "
            f"Proc={res['B_procrustes']['accuracy']:.2f} | Lat={res['C_shared_latent']['accuracy']:.2f} | "
            f"Sock={res['D_socket']['accuracy']:.2f} | Rand={res['ctrl_random_proj']['accuracy']:.2f} | "
            f"Shuf={res['ctrl_shuffled_anchors']['accuracy']:.2f}",
            flush=True,
        )

    overall = "SUPPORTED" if all_beat_controls else "INCONCLUSIVE"
    report = {
        "repo_version": fp.read_repo_version(),
        "stage": "Stage 20 (Portable Organ Transfer 2.0)",
        "weights_modified": False,
        "seeds": seeds,
        "n_samples": len(y_all),
        "overall_verdict": overall,
        "pairs": pairs_out,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== Stage 20 Complete [{report['wall_sec']}s] | overall={overall} -> {out_p} ===")


if __name__ == "__main__":
    main()
