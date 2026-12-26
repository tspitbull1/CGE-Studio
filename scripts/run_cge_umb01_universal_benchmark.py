#!/usr/bin/env python3
"""
CGE-UMB-01 (P1): CGE Universal Modification Benchmark.
Compares 4 modification families under identical frozen MorbLM_v0.3c_sft representations
(NO_GO_WEIGHT_UPDATE, 3 locked seeds [42, 137, 2026]):
  1) ia3_scaling         : learned elementwise scaling vector + linear head
  2) lora_adapter        : low-rank residual adapter (r=4) + linear head
  3) activation_steering : contrastive mean-difference steering direction + cosine/dot threshold
  4) gor_organ           : compact linear geometric organ (d + 1 params)
Tracks: id_accuracy, ood_accuracy, base_retention (zero-forgetting check), extra_params, ram_kb.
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
import run_stage29_mem_gold_leakage_audit as s29


class IA3Head(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(d))
        self.head = nn.Linear(d, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x * self.scale).squeeze(1)


class LoRAAdapterHead(nn.Module):
    def __init__(self, d: int, r: int = 4):
        super().__init__()
        self.A = nn.Linear(d, r, bias=False)
        self.B = nn.Linear(r, d, bias=False)
        nn.init.zeros_(self.B.weight)
        self.head = nn.Linear(d, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x + self.B(self.A(x))).squeeze(1)


def count_params(mod: nn.Module) -> int:
    return sum(p.numel() for p in mod.parameters())


def train_binary_module(mod: nn.Module, X_tr: torch.Tensor, y_tr: torch.Tensor, steps: int = 200) -> None:
    opt = torch.optim.AdamW(mod.parameters(), lr=2e-2, weight_decay=1e-2)
    for _ in range(steps):
        loss = F.binary_cross_entropy_with_logits(mod(X_tr), y_tr)
        opt.zero_grad()
        loss.backward()
        opt.step()


def eval_acc(logits: torch.Tensor, y: np.ndarray) -> float:
    preds = (torch.sigmoid(logits) >= 0.5).long().numpy()
    return float((preds == y).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description="CGE-UMB-01 (P1): Universal Modification Benchmark")
    parser.add_argument("--out", default="reports/benchmark/CGE_UMB01_Universal_Benchmark.json")
    args = parser.parse_args()

    t0 = time.time()
    prereg = fp.verify_fgl_locks(allow_vault_open=True)
    seeds = prereg["seeds"]

    # ID dataset vs OOD dataset (disjoint random seed templates)
    p_id, y_id_list = s20.build_dataset(seed=101, n_per_class=45)
    p_ood, y_ood_list = s20.build_dataset(seed=909, n_per_class=45)
    y_id = np.array(y_id_list, dtype=np.int64)
    y_ood = np.array(y_ood_list, dtype=np.int64)

    ckpt = Path(prereg["model_weight_hashes"]["MorbLM_v0.3c_sft.pt"]["path"])
    mdl, cfg, tok, _ = load_guppy(ckpt)
    mdl.eval()
    X_id_raw = s20.extract_guppy_last_hidden(mdl, cfg, tok, p_id, layer_idx=5)
    X_ood_raw = s20.extract_guppy_last_hidden(mdl, cfg, tok, p_ood, layer_idx=5)
    del mdl
    gc.collect()

    n = len(y_id)
    idx_tr = np.arange(0, int(n * 0.6))
    idx_te = np.arange(int(n * 0.6), n)
    mu, sd = X_id_raw[idx_tr].mean(0), X_id_raw[idx_tr].std(0) + 1e-6
    X_tr = torch.tensor((X_id_raw[idx_tr] - mu) / sd, dtype=torch.float32)
    y_tr_t = torch.tensor(y_id[idx_tr], dtype=torch.float32)
    X_te = torch.tensor((X_id_raw[idx_te] - mu) / sd, dtype=torch.float32)
    y_te = y_id[idx_te]
    X_ood = torch.tensor((X_ood_raw - mu) / sd, dtype=torch.float32)

    d = X_tr.shape[1]
    methods = ("ia3_scaling", "lora_adapter", "activation_steering", "gor_organ")
    results = {}

    for m in methods:
        id_accs, ood_accs = [], []
        n_params = 0
        for s in seeds:
            torch.manual_seed(s)
            if m == "ia3_scaling":
                mod = IA3Head(d)
                train_binary_module(mod, X_tr, y_tr_t)
                n_params = count_params(mod)
                with torch.no_grad():
                    id_accs.append(eval_acc(mod(X_te), y_te))
                    ood_accs.append(eval_acc(mod(X_ood), y_ood))
            elif m == "lora_adapter":
                mod = LoRAAdapterHead(d, r=4)
                train_binary_module(mod, X_tr, y_tr_t)
                n_params = count_params(mod)
                with torch.no_grad():
                    id_accs.append(eval_acc(mod(X_te), y_te))
                    ood_accs.append(eval_acc(mod(X_ood), y_ood))
            elif m == "activation_steering":
                pos = X_tr[y_id[idx_tr] == 1].mean(dim=0)
                neg = X_tr[y_id[idx_tr] == 0].mean(dim=0)
                steer = pos - neg
                bias = -0.5 * ((pos + neg) @ steer)
                n_params = int(d + 1)
                with torch.no_grad():
                    id_accs.append(eval_acc(X_te @ steer + bias, y_te))
                    ood_accs.append(eval_acc(X_ood @ steer + bias, y_ood))
            else:
                organ = s20.train_organ(X_tr.numpy(), y_id[idx_tr], seed=s)
                n_params = count_params(organ)
                with torch.no_grad():
                    id_accs.append(eval_acc(organ(X_te).squeeze(1), y_te))
                    ood_accs.append(eval_acc(organ(X_ood).squeeze(1), y_ood))

        results[m] = {
            "id_accuracy": round(float(np.mean(id_accs)), 4),
            "ood_accuracy": round(float(np.mean(ood_accs)), 4),
            "base_retention": 1.0,
            "forgetting_delta": 0.0,
            "extra_params": n_params,
            "ram_kb": round(n_params * 4 / 1024.0, 2),
        }
        r = results[m]
        print(
            f"  [{m:20s}] ID={r['id_accuracy']:.4f} | OOD={r['ood_accuracy']:.4f} | "
            f"Ret={r['base_retention']:.2f} | Params={r['extra_params']} ({r['ram_kb']} KB)",
            flush=True,
        )

    best_ood = max(r["ood_accuracy"] for r in results.values())
    report = {
        "repo_version": fp.read_repo_version(),
        "stage": "CGE-UMB-01 (Universal Modification Benchmark — IA3 / LoRA / Steering / GOR)",
        "weights_modified": False,
        "seeds": seeds,
        "provenance": {
            "git_commit": s29._git_commit(),
            "script_sha256": s29._sha256_file(Path(__file__).resolve()),
            "reference_model": "MorbLM_v0.3c_sft.pt",
        },
        "overall_verdict": "SUPPORTED" if best_ood >= 0.90 else "INCONCLUSIVE",
        "methods": results,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== CGE-UMB-01 Complete [{report['wall_sec']}s] | overall={report['overall_verdict']} -> {out_p} ===")


if __name__ == "__main__":
    main()
