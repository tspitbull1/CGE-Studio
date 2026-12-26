#!/usr/bin/env python3
"""
CGE-UMB-02 (P1): Hard OOD Negation Benchmark (Stage 21) + ROME Rank-1 & TTT.
Evaluates 6 modification families on frozen MorbLM_v0.3c_sft (NO_GO_WEIGHT_UPDATE):
  1) ia3_scaling         : elementwise activation scaling + linear head
  2) lora_adapter        : low-rank residual adapter (r=4) + linear head
  3) activation_steering : contrastive mean-difference vector (CAA)
  4) gor_organ           : compact linear geometric organ
  5) rome_rank1_edit     : rank-1 associative key-value edit on readout weights
  6) ttt_test_time_adapt : Test-Time Training (unsupervised entropy minimization on OOD batch)
Trained on ID dataset, evaluated on 6 unseen Stage 21 OOD categories across 3 locked seeds [42, 137, 2026].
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
import run_cge_umb01_universal_benchmark as umb01
import run_stage20_portable_organ_transfer2 as s20
import run_stage21_semantic_generalization as s21
import run_stage29_mem_gold_leakage_audit as s29


def apply_rome_rank1_edit(weight: torch.Tensor, key: torch.Tensor, target_val: torch.Tensor) -> torch.Tensor:
    """
    Closed-form ROME rank-1 update: W' = W + ((v* - W k) @ k^T) / (k^T k + eps).
    weight: (d_out, d_in), key: (d_in,), target_val: (d_out,)
    """
    k = key.reshape(-1)
    v_cur = weight @ k
    delta = (target_val.reshape(-1) - v_cur).unsqueeze(1)
    denom = torch.dot(k, k) + 1e-6
    return weight + (delta * k.unsqueeze(0)) / denom


def run_ttt_entropy_adapt(organ: nn.Linear, X_ood: torch.Tensor, steps: int = 15, lr: float = 5e-3) -> torch.Tensor:
    """
    Test-Time Training (TENT-style): minimizes predictive binary entropy on unlabeled OOD batch
    using a cloned head so the base organ remains untouched.
    """
    adapted = nn.Linear(organ.in_features, organ.out_features)
    with torch.no_grad():
        adapted.weight.copy_(organ.weight)
        adapted.bias.copy_(organ.bias)
    opt = torch.optim.Adam(adapted.parameters(), lr=lr)
    for _ in range(steps):
        p = torch.sigmoid(adapted(X_ood).squeeze(1)).clamp(1e-5, 1.0 - 1e-5)
        ent = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p)).mean()
        opt.zero_grad()
        ent.backward()
        opt.step()
    with torch.no_grad():
        return adapted(X_ood).squeeze(1)


def score_predictions(logits: torch.Tensor, y_true: np.ndarray, cats: list[str] | None = None) -> dict:
    preds = (torch.sigmoid(logits) >= 0.5).long().numpy()
    acc = float((preds == y_true).mean())
    tpr = float((preds[y_true == 1] == 1).mean()) if (y_true == 1).any() else 0.0
    tnr = float((preds[y_true == 0] == 0).mean()) if (y_true == 0).any() else 0.0
    out = {"acc": acc, "tpr": tpr, "tnr": tnr}
    if cats is not None:
        per_cat = {}
        for c in sorted(set(cats)):
            idx = [i for i, cc in enumerate(cats) if cc == c]
            per_cat[c] = float((preds[idx] == y_true[idx]).mean())
        out["per_cat"] = per_cat
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="CGE-UMB-02 (P1): Hard OOD Negation + ROME/TTT")
    parser.add_argument("--out", default="reports/benchmark/CGE_UMB02_Hard_OOD_ROME_TTT.json")
    args = parser.parse_args()

    t0 = time.time()
    prereg = fp.verify_fgl_locks(allow_vault_open=True)
    seeds = prereg["seeds"]

    ckpt = Path(prereg["model_weight_hashes"]["MorbLM_v0.3c_sft.pt"]["path"])
    mdl, cfg, tok, _ = load_guppy(ckpt)
    mdl.eval()

    # ID dataset (fixed split)
    p_id, y_id_list = s20.build_dataset(seed=2026, n_per_class=45)
    y_id = np.array(y_id_list, dtype=np.int64)
    X_id_raw = s20.extract_guppy_last_hidden(mdl, cfg, tok, p_id, layer_idx=5)

    # Hard Stage 21 OOD datasets per seed (25/cat * 6 cats = 150 OOD examples/seed = 450 total)
    ood_cache = {}
    for s in seeds:
        p_ood, y_ood_list, cats = s21.build_ood_templates(seed=s, n_per_cat=25)
        X_ood_raw = s20.extract_guppy_last_hidden(mdl, cfg, tok, p_ood, layer_idx=5)
        ood_cache[s] = (X_ood_raw, np.array(y_ood_list, dtype=np.int64), cats)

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
    d = X_tr.shape[1]

    methods = (
        "ia3_scaling",
        "lora_adapter",
        "activation_steering",
        "gor_organ",
        "rome_rank1_edit",
        "ttt_test_time_adapt",
    )
    results = {}

    for m in methods:
        id_accs, ood_accs, tprs, tnrs = [], [], [], []
        cat_agg: dict[str, list[float]] = {}
        n_params = 0

        for s in seeds:
            torch.manual_seed(s)
            X_ood_raw, y_ood, cats = ood_cache[s]
            X_ood = torch.tensor((X_ood_raw - mu) / sd, dtype=torch.float32)

            if m == "ia3_scaling":
                mod = umb01.IA3Head(d)
                umb01.train_binary_module(mod, X_tr, y_tr_t)
                n_params = umb01.count_params(mod)
                with torch.no_grad():
                    id_l, ood_l = mod(X_te), mod(X_ood)
            elif m == "lora_adapter":
                mod = umb01.LoRAAdapterHead(d, r=4)
                umb01.train_binary_module(mod, X_tr, y_tr_t)
                n_params = umb01.count_params(mod)
                with torch.no_grad():
                    id_l, ood_l = mod(X_te), mod(X_ood)
            elif m == "activation_steering":
                pos = X_tr[y_id[idx_tr] == 1].mean(dim=0)
                neg = X_tr[y_id[idx_tr] == 0].mean(dim=0)
                steer = pos - neg
                bias = -0.5 * ((pos + neg) @ steer)
                n_params = int(d + 1)
                with torch.no_grad():
                    id_l = X_te @ steer + bias
                    ood_l = X_ood @ steer + bias
            elif m == "gor_organ":
                organ = s20.train_organ(X_tr.numpy(), y_id[idx_tr], seed=s)
                n_params = umb01.count_params(organ)
                with torch.no_grad():
                    id_l = organ(X_te).squeeze(1)
                    ood_l = organ(X_ood).squeeze(1)
            elif m == "rome_rank1_edit":
                organ = s20.train_organ(X_tr.numpy(), y_id[idx_tr], seed=s)
                n_params = umb01.count_params(organ)
                with torch.no_grad():
                    k_neg = X_tr[y_id[idx_tr] == 0].mean(dim=0)
                    w_edited = apply_rome_rank1_edit(organ.weight.detach(), k_neg, torch.tensor([-4.0]))
                    organ.weight.copy_(w_edited)
                    id_l = organ(X_te).squeeze(1)
                    ood_l = organ(X_ood).squeeze(1)
            else:
                organ = s20.train_organ(X_tr.numpy(), y_id[idx_tr], seed=s)
                n_params = umb01.count_params(organ)
                with torch.no_grad():
                    id_l = organ(X_te).squeeze(1)
                ood_l = run_ttt_entropy_adapt(organ, X_ood, steps=15, lr=5e-3)

            id_accs.append(score_predictions(id_l, y_te)["acc"])
            om = score_predictions(ood_l, y_ood, cats)
            ood_accs.append(om["acc"])
            tprs.append(om["tpr"])
            tnrs.append(om["tnr"])
            for c, v in om["per_cat"].items():
                cat_agg.setdefault(c, []).append(v)

        results[m] = {
            "id_accuracy": round(float(np.mean(id_accs)), 4),
            "ood_accuracy": round(float(np.mean(ood_accs)), 4),
            "ood_tpr": round(float(np.mean(tprs)), 4),
            "ood_tnr": round(float(np.mean(tnrs)), 4),
            "per_category_ood": {c: round(float(np.mean(vs)), 4) for c, vs in sorted(cat_agg.items())},
            "extra_params": n_params,
            "ram_kb": round(n_params * 4 / 1024.0, 2),
        }
        r = results[m]
        print(
            f"  [{m:20s}] ID={r['id_accuracy']:.3f} | OOD={r['ood_accuracy']:.4f} "
            f"(TPR={r['ood_tpr']:.2f}, TNR={r['ood_tnr']:.2f}) | Params={r['extra_params']} ({r['ram_kb']} KB)",
            flush=True,
        )

    any_pass = any(
        r["ood_accuracy"] >= 0.85 and r["ood_tpr"] >= 0.75 and r["ood_tnr"] >= 0.75
        for r in results.values()
    )
    verdict = "SUPPORTED" if any_pass else "FALSIFIED"

    report = {
        "repo_version": fp.read_repo_version(),
        "stage": "CGE-UMB-02 (Hard OOD Negation — Stage 21 Suite + ROME & TTT)",
        "weights_modified": False,
        "seeds": seeds,
        "n_ood_per_seed": 150,
        "provenance": {
            "git_commit": s29._git_commit(),
            "script_sha256": s29._sha256_file(Path(__file__).resolve()),
            "reference_model": "MorbLM_v0.3c_sft.pt",
        },
        "overall_verdict": verdict,
        "methods": results,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== CGE-UMB-02 Complete [{report['wall_sec']}s] | overall={verdict} -> {out_p} ===")


if __name__ == "__main__":
    main()
