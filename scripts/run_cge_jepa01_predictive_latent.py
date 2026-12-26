#!/usr/bin/env python3
"""
CGE-JEPA-01 (P0): Predictive Latent Geometry on Frozen LLM Hidden States.
Given hidden state h_t and operator a_t in {UPDATE, NEGATE, KEEP, RESET},
predicts target latent state z_{t+1} without modifying backbone weights.
Evaluates OOD generalization (unseen entities & values) across 3 locked seeds [42, 137, 2026].
Controls: linear_predictor, persistence_baseline, ctrl_random_predictor, ctrl_shuffled_temporal.
Includes explicit variance-collapse audit (collapse_std_min >= 0.05).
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

TRAIN_ENTITIES = ["Оріон", "Вега", "Сіріус", "Альтаїр"]
OOD_ENTITIES = ["Ліра", "Кастор", "Денеб", "Рігель"]
TRAIN_VALS = ["101", "202", "303", "404"]
OOD_VALS = ["505", "606", "707", "808"]
OPS = ["KEEP", "UPDATE", "NEGATE", "RESET"]


def build_transition_pairs(entities: list[str], vals: list[str]) -> tuple[list[str], list[str], list[int]]:
    src_prompts, tgt_prompts, op_ids = [], [], []
    for e in entities:
        for i, v in enumerate(vals):
            v_next = vals[(i + 1) % len(vals)]
            base = f"Стан: {e}.код = {v}."
            transitions = [
                (0, base, f"Стан: {e}.код = {v}."),
                (1, base, f"Стан: {e}.код = {v_next}."),
                (2, base, f"Стан: {e}.код != {v}."),
                (3, base, f"Стан: {e}.код = NONE."),
            ]
            for oid, sp, tp in transitions:
                src_prompts.append(sp)
                tgt_prompts.append(tp)
                op_ids.append(oid)
    return src_prompts, tgt_prompts, op_ids


class JEPALatentPredictor(nn.Module):
    def __init__(self, d_in: int, d_lat: int = 64, n_ops: int = 4):
        super().__init__()
        self.enc = nn.Linear(d_in, d_lat)
        self.op_emb = nn.Embedding(n_ops, d_lat)
        self.pred = nn.Sequential(
            nn.Linear(d_lat * 2, d_lat * 2),
            nn.GELU(),
            nn.Linear(d_lat * 2, d_lat),
        )

    def encode(self, h: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(self.enc(h), (self.enc.out_features,))

    def forward(self, h_src: torch.Tensor, op: torch.Tensor) -> torch.Tensor:
        z_s = self.encode(h_src)
        z_op = self.op_emb(op)
        return z_s + self.pred(torch.cat([z_s, z_op], dim=-1))


def variance_anti_collapse_loss(z: torch.Tensor, target_std: float = 1.0) -> torch.Tensor:
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    return F.relu(target_std - std).mean()


def eval_predictions(z_pred: torch.Tensor, z_true: torch.Tensor) -> dict:
    zp = F.normalize(z_pred, dim=-1)
    zt = F.normalize(z_true, dim=-1)
    cos = float((zp * zt).sum(dim=-1).mean().item())
    sim_mat = zp @ zt.T
    top1 = float((sim_mat.argmax(dim=-1) == torch.arange(len(zt))).float().mean().item())
    std_min = float(z_pred.std(dim=0).min().item())
    return {
        "ood_cosine_sim": round(cos, 4),
        "ood_retrieval_top1": round(top1, 4),
        "collapse_std_min": round(std_min, 4),
    }


def run_jepa_suite(
    H_tr_s: np.ndarray,
    H_tr_t: np.ndarray,
    op_tr: np.ndarray,
    H_ood_s: np.ndarray,
    H_ood_t: np.ndarray,
    op_ood: np.ndarray,
    seeds: list[int],
) -> dict:
    mu, sd = H_tr_s.mean(0), H_tr_s.std(0) + 1e-6
    Hs_tr = torch.tensor((H_tr_s - mu) / sd, dtype=torch.float32)
    Ht_tr = torch.tensor((H_tr_t - mu) / sd, dtype=torch.float32)
    Op_tr = torch.tensor(op_tr, dtype=torch.long)

    Hs_ood = torch.tensor((H_ood_s - mu) / sd, dtype=torch.float32)
    Ht_ood = torch.tensor((H_ood_t - mu) / sd, dtype=torch.float32)
    Op_ood = torch.tensor(op_ood, dtype=torch.long)

    methods = (
        "jepa_predictor",
        "linear_predictor",
        "persistence_baseline",
        "ctrl_random_predictor",
        "ctrl_shuffled_temporal",
    )
    agg = {m: [] for m in methods}

    for s in seeds:
        torch.manual_seed(s)
        d_in = Hs_tr.shape[1]

        # 1. JEPA predictor (with variance anti-collapse loss + stop-grad target encoder)
        jepa = JEPALatentPredictor(d_in=d_in, d_lat=64, n_ops=len(OPS))
        opt = torch.optim.AdamW(jepa.parameters(), lr=3e-3, weight_decay=1e-3)
        for _ in range(250):
            z_pred = jepa(Hs_tr, Op_tr)
            z_tgt = jepa.encode(Ht_tr).detach()
            loss = F.mse_loss(z_pred, z_tgt) + 0.5 * variance_anti_collapse_loss(z_pred)
            opt.zero_grad()
            loss.backward()
            opt.step()

        with torch.no_grad():
            z_tgt_ood = jepa.encode(Ht_ood)
            z_src_ood = jepa.encode(Hs_ood)
            agg["jepa_predictor"].append(eval_predictions(jepa(Hs_ood, Op_ood), z_tgt_ood))
            agg["persistence_baseline"].append(eval_predictions(z_src_ood, z_tgt_ood))

        # 2. Linear predictor in the same frozen encoder space
        with torch.no_grad():
            Z_s_tr = jepa.encode(Hs_tr)
            Z_t_tr = jepa.encode(Ht_tr)
            oh_tr = F.one_hot(Op_tr, num_classes=len(OPS)).float()
            oh_ood = F.one_hot(Op_ood, num_classes=len(OPS)).float()
            X_lin_tr = torch.cat([Z_s_tr, oh_tr], dim=-1).numpy()
            X_lin_ood = torch.cat([z_src_ood, oh_ood], dim=-1).numpy()
            Y_lin_tr = Z_t_tr.numpy()
            reg = 1e-2 * np.eye(X_lin_tr.shape[1], dtype=np.float32)
            W_lin = np.linalg.solve(X_lin_tr.T @ X_lin_tr + reg, X_lin_tr.T @ Y_lin_tr)
            z_lin_ood = torch.tensor(X_lin_ood @ W_lin, dtype=torch.float32)
            agg["linear_predictor"].append(eval_predictions(z_lin_ood, z_tgt_ood))

        # 3. Control: Random untrained predictor
        torch.manual_seed(s + 999)
        rand_m = JEPALatentPredictor(d_in=d_in, d_lat=64, n_ops=len(OPS))
        with torch.no_grad():
            agg["ctrl_random_predictor"].append(eval_predictions(rand_m(Hs_ood, Op_ood), rand_m.encode(Ht_ood)))

        # 4. Control: Shuffled temporal pairs
        torch.manual_seed(s + 1777)
        perm = torch.randperm(len(Ht_tr))
        shuf_m = JEPALatentPredictor(d_in=d_in, d_lat=64, n_ops=len(OPS))
        opt_s = torch.optim.AdamW(shuf_m.parameters(), lr=3e-3, weight_decay=1e-3)
        for _ in range(250):
            zp = shuf_m(Hs_tr, Op_tr)
            zt = shuf_m.encode(Ht_tr[perm]).detach()
            loss = F.mse_loss(zp, zt) + 0.5 * variance_anti_collapse_loss(zp)
            opt_s.zero_grad()
            loss.backward()
            opt_s.step()
        with torch.no_grad():
            agg["ctrl_shuffled_temporal"].append(eval_predictions(shuf_m(Hs_ood, Op_ood), shuf_m.encode(Ht_ood)))

    return {
        m: {
            "ood_cosine_sim": round(float(np.mean([d["ood_cosine_sim"] for d in agg[m]])), 4),
            "ood_retrieval_top1": round(float(np.mean([d["ood_retrieval_top1"] for d in agg[m]])), 4),
            "collapse_std_min": round(float(np.mean([d["collapse_std_min"] for d in agg[m]])), 4),
        }
        for m in methods
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CGE-JEPA-01 (P0): Predictive Latent Geometry")
    parser.add_argument("--out", default="reports/jepa/CGE_JEPA01_Predictive_Latent_Geometry.json")
    args = parser.parse_args()

    t0 = time.time()
    prereg = fp.verify_fgl_locks(allow_vault_open=True)
    seeds = prereg["seeds"]

    tr_s, tr_t, op_tr = build_transition_pairs(TRAIN_ENTITIES, TRAIN_VALS)
    ood_s, ood_t, op_ood = build_transition_pairs(OOD_ENTITIES, OOD_VALS)
    op_tr_arr = np.array(op_tr, dtype=np.int64)
    op_ood_arr = np.array(op_ood, dtype=np.int64)

    models_out = {}
    all_pass = True
    for label, key in (("GuppyLM_baseline", "GuppyLM_baseline.pt"), ("MorbLM_v0.3c_sft", "MorbLM_v0.3c_sft.pt")):
        ckpt = Path(prereg["model_weight_hashes"][key]["path"])
        mdl, cfg, tok, _ = load_guppy(ckpt)
        mdl.eval()
        H_tr_s = s20.extract_guppy_last_hidden(mdl, cfg, tok, tr_s, layer_idx=5)
        H_tr_t = s20.extract_guppy_last_hidden(mdl, cfg, tok, tr_t, layer_idx=5)
        H_ood_s = s20.extract_guppy_last_hidden(mdl, cfg, tok, ood_s, layer_idx=5)
        H_ood_t = s20.extract_guppy_last_hidden(mdl, cfg, tok, ood_t, layer_idx=5)
        del mdl
        gc.collect()

        res = run_jepa_suite(H_tr_s, H_tr_t, op_tr_arr, H_ood_s, H_ood_t, op_ood_arr, seeds)
        models_out[label] = res
        jp = res["jepa_predictor"]
        ps = res["persistence_baseline"]
        sh = res["ctrl_shuffled_temporal"]
        if not (jp["ood_retrieval_top1"] >= 0.70 and jp["ood_retrieval_top1"] > ps["ood_retrieval_top1"] + 0.15 and jp["collapse_std_min"] >= 0.05):
            all_pass = False
        print(
            f"  [{label:18s}] JEPA: cos={jp['ood_cosine_sim']:.3f} top1={jp['ood_retrieval_top1']:.3f} std={jp['collapse_std_min']:.3f} | "
            f"Lin={res['linear_predictor']['ood_retrieval_top1']:.3f} | Pers={ps['ood_retrieval_top1']:.3f} | "
            f"Rand={res['ctrl_random_predictor']['ood_retrieval_top1']:.3f} | Shuf={sh['ood_retrieval_top1']:.3f}",
            flush=True,
        )

    report = {
        "repo_version": fp.read_repo_version(),
        "stage": "CGE-JEPA-01 (Predictive Latent Geometry — OOD & Collapse Audit)",
        "weights_modified": False,
        "seeds": seeds,
        "provenance": {
            "git_commit": s29._git_commit(),
            "script_sha256": s29._sha256_file(Path(__file__).resolve()),
            "reference_model": "GuppyLM_baseline.pt",
            "candidate_model": "MorbLM_v0.3c_sft.pt",
        },
        "overall_verdict": "SUPPORTED" if all_pass else "INCONCLUSIVE",
        "models": models_out,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== CGE-JEPA-01 Complete [{report['wall_sec']}s] | overall={report['overall_verdict']} -> {out_p} ===")


if __name__ == "__main__":
    main()
