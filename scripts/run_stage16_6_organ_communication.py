#!/usr/bin/env python3
"""
Stage 16.6 — Organ-to-Organ Communication (Compact 32-Byte Latent Message Protocol)
Tests whether organs can communicate via a compact 8-float (32-byte) latent message vector
from a SINGLE backbone L5 pass, avoiding redundant backbone calls:
  Backbone (1x L5) -> Semantic/Abstain Encoder -> Latent Message (8 floats, 32 B)
                   -> Validator Organ (decides ACCEPT / ABSTAIN / CONFLICT) + iWSP Compute
Compares 1-pass Latent Protocol vs 2-pass Independent Backbone Calls across 3 blind seeds.
"""

import json
import statistics
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from morblm_unified_cli import MorbLMv1Runtime
from scripts.run_stage16_4_compositional_reasoning import build_compositional_suite


class LatentMessageEncoder(nn.Module):
    """Compresses backbone L5 + organ signals into an 8-float (32-byte) latent message."""
    def __init__(self, d_in: int = 384, d_msg: int = 8):
        super().__init__()
        self.proj = nn.Linear(d_in, d_msg)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.proj(h))


class ValidatorOrgan(nn.Module):
    """Consumes ONLY the compact latent message (8 floats + 2 scalar organ flags -> 3 classes)."""
    def __init__(self, d_msg: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_msg + 2, 16),
            nn.ReLU(),
            nn.Linear(16, 3),  # 0=COMPUTE, 1=CONFLICT, 2=ABSTAIN
        )

    def forward(self, msg: torch.Tensor, flags: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([msg, flags], dim=-1))


def encode_item_single_pass(rt: MorbLMv1Runtime, item: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Extracts a SINGLE L5 vector from combined input + computes scalar organ flags."""
    combined = item["base_fact"] if item["claim"] is None else f"{item['base_fact']} {item['claim']}"
    h = rt._extract_l5(combined)  # [1, 384] — single backbone pass
    with torch.no_grad():
        abs_prob = torch.sigmoid(rt.abstain_organ(rt.socket(h))).view(1, 1)
        has_claim = torch.tensor([[0.0 if item["claim"] is None else 1.0]])
    return h, torch.cat([abs_prob, has_claim], dim=-1)


def main() -> None:
    t0 = time.time()
    rt = MorbLMv1Runtime(lazy_backbone=False, verify_integrity=True)
    label_map = {"consistent_compute": 0, "contradictory_block": 1, "missing_abstain": 2}

    # Train compact LatentMessageEncoder + ValidatorOrgan on seed 202601 (N=60)
    tr_suite = build_compositional_suite(n_per_type=20, seed=202601)
    tr_h, tr_f, tr_y = [], [], []
    for it in tr_suite:
        h, fl = encode_item_single_pass(rt, it)
        tr_h.append(h)
        tr_f.append(fl)
        tr_y.append(label_map[it["type"]])
    xh_tr = torch.cat(tr_h, dim=0)
    xf_tr = torch.cat(tr_f, dim=0)
    y_tr = torch.tensor(tr_y, dtype=torch.long)

    torch.manual_seed(42)
    encoder = LatentMessageEncoder(d_in=384, d_msg=8)
    validator = ValidatorOrgan(d_msg=8)
    opt = torch.optim.AdamW(list(encoder.parameters()) + list(validator.parameters()), lr=2e-2, weight_decay=1e-3)
    for _ in range(250):
        opt.zero_grad()
        logits = validator(encoder(xh_tr), xf_tr)
        F.cross_entropy(logits, y_tr).backward()
        opt.step()
    encoder.eval()
    validator.eval()

    # Evaluate across 3 unseen blind seeds
    seeds = [202612, 202677, 202699]
    acc_1pass, lat_1pass_ms, lat_2pass_ms = [], [], []

    for sd in seeds:
        suite = build_compositional_suite(n_per_type=20, seed=sd)
        ok = 0
        for it in suite:
            ts = time.perf_counter()
            h, fl = encode_item_single_pass(rt, it)
            with torch.no_grad():
                pred_cls = int(validator(encoder(h), fl).argmax(dim=-1).item())
            if pred_cls == 0:
                pred = rt.route_and_answer(it["expr"])["answer"]
            elif pred_cls == 1:
                pred = "CONFLICT"
            else:
                pred = "ABSTAIN"
            lat_1pass_ms.append((time.perf_counter() - ts) * 1000.0)
            if pred == it["gold"]:
                ok += 1

            # Measure 2-pass baseline latency on same item
            ts2 = time.perf_counter()
            if it["claim"] is not None:
                _ = rt.compare_views(it["base_fact"], it["claim"])
            else:
                _ = rt.abstain_probability(it["base_fact"])
            lat_2pass_ms.append((time.perf_counter() - ts2) * 1000.0)

        acc_1pass.append(ok / len(suite))

    mean_acc = round(statistics.mean(acc_1pass), 4)
    mean_1p = round(statistics.mean(lat_1pass_ms), 3)
    mean_2p = round(statistics.mean(lat_2pass_ms), 3)
    speedup = round(mean_2p / max(mean_1p, 1e-6), 2)

    report = {
        "repo_version": "v1.26.0",
        "experiment": "Stage 16.6 — Organ-to-Organ Communication (32-Byte Latent Message Protocol, 3 seeds)",
        "seeds": seeds,
        "message_dim_floats": 8,
        "message_size_bytes": 32,
        "single_pass_protocol_acc_mean": mean_acc,
        "single_pass_protocol_acc_std": round(statistics.stdev(acc_1pass), 4),
        "single_pass_mean_ms": mean_1p,
        "two_pass_independent_mean_ms": mean_2p,
        "latency_speedup_x": speedup,
        "overall_verdict": "PASS" if mean_acc >= 0.90 else "FAIL",
        "wall_sec": round(time.time() - t0, 2),
    }

    out = Path("reports/stage16_6_organ_communication.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "verdict": report["overall_verdict"],
        "acc_mean": mean_acc,
        "single_pass_ms": mean_1p,
        "two_pass_ms": mean_2p,
        "speedup_x": speedup,
        "message_bytes": 32,
    }, indent=2))


if __name__ == "__main__":
    main()
