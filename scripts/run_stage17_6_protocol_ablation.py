#!/usr/bin/env python3
"""
Stage 17.6 — Latent Message Protocol Ablation (16B / 32B / 64B / 128B vs Random 32B Control)
Evaluates how message bandwidth between Semantic/Abstain Encoder and Validator Organ affects
compositional accuracy across 3 unseen blind seeds (single L5 pass).
"""

import json
import statistics
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from morblm_unified_cli import MorbLMv1Runtime
from scripts.run_stage16_4_compositional_reasoning import build_compositional_suite
from scripts.run_stage16_6_organ_communication import LatentMessageEncoder, ValidatorOrgan, encode_item_single_pass


def extract_split(rt: MorbLMv1Runtime, suite: list[dict], label_map: dict):
    hs, fs, ys = [], [], []
    for it in suite:
        h, fl = encode_item_single_pass(rt, it)
        hs.append(h)
        fs.append(fl)
        ys.append(label_map[it["type"]])
    return torch.cat(hs, dim=0), torch.cat(fs, dim=0), torch.tensor(ys, dtype=torch.long)


def main() -> None:
    t0 = time.time()
    repo_ver = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    rt = MorbLMv1Runtime(lazy_backbone=False, verify_integrity=True)
    label_map = {"consistent_compute": 0, "contradictory_block": 1, "missing_abstain": 2}

    xh_tr, xf_tr, y_tr = extract_split(rt, build_compositional_suite(n_per_type=20, seed=202601), label_map)
    seeds = [202612, 202677, 202699]
    blind_data = {sd: extract_split(rt, build_compositional_suite(n_per_type=20, seed=sd), label_map) for sd in seeds}

    results = {}
    for d_msg in (4, 8, 16, 32):
        n_bytes = d_msg * 4
        torch.manual_seed(42)
        enc = LatentMessageEncoder(d_in=384, d_msg=d_msg)
        val = ValidatorOrgan(d_msg=d_msg)
        opt = torch.optim.AdamW(list(enc.parameters()) + list(val.parameters()), lr=2e-2, weight_decay=1e-3)
        for _ in range(250):
            opt.zero_grad()
            F.cross_entropy(val(enc(xh_tr), xf_tr), y_tr).backward()
            opt.step()
        enc.eval()
        val.eval()

        accs = []
        with torch.no_grad():
            for sd in seeds:
                xh_b, xf_b, y_b = blind_data[sd]
                preds = val(enc(xh_b), xf_b).argmax(dim=-1)
                accs.append(float((preds == y_b).float().mean().item()))
        results[f"{n_bytes}B_learned"] = {
            "floats": d_msg,
            "bytes": n_bytes,
            "acc_mean": round(statistics.mean(accs), 4),
            "acc_std": round(statistics.stdev(accs), 4),
        }

    # Random 32B control: validator receives random noise instead of learned latent message (keeps only 2 scalar flags)
    torch.manual_seed(42)
    val_rand = ValidatorOrgan(d_msg=8)
    opt_r = torch.optim.AdamW(val_rand.parameters(), lr=2e-2, weight_decay=1e-3)
    for _ in range(250):
        opt_r.zero_grad()
        noise = torch.randn(xh_tr.size(0), 8)
        F.cross_entropy(val_rand(noise, xf_tr), y_tr).backward()
        opt_r.step()
    val_rand.eval()

    rand_accs = []
    with torch.no_grad():
        for sd in seeds:
            xh_b, xf_b, y_b = blind_data[sd]
            torch.manual_seed(sd)
            preds = val_rand(torch.randn(xh_b.size(0), 8), xf_b).argmax(dim=-1)
            rand_accs.append(float((preds == y_b).float().mean().item()))
    results["32B_random_control"] = {
        "floats": 8,
        "bytes": 32,
        "acc_mean": round(statistics.mean(rand_accs), 4),
        "acc_std": round(statistics.stdev(rand_accs), 4),
    }

    gain_32b_pp = round((results["32B_learned"]["acc_mean"] - results["32B_random_control"]["acc_mean"]) * 100.0, 2)
    report = {
        "repo_version": repo_ver,
        "runtime_version": "MorbLM_Runtime_v1.0",
        "backbone_version": "MorbLM_v0.4b_sft",
        "experiment": "Stage 17.6 — Latent Message Protocol Ablation (16B/32B/64B/128B vs Random 32B)",
        "seeds": seeds,
        "results": results,
        "gain_32B_over_random_pp": gain_32b_pp,
        "overall_verdict": "PASS" if gain_32b_pp >= 15.0 else "FAIL",
        "wall_sec": round(time.time() - t0, 2),
    }

    out = ROOT / "reports/stage17_6_protocol_ablation.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": report["overall_verdict"], "gain_32B_pp": gain_32b_pp, "results": results}, indent=2))


if __name__ == "__main__":
    main()
