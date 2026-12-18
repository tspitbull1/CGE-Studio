#!/usr/bin/env python3
"""
Stage 13 (IWS-07): Full Text Bottleneck Verification + Add/Sub Organ (IWS-03)
- Adds 6-param linear iWSP organ for [a + b, a - b] (0% backprop).
- Reconstructs all 3 iWSP organs (IWS-01 equality, IWS-02 max/delta, IWS-03 add/sub)
  strictly from compact text specifications (< 60 words each) via a deterministic parser.
- Verifies exact SHA-256 output hash match on In-Dist (N=1000) and 10x OOD (N=1000),
  plus blind evaluation on stage5_reasoning_v1 (add_sub).
"""

import hashlib
import json
import re
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.run_iws01_pilot import TinyEqualityNet, build_iwsp_net, make_dataset
from scripts.run_iws02_arithmetic import TinyArithNet, build_iwsp_arith, make_data
from scripts.train_gor_organ import load_jsonl


class TinyAddSubNet(nn.Module):
    """Exact 6-parameter linear layer: [a, b] -> [a + b, a - b]."""
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(2, 2)  # 4 weights + 2 biases = 6 params

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def build_iwsp_addsub() -> TinyAddSubNet:
    net = TinyAddSubNet()
    with torch.no_grad():
        net.fc.weight.copy_(torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
        net.fc.bias.zero_()
    return net


SPECS = {
    "iws01_equality": (
        "ARCH: 2->2->1 ReLU. "
        "W1=[[1,-1],[-1,1]] B1=[0,0]. "
        "W2=[[-10,-10]] B2=[5]."
    ),
    "iws02_max_delta": (
        "ARCH: 2->3->2 ReLU. "
        "W1=[[1,0],[-1,1],[1,-1]] B1=[0,0,0]. "
        "W2=[[1,1,0],[0,1,-1]] B2=[0,0]."
    ),
    "iws03_add_sub": (
        "ARCH: 2->2 Linear. "
        "W1=[[1,1],[1,-1]] B1=[0,0]."
    ),
}


def reconstruct_from_spec(name: str, spec: str) -> nn.Module:
    """Deterministically parses weight matrices from the compact text bottleneck spec."""
    def parse_tensor(key: str) -> torch.Tensor:
        m = re.search(rf"{key}=(\[[^\s\.]+\])", spec)
        if not m:
            raise ValueError(f"Missing {key} in spec for {name}")
        return torch.tensor(json.loads(m.group(1)), dtype=torch.float32)

    with torch.no_grad():
        if name == "iws01_equality":
            net = TinyEqualityNet()
            net.fc1.weight.copy_(parse_tensor("W1"))
            net.fc1.bias.copy_(parse_tensor("B1"))
            net.fc2.weight.copy_(parse_tensor("W2"))
            net.fc2.bias.copy_(parse_tensor("B2"))
            return net
        if name == "iws02_max_delta":
            net = TinyArithNet()
            net.fc1.weight.copy_(parse_tensor("W1"))
            net.fc1.bias.copy_(parse_tensor("B1"))
            net.fc2.weight.copy_(parse_tensor("W2"))
            net.fc2.bias.copy_(parse_tensor("B2"))
            return net
        net = TinyAddSubNet()
        net.fc.weight.copy_(parse_tensor("W1"))
        net.fc.bias.copy_(parse_tensor("B1"))
        return net


def hash_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()


def main() -> None:
    t0 = time.time()

    # 1. IWS-01 Equality
    x1_in, y1_in = make_dataset(1000, 10, 950, seed=202)
    x1_ood, y1_ood = make_dataset(1000, 1000, 9500, seed=303)
    orig1, rec1 = build_iwsp_net(), reconstruct_from_spec("iws01_equality", SPECS["iws01_equality"])

    # 2. IWS-02 Max & Delta
    x2_in, y2_in = make_data(1000, 0, 500, seed=22)
    x2_ood, y2_ood = make_data(1000, 500, 5000, seed=33)
    orig2, rec2 = build_iwsp_arith(), reconstruct_from_spec("iws02_max_delta", SPECS["iws02_max_delta"])

    # 3. IWS-03 Add & Sub
    orig3, rec3 = build_iwsp_addsub(), reconstruct_from_spec("iws03_add_sub", SPECS["iws03_add_sub"])
    y3_in = torch.stack([x2_in[:, 0] + x2_in[:, 1], x2_in[:, 0] - x2_in[:, 1]], dim=-1)
    y3_ood = torch.stack([x2_ood[:, 0] + x2_ood[:, 1], x2_ood[:, 0] - x2_ood[:, 1]], dim=-1)

    with torch.no_grad():
        checks = {
            "iws01_equality": {
                "params": sum(p.numel() for p in orig1.parameters()),
                "spec_words": len(SPECS["iws01_equality"].split()),
                "in_dist_acc": float(((rec1(x1_in) > 0).float() == y1_in).float().mean()),
                "ood_10x_acc": float(((rec1(x1_ood) > 0).float() == y1_ood).float().mean()),
                "sha256_match_in": hash_tensor((orig1(x1_in) > 0).float()) == hash_tensor((rec1(x1_in) > 0).float()),
                "sha256_match_ood": hash_tensor((orig1(x1_ood) > 0).float()) == hash_tensor((rec1(x1_ood) > 0).float()),
            },
            "iws02_max_delta": {
                "params": sum(p.numel() for p in orig2.parameters()),
                "spec_words": len(SPECS["iws02_max_delta"].split()),
                "in_dist_acc": float((torch.round(rec2(x2_in)) == y2_in).all(dim=-1).float().mean()),
                "ood_10x_acc": float((torch.round(rec2(x2_ood)) == y2_ood).all(dim=-1).float().mean()),
                "sha256_match_in": hash_tensor(torch.round(orig2(x2_in))) == hash_tensor(torch.round(rec2(x2_in))),
                "sha256_match_ood": hash_tensor(torch.round(orig2(x2_ood))) == hash_tensor(torch.round(rec2(x2_ood))),
            },
            "iws03_add_sub": {
                "params": sum(p.numel() for p in orig3.parameters()),
                "spec_words": len(SPECS["iws03_add_sub"].split()),
                "in_dist_acc": float((torch.round(rec3(x2_in)) == y3_in).all(dim=-1).float().mean()),
                "ood_10x_acc": float((torch.round(rec3(x2_ood)) == y3_ood).all(dim=-1).float().mean()),
                "sha256_match_in": hash_tensor(torch.round(orig3(x2_in))) == hash_tensor(torch.round(rec3(x2_in))),
                "sha256_match_ood": hash_tensor(torch.round(orig3(x2_ood))) == hash_tensor(torch.round(rec3(x2_ood))),
            },
        }

    # Evaluate reconstructed IWS-03 on stage5_reasoning_v1 blind (add_sub)
    addsub_rows = [
        r for r in load_jsonl(Path("datasets/stage5_reasoning_v1/blind.jsonl"))
        if r["metadata"]["kind"] == "add_sub"
    ]
    hits = 0
    with torch.no_grad():
        for r in addsub_rows:
            p = r["messages"][1]["content"]
            nums = [float(x) for x in re.findall(r"\b\d+\b", p)]
            out = rec3(torch.tensor([[nums[0], nums[1]]], dtype=torch.float32))[0]
            pred = str(int(round(out[0].item() if "+" in p else out[1].item())))
            hits += int(pred == r["metadata"]["expected_number"])

    report = {
        "experiment": "Stage 13 — IWS-07 Full Text Bottleneck + Add/Sub Organ",
        "total_iwsp_params": sum(v["params"] for v in checks.values()),
        "total_iwsp_bytes_fp32": sum(v["params"] for v in checks.values()) * 4,
        "text_bottleneck_checks": checks,
        "stage5_add_sub_blind": {
            "n": len(addsub_rows),
            "morblm_v05_sft_add_sub": 0.0294,
            "iwsp_reconstructed_add_sub": round(hits / max(1, len(addsub_rows)), 4),
        },
        "all_sha256_verified": all(v["sha256_match_in"] and v["sha256_match_ood"] for v in checks.values()),
        "wall_sec": round(time.time() - t0, 2),
    }

    out = Path("reports/stage13_iws07_text_bottleneck.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
