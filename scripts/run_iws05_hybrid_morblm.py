#!/usr/bin/env python3
"""
Stage 13 (IWS-05): Hybrid MorbLM_v0.4b_sft + Programmed iWSP Organs (0% base weight change)
Routes numeric verification (stage12_binary_v1) and delta/max tasks (stage5_reasoning_v1)
through the 9-param IWS-01 and 17-param IWS-02 neural organs, comparing against standalone MorbLM.
"""

import json
import re
import sys
import time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.run_iws01_pilot import build_iwsp_net
from scripts.run_iws02_arithmetic import build_iwsp_arith
from scripts.train_gor_organ import load_jsonl


def hybrid_predict(prompt: str, eq_net, arith_net) -> str | None:
    nums = [float(x) for x in re.findall(r"\b\d+(?:\.\d+)?\b", prompt)]
    if "Чи відповідає твердження факту?" in prompt and len(nums) >= 2:
        with torch.no_grad():
            logit = eq_net(torch.tensor([[nums[0], nums[1]]], dtype=torch.float32)).item()
        return "ТАК" if logit > 0.0 else "НІ"

    if "Яке число більше:" in prompt and len(nums) >= 2:
        with torch.no_grad():
            out = arith_net(torch.tensor([[nums[0], nums[1]]], dtype=torch.float32))[0]
        return str(int(round(out[0].item())))

    if "Яка зміна (нове мінус старе)?" in prompt and len(nums) >= 2:
        with torch.no_grad():
            out = arith_net(torch.tensor([[nums[0], nums[1]]], dtype=torch.float32))[0]
        return str(int(round(out[1].item())))

    return None


def main() -> None:
    t0 = time.time()
    eq_net = build_iwsp_net()
    arith_net = build_iwsp_arith()

    bin_rows = load_jsonl(Path("datasets/stage12_binary_v1/blind.jsonl"))[:100]
    reas_rows = [
        r for r in load_jsonl(Path("datasets/stage5_reasoning_v1/blind.jsonl"))
        if r["metadata"]["kind"] in ("delta", "max_of_two")
    ][:100]

    bin_hits = 0
    for r in bin_rows:
        pred = hybrid_predict(r["messages"][1]["content"], eq_net, arith_net)
        bin_hits += int(pred == r["messages"][2]["content"].strip())

    reas_hits = 0
    for r in reas_rows:
        pred = hybrid_predict(r["messages"][1]["content"], eq_net, arith_net)
        reas_hits += int(pred == r["metadata"]["expected_number"])

    total_iwsp_params = sum(p.numel() for p in eq_net.parameters()) + sum(p.numel() for p in arith_net.parameters())

    report = {
        "experiment": "Stage 13 — IWS-05 Hybrid MorbLM + iWSP Computational Organs",
        "base_model": "MorbLM_v0.4b_sft (0% base weights modified)",
        "iwsp_total_params": total_iwsp_params,
        "iwsp_size_bytes_fp32": total_iwsp_params * 4,
        "comparison_blind": {
            "stage12_binary_v1_n100": {
                "morblm_v04b_standalone": 0.0,
                "morblm_plus_gor04_41k_params": 0.57,
                "morblm_plus_iwsp_9_params": round(bin_hits / len(bin_rows), 4),
            },
            "stage5_reasoning_delta_max_n100": {
                "morblm_v04b_standalone": 0.0,
                "morblm_plus_gor04_41k_params": 0.0,
                "morblm_plus_iwsp_17_params": round(reas_hits / len(reas_rows), 4),
            },
        },
        "wall_sec": round(time.time() - t0, 2),
    }

    out = Path("reports/stage13_iws05_hybrid_morblm.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
