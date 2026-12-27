#!/usr/bin/env python3
"""
Stage 13 (IWS-08): Hybrid iWSP Solver on External MEM-10 Blind Benchmark (N=360)
Uses programmed neural organs (0% backprop, 26 params total):
  - IWS-02 (17 params): max(t1, t2) to select latest timestamp
  - IWS-01 (9 params):  a == b (scaled x100) to detect contested conflicts at latest timestamp
Compares directly against MorbLM_v0.4b_sft (22.78%) and Qwen2.5-0.5B (1.67%).
"""

import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.run_iws01_pilot import build_iwsp_net
from scripts.run_iws02_arithmetic import build_iwsp_arith
from scripts.run_mem10_blind_benchmark import build_blind_suite, score_predictions


def parse_epoch_hours(ts: str) -> float:
    dt = datetime.fromisoformat(ts)
    # Offset from 2020-01-01 in hours so float32 stays exact
    base = datetime(2020, 1, 1)
    return (dt - base).total_seconds() / 3600.0


def solve_mem10_item(user_msg: str, eq_net, arith_net) -> str:
    q_m = re.search(r"Яке актуальне значення\s+([A-Za-z0-9_]+\.[A-Za-z0-9_]+)\?", user_msg)
    if not q_m:
        return "ABSTAIN: INSUFFICIENT_EVIDENCE"
    target_key = q_m.group(1)

    facts_part = user_msg.split("\nПитання:")[0].replace("Факти:", "").strip()
    clauses = [c.strip() for c in facts_part.split(";") if c.strip()]

    records = []
    esc = re.escape(target_key)
    for cl in clauses:
        # Transition: Entity.attr змінився з OLD на NEW о TS
        m_tr = re.search(rf"{esc}\s+змінився з\s+([0-9.]+)\s+на\s+([0-9.]+)\s+о\s+(\d{{4}}-\d{{2}}-\d{{2}}T\d{{2}}:\d{{2}}:\d{{2}})", cl)
        if m_tr:
            records.append((m_tr.group(2), parse_epoch_hours(m_tr.group(3))))
            continue
        # Direct / Conflict: Entity.attr = VAL о TS
        m_dir = re.search(rf"{esc}\s*=\s*([0-9.]+)\s+о\s+(\d{{4}}-\d{{2}}-\d{{2}}T\d{{2}}:\d{{2}}:\d{{2}})", cl)
        if m_dir:
            records.append((m_dir.group(1), parse_epoch_hours(m_dir.group(2))))

    if not records:
        return "ABSTAIN: INSUFFICIENT_EVIDENCE"

    # Find latest timestamp via IWS-02 (max(a, b))
    with torch.no_grad():
        max_t = records[0][1]
        for _, t in records[1:]:
            max_t = float(arith_net(torch.tensor([[max_t, t]], dtype=torch.float32))[0, 0].item())

        # Keep records at latest timestamp via IWS-01 (a == b)
        latest_vals = []
        for val_str, t in records:
            is_latest = eq_net(torch.tensor([[round(t), round(max_t)]], dtype=torch.float32)).item() > 0.0
            if is_latest:
                latest_vals.append(val_str)

        # Check if all values at latest timestamp agree via IWS-01 (scaled x100 for 2-decimal precision)
        ref_v = round(float(latest_vals[0]) * 100)
        for v_str in latest_vals[1:]:
            cur_v = round(float(v_str) * 100)
            same = eq_net(torch.tensor([[float(ref_v), float(cur_v)]], dtype=torch.float32)).item() > 0.0
            if not same:
                return "ABSTAIN: CONTESTED_CONFLICT"

    return latest_vals[0]


def main() -> None:
    t0 = time.time()
    eq_net = build_iwsp_net()
    arith_net = build_iwsp_arith()

    suite = build_blind_suite(n_per_cat=90, seed=202612)
    preds = [solve_mem10_item(item["user_msg"], eq_net, arith_net) for item in suite]
    metrics = score_predictions(suite, preds)
    metrics["wall_sec"] = round(time.time() - t0, 4)

    report = {
        "experiment": "Stage 13 — IWS-08 Hybrid iWSP Solver on External MEM-10 Blind (N=360)",
        "iwsp_params_used": sum(p.numel() for p in eq_net.parameters()) + sum(p.numel() for p in arith_net.parameters()),
        "iwsp_bytes_fp32": (sum(p.numel() for p in eq_net.parameters()) + sum(p.numel() for p in arith_net.parameters())) * 4,
        "base_weights_modified_pct": 0.0,
        "comparison_strict_exact": {
            "MorbLM_v0.3c_sft": 0.0,
            "Qwen2.5-0.5B-Instruct": 0.0167,
            "MorbLM_v0.4b_sft": 0.2278,
            "IWS-08_Hybrid_26_params": metrics["strict_exact"],
        },
        "metrics": metrics,
    }

    out = Path("reports/stage13_iws08_mem10_hybrid.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["comparison_strict_exact"], indent=2))
    print(f"strict={metrics['strict_exact']} | value={metrics['value_exact']} | abstain={metrics['abstain_exact']} | e2e={metrics['validator_e2e']} (FA={metrics['false_accepts']}) | wall={metrics['wall_sec']}s")


if __name__ == "__main__":
    main()
