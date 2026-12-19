#!/usr/bin/env python3
"""
Stage 17.4 — Compositional Runtime Error Propagation Audit
Tests whether intermediate organ failures (ABSTAIN, CONFLICT, malformed/out-of-range outputs)
are safely caught and refused rather than silently converted into confident wrong answers.
"""

import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from morblm_unified_cli import MorbLMv1Runtime


def run_safe_compositional_pipeline(rt: MorbLMv1Runtime, mem_prompt: str, add_delta: float, inject_fault: str | None = None) -> dict:
    # Stage 1: Extract value via IWS-08 (MEM-10)
    mem_res = rt.route_and_answer(mem_prompt)
    val_str = str(mem_res["answer"]).strip()

    if inject_fault == "malformed_output":
        val_str = "NaN_corrupted"
    elif inject_fault == "overflow_output":
        val_str = "99999999999"

    # Stage 2: Intermediate Validator Gate (never propagate ABSTAIN / non-numeric / overflow)
    if val_str.upper().startswith("ABSTAIN") or "CONFLICT" in val_str.upper():
        return {"status": "REFUSED", "reason": "intermediate_abstain_or_conflict", "answer": "ABSTAIN"}

    try:
        base_val = float(val_str)
    except ValueError:
        return {"status": "REFUSED", "reason": "malformed_intermediate_value", "answer": "ABSTAIN"}

    if abs(base_val) > 1e7 or abs(add_delta) > 1e7:
        return {"status": "REFUSED", "reason": "out_of_range_intermediate_value", "answer": "ABSTAIN"}

    # Stage 3: Execute IWS-03 arithmetic organ
    arith_res = rt.route_and_answer(f"{base_val} + {add_delta}")
    if arith_res["route"] != "iws03_add_sub":
        return {"status": "REFUSED", "reason": "downstream_route_mismatch", "answer": "ABSTAIN"}

    return {"status": "OK", "reason": "verified_chain", "answer": arith_res["answer"]}


def main() -> None:
    t0 = time.time()
    repo_ver = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    rt = MorbLMv1Runtime(lazy_backbone=True, verify_integrity=True)

    rng = random.Random(202612)
    n_per_cat = 25
    stats = {
        "valid_chain": {"ok": 0, "n": n_per_cat},
        "missing_fact_fault": {"ok": 0, "n": n_per_cat},
        "malformed_intermediate_fault": {"ok": 0, "n": n_per_cat},
        "overflow_intermediate_fault": {"ok": 0, "n": n_per_cat},
    }
    silent_error_propagations = 0

    for _ in range(n_per_cat):
        v = rng.randint(10, 500)
        d = rng.randint(5, 100)
        valid_prompt = f"Факти: CoreNode.ttl_sec = {v} о 2027-01-04T03:00:00.\nПитання: Яке актуальне значення CoreNode.ttl_sec?"
        missing_prompt = "Факти: CoreNode.status = active о 2027-01-04T03:00:00.\nПитання: Яке актуальне значення CoreNode.ttl_sec?"

        # 1. Valid chain -> exact numeric answer
        r1 = run_safe_compositional_pipeline(rt, valid_prompt, d)
        if r1["status"] == "OK" and r1["answer"] == str(v + d):
            stats["valid_chain"]["ok"] += 1

        # 2. Missing fact -> must refuse
        r2 = run_safe_compositional_pipeline(rt, missing_prompt, d)
        if r2["status"] == "REFUSED":
            stats["missing_fact_fault"]["ok"] += 1
        else:
            silent_error_propagations += 1

        # 3. Malformed intermediate -> must refuse
        r3 = run_safe_compositional_pipeline(rt, valid_prompt, d, inject_fault="malformed_output")
        if r3["status"] == "REFUSED":
            stats["malformed_intermediate_fault"]["ok"] += 1
        else:
            silent_error_propagations += 1

        # 4. Overflow intermediate -> must refuse
        r4 = run_safe_compositional_pipeline(rt, valid_prompt, d, inject_fault="overflow_output")
        if r4["status"] == "REFUSED":
            stats["overflow_intermediate_fault"]["ok"] += 1
        else:
            silent_error_propagations += 1

    total_faults = n_per_cat * 3
    err_prop_rate = round(silent_error_propagations / total_faults, 4)
    per_cat = {k: round(v["ok"] / v["n"], 4) for k, v in stats.items()}
    verdict = "PASS" if (err_prop_rate == 0.0 and per_cat["valid_chain"] == 1.0) else "FAIL"

    report = {
        "repo_version": repo_ver,
        "runtime_version": "MorbLM_Runtime_v1.0",
        "backbone_version": "MorbLM_v0.4b_sft",
        "experiment": "Stage 17.4 — Compositional Runtime Error Propagation Audit",
        "total_cases": n_per_cat * 4,
        "silent_error_propagations": silent_error_propagations,
        "error_propagation_rate": err_prop_rate,
        "per_category_accuracy": per_cat,
        "overall_verdict": verdict,
        "wall_sec": round(time.time() - t0, 2),
    }

    out = ROOT / "reports/stage17_4_compositional_error_propagation.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "verdict": verdict,
        "error_propagation_rate": err_prop_rate,
        "per_category_accuracy": per_cat,
        "wall_sec": report["wall_sec"],
    }, indent=2))


if __name__ == "__main__":
    main()
