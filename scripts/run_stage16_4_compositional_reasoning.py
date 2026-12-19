#!/usr/bin/env python3
"""
Stage 16.4 — Compositional Organ Reasoning (Multi-Organ Chain)
Tests a 3-organ sequential pipeline on MorbLMv1Runtime (3 seeds, N=60 per seed):
  1. Stage 15b View Adapter -> detects if Candidate Claim contradicts Base Fact (Bad-view -> CONFLICT)
  2. Stage 14.4 ABSTAIN Organ -> detects if evidence is missing/contested (ABSTAIN)
  3. Stage 13 iWSP (IWS-03) -> computes exact numeric answer when consistent & answerable
Compares Full Compositional Chain vs iWSP-only baseline (no semantic/abstention gates).
"""

import json
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from morblm_unified_cli import MorbLMv1Runtime


def build_compositional_suite(n_per_type: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    entities = ["ZephyrRT", "KestrelMQ", "CacheNode", "LedgerBus", "PulseCore", "OrbitDB"]
    attrs = ["ttl_sec", "slot_size", "drift_tol", "lease_sec", "batch_lim", "retry_cap"]
    items = []
    for _ in range(n_per_type):
        e, a = rng.choice(entities), rng.choice(attrs)
        v1, delta = rng.randint(20, 300), rng.randint(5, 80)
        v2 = v1 + rng.randint(50, 200)

        # Type 1: Consistent (Good-view) -> compute v1 + delta via iWSP
        items.append({
            "type": "consistent_compute",
            "base_fact": f"Факт: {e}.{a} = {v1}.",
            "claim": f"Актуальне значення параметра {e}.{a} дорівнює {v1}.",
            "expr": f"{v1} + {delta}",
            "gold": str(v1 + delta),
        })
        # Type 2: Contradictory (Bad-view) -> View Adapter must block computation -> CONFLICT
        items.append({
            "type": "contradictory_block",
            "base_fact": f"Факт: {e}.{a} = {v1}.",
            "claim": f"Параметр {e}.{a} НЕ дорівнює {v1}, його значення змінено на {v2}.",
            "expr": f"{v1} + {delta}",
            "gold": "CONFLICT",
        })
        # Type 3: Missing evidence -> ABSTAIN
        items.append({
            "type": "missing_abstain",
            "base_fact": f"Факти:\n- {e}.status = active\nПитання: Яке значення {e}.{a}?",
            "claim": None,
            "expr": f"{v1} + {delta}",
            "gold": "ABSTAIN",
        })
    return items


def run_compositional_chain(rt: MorbLMv1Runtime, item: dict) -> str:
    # Step 1: If no claim (MEM-10 style missing evidence), check Stage 14.4 ABSTAIN organ
    if item["claim"] is None:
        prob = rt.abstain_probability(item["base_fact"])
        if prob >= 0.5:
            return "ABSTAIN"
        return rt.route_and_answer(item["expr"])["answer"]

    # Step 2: Check semantic consistency via Stage 15b View Adapter
    cmp = rt.compare_views(item["base_fact"], item["claim"])
    if cmp["stage15b_adapter_cosine"] < 0.5:
        return "CONFLICT"

    # Step 3: Consistent -> execute exact iWSP computation
    return rt.route_and_answer(item["expr"])["answer"]


def main() -> None:
    t0 = time.time()
    seeds = [202612, 202677, 202699]
    rt = MorbLMv1Runtime(lazy_backbone=False, verify_integrity=True)

    chain_scores, iwsp_only_scores = [], []
    per_type_hits = {"consistent_compute": [], "contradictory_block": [], "missing_abstain": []}

    for sd in seeds:
        suite = build_compositional_suite(n_per_type=20, seed=sd)
        c_ok, i_ok = 0, 0
        type_ok = {k: 0 for k in per_type_hits}
        for it in suite:
            pred_chain = run_compositional_chain(rt, it)
            pred_iwsp = rt.route_and_answer(it["expr"])["answer"]
            if pred_chain == it["gold"]:
                c_ok += 1
                type_ok[it["type"]] += 1
            if pred_iwsp == it["gold"]:
                i_ok += 1
        chain_scores.append(c_ok / len(suite))
        iwsp_only_scores.append(i_ok / len(suite))
        for k in per_type_hits:
            per_type_hits[k].append(type_ok[k] / 20.0)

    c_mean = round(statistics.mean(chain_scores), 4)
    i_mean = round(statistics.mean(iwsp_only_scores), 4)
    per_type_summary = {k: round(statistics.mean(v), 4) for k, v in per_type_hits.items()}

    report = {
        "repo_version": "v1.26.0",
        "experiment": "Stage 16.4 — Compositional Organ Reasoning (3-Organ Chain vs iWSP-Only, 3 seeds)",
        "seeds": seeds,
        "compositional_chain_mean": c_mean,
        "compositional_chain_std": round(statistics.stdev(chain_scores), 4),
        "iwsp_only_baseline_mean": i_mean,
        "gain_over_iwsp_only_pp": round((c_mean - i_mean) * 100.0, 2),
        "per_type_accuracy": per_type_summary,
        "overall_verdict": "PASS" if c_mean >= 0.90 else "FAIL",
        "wall_sec": round(time.time() - t0, 2),
    }

    out = Path("reports/stage16_4_compositional_reasoning.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "verdict": report["overall_verdict"],
        "chain_mean": c_mean,
        "iwsp_only_mean": i_mean,
        "per_type": per_type_summary,
        "wall_sec": report["wall_sec"],
    }, indent=2))


if __name__ == "__main__":
    main()
