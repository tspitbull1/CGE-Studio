#!/usr/bin/env python3
"""
Stage 17.2 — Benchmark v2 (1,050+ queries, 3 independent seeds, p50/p95/p99, 95% CI, RAM, Cold-Start)
Measures MorbLM Runtime v1.0 across:
  - 600 arithmetic queries (300 In-Dist + 300 10x OOD across 3 seeds)
  - 450 blind MEM-10 queries (150 per seed across 3 seeds)
  - Cold-start latency (lazy init vs full backbone+SHA-256 load) and peak RSS memory
"""

import json
import math
import random
import resource
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from morblm_unified_cli import MorbLMv1Runtime
from scripts.run_mem10_blind_benchmark import build_blind_suite, score_predictions


def pct(sorted_vals: list[float], p: float) -> float:
    idx = min(len(sorted_vals) - 1, int(len(sorted_vals) * p))
    return round(sorted_vals[idx], 4)


def summarize(lats_ms: list[float]) -> dict:
    s = sorted(lats_ms)
    mean_ms = statistics.mean(s)
    std_ms = statistics.stdev(s) if len(s) > 1 else 0.0
    ci95 = 1.96 * std_ms / math.sqrt(max(len(s), 1))
    return {
        "n": len(s),
        "mean_ms": round(mean_ms, 4),
        "ci95_ms": round(ci95, 4),
        "p50_ms": pct(s, 0.50),
        "p95_ms": pct(s, 0.95),
        "p99_ms": pct(s, 0.99),
        "qps": round(1000.0 / max(mean_ms, 1e-6), 1),
    }


def main() -> None:
    t0 = time.time()
    repo_ver = (ROOT / "VERSION").read_text(encoding="utf-8").strip()

    # 1. Cold-start measurements
    ts = time.perf_counter()
    rt = MorbLMv1Runtime(lazy_backbone=True, verify_integrity=True)
    cold_lazy_ms = round((time.perf_counter() - ts) * 1000.0, 2)

    ts = time.perf_counter()
    rt._ensure_backbone()
    cold_full_ms = round((time.perf_counter() - ts) * 1000.0, 2)

    # Warmup
    _ = rt.route_and_answer("10 + 20")

    seeds = [202612, 202677, 202699]
    arith_indist_lats, arith_ood_lats = [], []
    arith_indist_acc, arith_ood_acc = [], []
    mem10_lats, mem10_acc = [], []

    for sd in seeds:
        rng = random.Random(sd)
        # 100 In-Dist + 100 OOD (10x scale) per seed = 600 total
        ok_in, ok_ood = 0, 0
        for _ in range(100):
            a, b = rng.randint(1, 500), rng.randint(1, 500)
            op = rng.choice(["+", "-"])
            gold = str(a + b if op == "+" else a - b)
            ts = time.perf_counter()
            ans = rt.route_and_answer(f"{a} {op} {b}")["answer"]
            arith_indist_lats.append((time.perf_counter() - ts) * 1000.0)
            ok_in += int(ans == gold)
        arith_indist_acc.append(ok_in / 100.0)

        for _ in range(100):
            a, b = rng.randint(10000, 500000), rng.randint(10000, 500000)
            op = rng.choice(["+", "-"])
            gold = str(a + b if op == "+" else a - b)
            ts = time.perf_counter()
            ans = rt.route_and_answer(f"{a} {op} {b}")["answer"]
            arith_ood_lats.append((time.perf_counter() - ts) * 1000.0)
            ok_ood += int(ans == gold)
        arith_ood_acc.append(ok_ood / 100.0)

        # MEM-10: 38 per category (~152 per seed -> 456 total)
        suite = build_blind_suite(n_per_cat=38, seed=sd)
        preds = []
        for it in suite:
            ts = time.perf_counter()
            preds.append(rt.route_and_answer(it["user_msg"])["answer"])
            mem10_lats.append((time.perf_counter() - ts) * 1000.0)
        mem10_acc.append(score_predictions(suite, preds)["strict_exact"])

    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    total_queries = len(arith_indist_lats) + len(arith_ood_lats) + len(mem10_lats)

    report = {
        "repo_version": repo_ver,
        "runtime_version": "MorbLM_Runtime_v1.0",
        "backbone_version": "MorbLM_v0.4b_sft",
        "experiment": "Stage 17.2 — Benchmark v2 (1,050+ queries, 3 seeds, p99, CI, RAM)",
        "seeds": seeds,
        "total_queries": total_queries,
        "cold_start_ms": {"lazy_init": cold_lazy_ms, "full_backbone_and_sha256": cold_full_ms},
        "peak_rss_mb": peak_rss_mb,
        "arithmetic_indist": {**summarize(arith_indist_lats), "acc_mean": round(statistics.mean(arith_indist_acc), 4)},
        "arithmetic_ood_10x": {**summarize(arith_ood_lats), "acc_mean": round(statistics.mean(arith_ood_acc), 4)},
        "mem10_blind": {**summarize(mem10_lats), "acc_mean": round(statistics.mean(mem10_acc), 4)},
        "overall_verdict": "PASS" if (
            statistics.mean(arith_indist_acc) == 1.0
            and statistics.mean(arith_ood_acc) == 1.0
            and statistics.mean(mem10_acc) == 1.0
        ) else "FAIL",
        "wall_sec": round(time.time() - t0, 2),
    }

    out = ROOT / "reports/stage17_2_benchmark_v2.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "verdict": report["overall_verdict"],
        "total_queries": total_queries,
        "cold_start_ms": report["cold_start_ms"],
        "peak_rss_mb": peak_rss_mb,
        "arith_ood_p99_ms": report["arithmetic_ood_10x"]["p99_ms"],
        "mem10_p99_ms": report["mem10_blind"]["p99_ms"],
        "wall_sec": report["wall_sec"],
    }, indent=2))


if __name__ == "__main__":
    main()
