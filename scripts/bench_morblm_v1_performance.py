#!/usr/bin/env python3
"""
MorbLM v1.0 Performance Comparison Benchmark (CPU-first)
Benchmarks latency (mean, p50, p95 ms), throughput (qps), accuracy, and footprint across:
  1. iWSP Fast Path (IWS-03 add/sub, 6 params)
  2. iWSP Hybrid (IWS-08 on blind MEM-10, 26 params)
  3. MorbLM v1.0 Backbone L5 + Stage 14.4 ABSTAIN Organ + Socket (1 forward pass)
  4. MorbLM v1.0 Backbone L5 + Stage 15b Contrastive View Adapter (pair comparison)
  5. Baseline MorbLM_v0.4b_sft autoregressive greedy generation (8 tokens)
"""

import json
import statistics
import sys
import time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml
from morblm_unified_cli import MorbLMv1Runtime
from scripts.run_mem10_blind_benchmark import build_blind_suite, score_predictions
from scripts.run_stage15_predictive_geometry import build_view_triplets


def summarize_latencies(lat_ms: list[float]) -> dict:
    s = sorted(lat_ms)
    mean_ms = statistics.mean(s)
    p50 = s[len(s) // 2]
    p95 = s[min(len(s) - 1, int(len(s) * 0.95))]
    return {
        "n": len(s),
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(p50, 3),
        "p95_ms": round(p95, 3),
        "qps": round(1000.0 / max(mean_ms, 1e-6), 1),
    }


def bench_greedy_gen(rt: MorbLMv1Runtime, prompts: list[str], max_new_tokens: int = 8) -> dict:
    rt._ensure_backbone()
    lats = []
    with torch.no_grad():
        for p in prompts:
            ids = rt.tok.encode(format_chatml(p)).ids[-rt.cfg.max_seq_len:]
            x = torch.tensor([ids], dtype=torch.long)
            t0 = time.perf_counter()
            for _ in range(max_new_tokens):
                out = rt.model(x[:, -rt.cfg.max_seq_len:])
                logits = out[0] if isinstance(out, tuple) else out
                nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                x = torch.cat([x, nxt], dim=1)
            lats.append((time.perf_counter() - t0) * 1000.0)
    return summarize_latencies(lats)


def main() -> None:
    t0 = time.time()
    rt = MorbLMv1Runtime(lazy_backbone=False)

    # Warmup
    _ = rt.route_and_answer("10 + 20")
    _ = rt.abstain_probability("Факт: тест.")

    # 1. iWSP Fast Path (IWS-03 arithmetic, N=200)
    arith_queries = [f"{100 + i} + {250 + i * 3}" for i in range(100)] + [f"{500 + i * 2} - {120 + i}" for i in range(100)]
    arith_expected = [str(350 + i * 4) for i in range(100)] + [str(380 + i) for i in range(100)]
    lats_arith, ok_arith = [], 0
    for q, exp in zip(arith_queries, arith_expected):
        ts = time.perf_counter()
        res = rt.route_and_answer(q)
        lats_arith.append((time.perf_counter() - ts) * 1000.0)
        if res["answer"] == exp:
            ok_arith += 1
    b_arith = {**summarize_latencies(lats_arith), "accuracy": round(ok_arith / len(arith_queries), 4), "footprint_kb": 0.024}

    # 2. iWSP Hybrid (IWS-08 on blind MEM-10, N=120)
    suite = build_blind_suite(n_per_cat=30, seed=202699)
    lats_mem10, preds = [], []
    for it in suite:
        ts = time.perf_counter()
        res = rt.route_and_answer(it["user_msg"], with_abstain_audit=False)
        lats_mem10.append((time.perf_counter() - ts) * 1000.0)
        preds.append(res["answer"])
    m_mem10 = score_predictions(suite, preds)
    b_mem10 = {**summarize_latencies(lats_mem10), "accuracy": m_mem10["strict_exact"], "footprint_kb": 0.104}

    # 3. MorbLM v1.0 Backbone L5 + Stage 14.4 ABSTAIN Organ + Socket (N=60)
    abstain_cats = {"insufficient_evidence", "contested_conflict"}
    sub_suite = suite[:60]
    lats_abs, ok_abs = [], 0
    for it in sub_suite:
        ts = time.perf_counter()
        prob = rt.abstain_probability(it["user_msg"])
        lats_abs.append((time.perf_counter() - ts) * 1000.0)
        pred_abs = prob >= 0.5
        gold_abs = it["category"] in abstain_cats
        if pred_abs == gold_abs:
            ok_abs += 1
    b_abs = {**summarize_latencies(lats_abs), "accuracy": round(ok_abs / len(sub_suite), 4), "footprint_kb": 693.8}

    # 4. MorbLM v1.0 Backbone L5 + Stage 15b Contrastive View Adapter (N=30 pairs)
    trips = build_view_triplets(n=15, seed=202699)
    lats_view, ok_view = [], 0
    for tr in trips:
        ts = time.perf_counter()
        r_g = rt.compare_views(tr["anchor"], tr["good"])
        lats_view.append((time.perf_counter() - ts) * 1000.0)
        if r_g["stage15b_adapter_cosine"] >= 0.5:
            ok_view += 1

        ts = time.perf_counter()
        r_b = rt.compare_views(tr["anchor"], tr["bad"])
        lats_view.append((time.perf_counter() - ts) * 1000.0)
        if r_b["stage15b_adapter_cosine"] < 0.5:
            ok_view += 1
    b_view = {**summarize_latencies(lats_view), "accuracy": round(ok_view / (len(trips) * 2), 4), "footprint_kb": 693.8}

    # 5. Baseline: MorbLM_v0.4b_sft autoregressive greedy generation (8 tokens, N=15)
    gen_prompts = [it["user_msg"] for it in suite[:15]]
    b_gen = {**bench_greedy_gen(rt, gen_prompts, max_new_tokens=8), "accuracy": 0.2278, "footprint_kb": 40422.0}

    speedups = {
        "iws03_vs_greedy_gen_x": round(b_gen["mean_ms"] / max(b_arith["mean_ms"], 1e-6), 1),
        "iws08_mem10_vs_greedy_gen_x": round(b_gen["mean_ms"] / max(b_mem10["mean_ms"], 1e-6), 1),
        "stage14_4_abstain_vs_greedy_gen_x": round(b_gen["mean_ms"] / max(b_abs["mean_ms"], 1e-6), 1),
        "stage15b_view_vs_greedy_gen_x": round(b_gen["mean_ms"] / max(b_view["mean_ms"], 1e-6), 1),
    }

    report = {
        "repo_version": "v1.26.0",
        "experiment": "MorbLM v1.0 Performance Comparison Benchmark (CPU-only)",
        "benchmarks": {
            "1_iws03_arithmetic_fast_path": b_arith,
            "2_iws08_mem10_hybrid": b_mem10,
            "3_stage14_4_abstain_organ": b_abs,
            "4_stage15b_view_adapter": b_view,
            "5_baseline_greedy_gen_8tok": b_gen,
        },
        "speedups_vs_8tok_generation": speedups,
        "wall_sec": round(time.time() - t0, 2),
    }

    out = Path("reports/morblm_v1_performance_benchmark.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n| Mode | Mean (ms) | p50 (ms) | p95 (ms) | QPS | Acc | Speedup vs Gen |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    rows = [
        ("iWSP IWS-03 (arith)", b_arith, speedups["iws03_vs_greedy_gen_x"]),
        ("iWSP IWS-08 (MEM-10)", b_mem10, speedups["iws08_mem10_vs_greedy_gen_x"]),
        ("Stage 14.4 ABSTAIN", b_abs, speedups["stage14_4_abstain_vs_greedy_gen_x"]),
        ("Stage 15b View Adapter", b_view, speedups["stage15b_view_vs_greedy_gen_x"]),
        ("Baseline Gen (8 tok)", b_gen, 1.0),
    ]
    for name, b, sp in rows:
        print(f"| {name:22s} | {b['mean_ms']:9.3f} | {b['p50_ms']:8.3f} | {b['p95_ms']:8.3f} | {b['qps']:7.1f} | {b['accuracy']*100:5.1f}% | {sp:6.1f}x |")
    print(f"\nSaved: {out} [{report['wall_sec']}s]")


if __name__ == "__main__":
    main()
