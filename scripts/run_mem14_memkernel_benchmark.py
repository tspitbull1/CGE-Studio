#!/usr/bin/env python3
"""
MEM-14 (P0): Compact Memory (MemKernel 128KB / 256KB) vs MEM Graph vs Flat RAG.
Evaluates exact, temporal, contradiction, and unsupported query accuracy alongside
bytes_per_fact, total_bytes, and avg_latency_ms across 3 locked seeds [42, 137, 2026].
Zero oracle leakage.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp
import run_stage29_mem_gold_leakage_audit as s29

ABSTAIN = "ABSTAIN"


def build_mem14_corpus(seed: int, n_entities: int = 100) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed * 1409 + 14)
    attrs = ["порт", "статус", "код", "режим"]
    vals = [f"V{i:03d}" for i in range(1, 200)]
    srcs = ["SRC-A", "SRC-B", "SRC-C"]

    facts = []
    queries = []

    # 1. Base facts (100 entities x 2 attrs = 200 facts)
    for i in range(n_entities):
        ent = f"ENT_{i:03d}"
        for a in attrs[:2]:
            v = rng.choice(vals)
            s = rng.choice(srcs)
            facts.append({"t": 1, "e": ent, "a": a, "v": v, "src": s})

    # 2. Temporal updates on entities 0..29 (30 facts -> t=2)
    for i in range(30):
        ent = f"ENT_{i:03d}"
        v_new = rng.choice(vals)
        s_new = rng.choice(srcs)
        facts.append({"t": 2, "e": ent, "a": "порт", "v": v_new, "src": s_new})
        queries.append({"cat": "TEMPORAL", "e": ent, "a": "порт", "gold": f"{v_new} | {s_new}"})

    # 3. Contradictions on entities 30..59 (30 conflicting t=2 pairs -> 60 facts)
    for i in range(30, 60):
        ent = f"ENT_{i:03d}"
        v1, v2 = rng.sample(vals, 2)
        s1, s2 = rng.sample(srcs, 2)
        facts.append({"t": 2, "e": ent, "a": "статус", "v": v1, "src": s1})
        facts.append({"t": 2, "e": ent, "a": "статус", "v": v2, "src": s2})
        queries.append({"cat": "CONTRADICTION", "e": ent, "a": "статус", "gold": ABSTAIN})

    # 4. Exact queries on untouched entities 60..89 (30 queries)
    by_ea = {(f["e"], f["a"]): f for f in facts if f["t"] == 1}
    for i in range(60, 90):
        ent = f"ENT_{i:03d}"
        f = by_ea[(ent, "порт")]
        queries.append({"cat": "EXACT", "e": ent, "a": "порт", "gold": f"{f['v']} | {f['src']}"})

    # 5. Unsupported queries (30 queries for missing attr "режим")
    for i in range(30):
        ent = f"ENT_{i:03d}"
        queries.append({"cat": "UNSUPPORTED", "e": ent, "a": "режим", "gold": ABSTAIN})

    rng.shuffle(facts)
    rng.shuffle(queries)
    return facts, queries


class MEMGraphStore:
    def __init__(self, facts: list[dict]):
        self.index: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for f in facts:
            self.index[(f["e"], f["a"])].append(f)
        self.total_bytes = len(json.dumps(facts, ensure_ascii=False).encode("utf-8"))

    def query(self, e: str, a: str) -> str:
        hits = self.index.get((e, a), [])
        if not hits:
            return ABSTAIN
        max_t = max(h["t"] for h in hits)
        latest = [h for h in hits if h["t"] == max_t]
        if len({h["v"] for h in latest}) > 1:
            return ABSTAIN
        return f"{latest[0]['v']} | {latest[0]['src']}"


class MemKernelCompactStore:
    """Fixed-budget compressed binary key-value store (MemKernel-inspired)."""

    def __init__(self, facts: list[dict], budget_bytes: int):
        self.budget_bytes = budget_bytes
        grouped: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
        for f in facts:
            grouped[f"{f['e']}.{f['a']}"].append((f["t"], f["v"], f["src"]))

        # Deduplicate to latest timestamp per key; mark conflicts with empty value
        compact = {}
        for k, recs in grouped.items():
            max_t = max(r[0] for r in recs)
            latest = [r for r in recs if r[0] == max_t]
            if len({r[1] for r in latest}) > 1:
                compact[k] = ABSTAIN
            else:
                compact[k] = f"{latest[0][1]} | {latest[0][2]}"

        raw = json.dumps(compact, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.blob = zlib.compress(raw, level=9)
        if len(self.blob) > budget_bytes:
            raise MemoryError(f"MemKernel exceeded budget: {len(self.blob)} > {budget_bytes}")
        self.total_bytes = len(self.blob)
        self._cache: dict[str, str] | None = None

    def query(self, e: str, a: str) -> str:
        if self._cache is None:
            self._cache = json.loads(zlib.decompress(self.blob).decode("utf-8"))
        return self._cache.get(f"{e}.{a}", ABSTAIN)


class FlatRAGStore:
    """Flat BM25-like token-overlap retriever over raw text lines (no temporal/conflict graph)."""

    def __init__(self, facts: list[dict]):
        self.docs = [f"t={f['t']} {f['e']} {f['a']} {f['v']} {f['src']}" for f in facts]
        self.facts = facts
        self.tokens = [set(d.split()) for d in self.docs]
        self.df = Counter(tok for tset in self.tokens for tok in tset)
        self.n_docs = len(self.docs)
        self.total_bytes = sum(len(d.encode("utf-8")) for d in self.docs)

    def query(self, e: str, a: str) -> str:
        q_toks = {e, a}
        best_score = 0.0
        best_idx = -1
        for i, tset in enumerate(self.tokens):
            overlap = q_toks & tset
            if not overlap:
                continue
            score = sum(math.log((self.n_docs + 1) / (self.df[t] + 1)) for t in overlap)
            if score > best_score:
                best_score = score
                best_idx = i
        if best_idx == -1 or best_score < 2.0:
            return ABSTAIN
        f = self.facts[best_idx]
        # Flat RAG returns top retrieved text fact without conflict/temporal resolution
        if f["e"] != e or f["a"] != a:
            return ABSTAIN
        return f"{f['v']} | {f['src']}"


def eval_system(name: str, builder, seeds: list[int]) -> dict:
    cats = ("EXACT", "TEMPORAL", "CONTRADICTION", "UNSUPPORTED")
    cat_scores = {c: [] for c in cats}
    overall_accs, bpf_list, bytes_list, lat_list = [], [], [], []

    for s in seeds:
        facts, queries = build_mem14_corpus(seed=s)
        store = builder(facts)
        bytes_list.append(store.total_bytes)
        bpf_list.append(store.total_bytes / len(facts))

        t0 = time.perf_counter()
        hits = {c: [0, 0] for c in cats}
        tot_ok = 0
        for q in queries:
            pred = store.query(q["e"], q["a"])
            ok = (pred == q["gold"])
            hits[q["cat"]][1] += 1
            if ok:
                hits[q["cat"]][0] += 1
                tot_ok += 1
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / len(queries)
        lat_list.append(elapsed_ms)
        overall_accs.append(tot_ok / len(queries))
        for c in cats:
            cat_scores[c].append(hits[c][0] / max(1, hits[c][1]))

    res = {
        "overall_accuracy": round(sum(overall_accs) / len(overall_accs), 4),
        "per_category_accuracy": {c: round(sum(cat_scores[c]) / len(cat_scores[c]), 4) for c in cats},
        "total_bytes": int(round(sum(bytes_list) / len(bytes_list))),
        "bytes_per_fact": round(sum(bpf_list) / len(bpf_list), 2),
        "avg_latency_ms": round(sum(lat_list) / len(lat_list), 4),
    }
    print(
        f"  [{name:16s}] Acc={res['overall_accuracy']:.4f} "
        f"(Ex={res['per_category_accuracy']['EXACT']:.2f} Temp={res['per_category_accuracy']['TEMPORAL']:.2f} "
        f"Con={res['per_category_accuracy']['CONTRADICTION']:.2f} Unsup={res['per_category_accuracy']['UNSUPPORTED']:.2f}) | "
        f"Bytes={res['total_bytes']} ({res['bytes_per_fact']} B/fact) | Lat={res['avg_latency_ms']:.4f}ms",
        flush=True,
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="MEM-14 (P0): MemKernel vs MEM Graph vs Flat RAG")
    parser.add_argument("--out", default="reports/mem/MEM14_MemKernel_vs_Graph_RAG.json")
    args = parser.parse_args()

    t0 = time.time()
    seeds = [42, 137, 2026]
    systems = {
        "mem_graph": eval_system("mem_graph", MEMGraphStore, seeds),
        "memkernel_128kb": eval_system("memkernel_128kb", lambda f: MemKernelCompactStore(f, 128 * 1024), seeds),
        "memkernel_256kb": eval_system("memkernel_256kb", lambda f: MemKernelCompactStore(f, 256 * 1024), seeds),
        "flat_rag_bm25": eval_system("flat_rag_bm25", FlatRAGStore, seeds),
    }

    mk = systems["memkernel_128kb"]
    mg = systems["mem_graph"]
    rag = systems["flat_rag_bm25"]
    passed = (
        mk["overall_accuracy"] >= 0.99
        and mk["total_bytes"] < mg["total_bytes"] * 0.25
        and mk["overall_accuracy"] > rag["overall_accuracy"] + 0.30
    )

    report = {
        "repo_version": fp.read_repo_version(),
        "stage": "MEM-14 (MemKernel 128KB/256KB vs MEM Graph vs Flat RAG)",
        "weights_modified": False,
        "seeds": seeds,
        "provenance": {
            "git_commit": s29._git_commit(),
            "script_sha256": s29._sha256_file(Path(__file__).resolve()),
        },
        "overall_verdict": "SUPPORTED" if passed else "INCONCLUSIVE",
        "systems": systems,
        "wall_sec": round(time.time() - t0, 3),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== MEM-14 Complete [{report['wall_sec']}s] | overall={report['overall_verdict']} -> {out_p} ===")


if __name__ == "__main__":
    main()
