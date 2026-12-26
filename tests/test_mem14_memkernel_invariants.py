"""Live budget/conflict tests + report schema invariants for MEM-14 (P0)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp
import run_mem14_memkernel_benchmark as m14


def test_mem14_compact_store_live_conflict_and_budget():
    facts = [
        {"t": 1, "e": "E1", "a": "порт", "v": "80", "src": "SRC-A"},
        {"t": 2, "e": "E1", "a": "порт", "v": "443", "src": "SRC-B"},
        {"t": 2, "e": "E2", "a": "код", "v": "A", "src": "SRC-A"},
        {"t": 2, "e": "E2", "a": "код", "v": "B", "src": "SRC-B"},
    ]
    store = m14.MemKernelCompactStore(facts, budget_bytes=128 * 1024)
    assert store.total_bytes < 128 * 1024
    assert store.query("E1", "порт") == "443 | SRC-B"
    assert store.query("E2", "код") == "ABSTAIN"
    assert store.query("E9", "порт") == "ABSTAIN"


def test_mem14_report_schema_and_compression_advantage():
    rep_p = ROOT / "reports" / "mem" / "MEM14_MemKernel_vs_Graph_RAG.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["overall_verdict"] == "SUPPORTED"
    mk = data["systems"]["memkernel_128kb"]
    mg = data["systems"]["mem_graph"]
    rag = data["systems"]["flat_rag_bm25"]
    assert mk["overall_accuracy"] >= 0.99
    assert mk["total_bytes"] < mg["total_bytes"]
    assert mk["overall_accuracy"] > rag["overall_accuracy"] + 0.30
