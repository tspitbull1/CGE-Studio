"""Schema & metric-separation invariants for Stage 19 / MEM-12d (Reader Competence & Multi-hop)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp


def test_mem12d_report_schema_and_metric_separation():
    rep_p = ROOT / "reports" / "mem" / "MEM12d_Reader_Competence_MultiHop.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert data["overall_verdict"] == "SUPPORTED"
    for mname in ("GuppyLM_baseline", "MorbLM_v0.3c_sft", "Qwen2.5-0.5B-Instruct"):
        m = data["models"][mname]
        for cond in ("no_memory", "flat_bm25", "mem_graph_free", "mem_graph_verifier_locked"):
            assert cond in m
            sm = m[cond]["summary_mean"]
            assert "retrieval_accuracy" in sm and "reader_accuracy" in sm and "e2e_accuracy" in sm
        locked = m["mem_graph_verifier_locked"]["summary_mean"]
        assert locked["retrieval_accuracy"] == 1.0
        assert locked["e2e_accuracy"] == 1.0
        assert locked["per_category_e2e"]["MULTI_HOP"] == 1.0
