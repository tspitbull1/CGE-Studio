"""Independent Result Auditor invariants for Research Evidence Graph (Issue #96)."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_evidence_graph_sha256_and_negative_results_preserved():
    graph_p = ROOT / "reports" / "audit" / "Research_Evidence_Graph.json"
    assert graph_p.exists(), f"Missing {graph_p}"
    data = json.loads(graph_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["auditor_summary"]["status"] == "PASS"
    assert data["auditor_summary"]["errors"] == []

    # Re-verify every script and report SHA-256 on disk (zero tamper/drift)
    for h in data["hypothesis_registry"]:
        rp = ROOT / h["report"]
        sp = ROOT / h["script"]
        assert rp.exists() and _sha256(rp) == h["report_sha256"], f"Report hash mismatch: {h['report']}"
        assert sp.exists() and _sha256(sp) == h["script_sha256"], f"Script hash mismatch: {h['script']}"

    # Verify negative/inconclusive results are explicitly preserved (no verdict inflation)
    neg_ids = {n["id"] for n in data["negative_results_registry"]}
    assert {"H-FGL10", "H-FGL11", "H-ST21", "H-ST29", "H-MEM13", "H-ST32", "H-JEPA01", "H-UMB02"}.issubset(neg_ids)
