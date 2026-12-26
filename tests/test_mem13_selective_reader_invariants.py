"""Schema & coverage-risk invariants for MEM-13 (P1)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp


def test_mem13_curve_schema_and_bounds():
    rep_p = ROOT / "reports" / "mem" / "MEM13_Selective_Reader_Coverage_Risk.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert "script_sha256" in data["provenance"]
    for mname in ("GuppyLM_baseline", "MorbLM_v0.3c_sft", "Qwen2.5-0.5B-Instruct"):
        curve = data["models"][mname]["curve"]
        assert len(curve) == 5
        for pt in curve:
            assert 0.0 <= pt["coverage"] <= 1.0
            assert 0.0 <= pt["selective_accuracy"] <= 1.0
            assert abs((pt["selective_accuracy"] + pt["risk"]) - 1.0) < 1e-3 or pt["coverage"] == 0.0
