"""Portable schema invariants for FGL-11b (Full-Cache AuxK & JumpReLU SAE)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp


def test_fgl11b_report_schema_and_full_cache_coverage():
    rep_p = ROOT / "reports" / "fgl" / "FGL11b_FullCache_SAE.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert data["n_tokens"] >= 5000
    assert data["seeds"] == [42, 137, 2026]
    assert data["overall_verdict"] in fp.VALID_VERDICTS
    for mode in ("auxk_full", "jumprelu"):
        sm = data["variants"][mode]["summary_mean"]
        assert 0.0 <= sm["dead_ratio"] <= 1.0
        assert sm["kl_div"] >= 0.0
