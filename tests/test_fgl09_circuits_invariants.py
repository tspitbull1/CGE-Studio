"""Software & schema invariants for FGL-09 (Feature Composition & Minimal Circuits)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp


def test_fgl09_report_schema():
    rep_p = ROOT / "reports" / "fgl" / "FGL09_Composition_Circuits.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert data["heldout_vault_sealed"] is True
    assert data["overall_verdict"] in fp.VALID_VERDICTS
    assert data["minimal_circuit_k_80pct"] in (1, 2, 4, 8)
    s = data["summary_mean"]
    for k in ("triple_joint_effect", "triple_additive_sum", "rand_triple_p95", "circuit_curve"):
        assert k in s
