"""Software & schema invariants for FGL-08 (Matched-KL Feature Steering & LoReFT)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp


def test_fgl08_report_schema():
    rep_p = ROOT / "reports" / "fgl" / "FGL08_MatchedKL_Steering.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert data["heldout_vault_sealed"] is True
    assert data["overall_verdict"] in fp.VALID_VERDICTS
    for m in ("sae_sparse_steering", "loreft_low_rank", "dense_ref_orthogonal"):
        assert m in data["modes"]
        assert data["modes"][m]["verdict"] in fp.VALID_VERDICTS
        assert "calibration_failed_count" in data["modes"][m]["summary_mean"]
