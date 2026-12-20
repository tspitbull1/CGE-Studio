"""Software & schema invariants for FGL-05 (Feature Ablation & Amplification)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp


def test_fgl05_report_schema_and_side_effects():
    rep_p = ROOT / "reports" / "fgl" / "FGL05_Ablation_Amplification.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert data["heldout_vault_sealed"] is True
    assert data["seeds"] == [42, 137, 2026]
    assert data["overall_verdict"] in fp.VALID_VERDICTS
    assert len(data["layers"]) == 2
    for lkey, entry in data["layers"].items():
        assert entry["verdict"] in fp.VALID_VERDICTS
        assert entry["necessity_gate"]["verdict"] in fp.VALID_VERDICTS
        assert entry["sufficiency_gate"]["verdict"] in fp.VALID_VERDICTS
        s = entry["summary_mean"]
        for req in ("necessity_ablate_effect", "necessity_rand_p95", "sufficiency_amplify_effect", "sufficiency_rand_p95", "max_neutral_nll_drift", "max_distinct2_drop"):
            assert req in s
