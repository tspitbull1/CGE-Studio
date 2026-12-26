"""Schema & invariant tests for MEM-12b (ABSTAIN Calibration & Verifier-Decided Slot Lock)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp


def test_mem12b_report_schema_and_exact_slot_integrity():
    rep_p = ROOT / "reports" / "mem" / "MEM12b_AbstainCalibration_VerifierLock.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert data["seeds"] == [42, 137, 2026]
    assert data["overall_verdict"] in fp.VALID_VERDICTS
    for mname in ("GuppyLM_baseline", "MorbLM_v0.3c_sft", "Qwen2.5-0.5B-Instruct"):
        assert mname in data["models"]
        for mode in ("fsm_logit_bias_cal", "verifier_multi_slot", "verifier_exact_slot"):
            assert mode in data["models"][mname]
        exact = data["models"][mname]["verifier_exact_slot"]["summary_mean"]
        assert exact["verbalizer_accuracy_value"] == 1.0
        assert exact["slot_integrity"] == 1.0
        assert exact["semantic_substitution_rate"] == 0.0
