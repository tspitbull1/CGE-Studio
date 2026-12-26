"""Schema & transfer invariants for MEM-12c (Cross-Model Evidence Transfer)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp


def test_mem12c_report_schema_and_cross_model_transfer():
    rep_p = ROOT / "reports" / "mem" / "MEM12c_CrossModel_Evidence_Transfer.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert data["overall_verdict"] == "SUPPORTED"
    for mname in ("GuppyLM_baseline", "MorbLM_v0.3c_sft", "Qwen2.5-0.5B-Instruct"):
        locked = data["models"][mname]["verifier_slot_locked"]["summary_mean"]
        assert locked["exact_value_accuracy"] == 1.0
        assert locked["provenance_accuracy"] == 1.0
        assert locked["temporal_consistency"] == 1.0
        assert locked["contradiction_handling"] == 1.0
        assert locked["unsupported_claim_rate"] == 0.0
