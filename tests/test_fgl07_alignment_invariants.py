"""Software & schema invariants for FGL-07 (Cross-Model Feature Alignment)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp


def test_fgl07_report_schema():
    rep_p = ROOT / "reports" / "fgl" / "FGL07_CrossModel_Alignment.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert data["heldout_vault_sealed"] is True
    assert data["overall_verdict"] in fp.VALID_VERDICTS
    assert len(data["pairs"]) == 2
    for pkey, p in data["pairs"].items():
        assert p["verdict"] in fp.VALID_VERDICTS
        for k in ("mutual_max_corr", "shuffled_prompts_corr", "random_pairing_abs_corr"):
            assert k in p["summary_mean"]
    assert "operator_similarity_diagnostic" in data
