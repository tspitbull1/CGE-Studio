"""Software & schema invariants for FGL-10 (Single Blind Opening of HeldOutVault)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp


def test_fgl10_report_schema_and_go_no_go():
    rep_p = ROOT / "reports" / "fgl" / "FGL10_Blind_Vault_Validation.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert data["heldout_vault_opened_once"] is True
    assert data["overall_verdict"] in fp.VALID_VERDICTS
    assert len(data["stage_matrix_FGL00_to_FGL10"]) == 11
    assert "decision" in data["morblm_go_no_go"]
