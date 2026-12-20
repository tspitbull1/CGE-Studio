"""Anti-inflation and integrity tests for Feature Geometry Lab (FGL-00)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp


def test_fgl00_locks_and_vault_disjointness():
    prereg = fp.verify_fgl_locks(allow_vault_open=False)
    assert prereg["weights_frozen"] is True
    assert prereg["seeds"] == [42, 137, 2026]
    assert prereg["heldout_vault"]["sealed_until_stage"] == "FGL-10"

    dev = json.loads(Path(prereg["dev_corpus"]["path"]).read_text(encoding="utf-8"))
    vault = json.loads(Path(prereg["heldout_vault"]["path"]).read_text(encoding="utf-8"))
    assert len(dev) == 480
    assert len(vault) == 240
    assert {x["text"] for x in dev}.isdisjoint({x["text"] for x in vault})
    assert {x["entity"] for x in dev}.isdisjoint({x["entity"] for x in vault})
    assert {x["attr"] for x in dev}.isdisjoint({x["attr"] for x in vault})


def test_fgl_gate_prevents_inflation():
    ctrls = [0.45, 0.50, 0.52, 0.55, 0.58]
    ok = fp.classify_fgl_gate(0.88, 0.85, ctrls, [True, True, True], side_effect_nll_drift=0.05)
    assert ok["verdict"] == "SUPPORTED"

    # Below control median -> FALSIFIED
    bad = fp.classify_fgl_gate(0.48, 0.85, ctrls, [True, True, True], side_effect_nll_drift=0.05)
    assert bad["verdict"] == "FALSIFIED"

    # Side effect too large -> CANNOT be SUPPORTED
    noisy = fp.classify_fgl_gate(0.88, 0.85, ctrls, [True, True, True], side_effect_nll_drift=0.60)
    assert noisy["verdict"] == "INCONCLUSIVE"

    # Calibration failed -> CANNOT be SUPPORTED
    cal = fp.classify_fgl_gate(0.88, 0.85, ctrls, [True, True, True], side_effect_nll_drift=0.05, calibration_failed_count=1)
    assert cal["verdict"] == "INCONCLUSIVE"


def test_fgl00_audit_report_consistent_with_version():
    rep_p = ROOT / "reports" / "fgl" / "FGL00_Prereg_Audit.json"
    assert rep_p.exists()
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
