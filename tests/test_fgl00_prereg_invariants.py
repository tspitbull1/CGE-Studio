"""Anti-inflation and integrity tests for Feature Geometry Lab (FGL-00)."""

import json
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp


def test_fgl00_locks_and_vault_disjointness():
    assert fp.FGL_PREREG_PATH.exists(), f"Missing {fp.FGL_PREREG_PATH}"
    prereg = json.loads(fp.FGL_PREREG_PATH.read_text(encoding="utf-8"))
    proto_sha = fp.sha256_file(ROOT / "scripts" / "fgl_protocol.py")
    assert proto_sha == prereg["fgl_protocol_sha256"], "scripts/fgl_protocol.py changed after FGL-00 lock!"
    assert prereg["weights_frozen"] is True
    assert prereg["seeds"] == [42, 137, 2026]
    assert prereg["heldout_vault"]["sealed_until_stage"] == "FGL-10"

    dev_p = fp.resolve_data_path(prereg["dev_corpus"]["path"])
    if not dev_p.is_file():
        pytest.skip("External CGE_DATA artifacts not present in this environment")

    prereg = fp.verify_fgl_locks(allow_vault_open=False)
    dev = json.loads(dev_p.read_text(encoding="utf-8"))
    vault = json.loads(fp.resolve_data_path(prereg["heldout_vault"]["path"]).read_text(encoding="utf-8"))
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
