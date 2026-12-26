"""Portable schema & control-dominance invariants for Stage 20 (Portable Organ Transfer 2.0)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp


def test_stage20_report_schema_and_controls():
    rep_p = ROOT / "reports" / "transfer" / "Stage20_Portable_Organ_Transfer2.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert data["seeds"] == [42, 137, 2026]
    assert data["overall_verdict"] in fp.VALID_VERDICTS
    assert len(data["pairs"]) == 4
    for pname, modes in data["pairs"].items():
        for m in ("A_direct", "B_procrustes", "C_shared_latent", "D_socket", "ctrl_random_proj", "ctrl_shuffled_anchors"):
            assert m in modes, f"Missing {m} in {pname}"
            for k in ("accuracy", "tpr", "fpr", "ece"):
                assert 0.0 <= modes[m][k] <= 1.0
