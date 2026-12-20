"""Software & schema invariants for FGL-06 (Cross-Layer Geometry & Quantization Survival)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp


def test_fgl06_report_schema():
    rep_p = ROOT / "reports" / "fgl" / "FGL06_Geometry_Quantization.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert data["heldout_vault_sealed"] is True
    assert data["overall_verdict"] in fp.VALID_VERDICTS
    cl = data["cross_layer_tracking"]
    for k in ("early_L2_to_mid_L4_cos_mean", "mid_L4_to_late_L5_cos_mean", "early_L2_to_late_L5_cos_mean"):
        assert k in cl
    qs = data["quantization_survival"]
    for q in ("Q8", "Q4", "Q2"):
        assert q in qs
        for m in ("geometric_feat_cosine", "behavioral_logit_diff_corr", "behavioral_sign_agreement"):
            assert m in qs[q]
