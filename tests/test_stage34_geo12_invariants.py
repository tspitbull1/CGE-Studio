"""Live quantization tests + report schema invariants for Stage 34 / GEO-12 (P2)."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp
import run_stage34_geo12_quantization_transfer as s34


def test_stage34_ternary_and_hadamard_live():
    rng = np.random.default_rng(42)
    x = rng.standard_normal((16, 64)).astype(np.float32)
    H = s34.hadamard_matrix(64)
    assert np.allclose(H @ H.T, np.eye(64), atol=1e-5)
    xt = s34.quantize_array(x, "Ternary")
    # Every row in Ternary has at most 3 unique values (-scale, 0, +scale)
    assert len(np.unique(np.round(xt[0], 5))) <= 3


def test_stage34_report_schema_and_regimes():
    rep_p = ROOT / "reports" / "quant" / "Stage34_GEO12_Quantization_Transfer.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert data["overall_verdict"] in fp.VALID_VERDICTS
    for mode in ("FP32", "BF16", "Q8", "Q4", "Q2", "Ternary", "Ternary_Rotated"):
        assert mode in data["regimes"]
        assert 0.0 <= data["regimes"][mode]["transfer_accuracy"] <= 1.0
