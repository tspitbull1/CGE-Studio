"""Live quantization & orthogonality tests (including 384 & 896) + report schema invariants for Stage 34 / GEO-12A."""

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
    # Verify strict orthogonality for padded power-of-2 sizes used by MorbLM (384->512) and Qwen (896->1024)
    for dim in (64, 384, 896):
        m = s34.next_pow2(dim)
        H = s34.hadamard_matrix_pow2(m)
        assert np.allclose(H @ H.T, np.eye(m, dtype=np.float32), atol=1e-4), f"Hadamard not orthogonal for dim={dim} (m={m})"
        x = rng.standard_normal((8, dim)).astype(np.float32)
        xr = s34.quantize_array(x, "Ternary_Rotated")
        assert xr.shape == x.shape

    # Verify Q2 uses 4 distinct quantization levels on wide data
    x_q2 = np.linspace(-3.0, 3.0, 64, dtype=np.float32).reshape(1, -1)
    q2 = s34.quantize_array(x_q2, "Q2")
    assert len(np.unique(np.round(q2[0], 4))) == 4


def test_stage34_report_schema_and_regimes():
    rep_p = ROOT / "reports" / "quant" / "Stage34_GEO12_Quantization_Transfer.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert data["quantization_scope"] == "hidden_representations_and_linear_organ_only_backbone_fp32"
    assert data["overall_verdict"] in fp.VALID_VERDICTS
    for mode in ("FP32", "BF16", "Q8", "Q4", "Q2", "Ternary", "Ternary_Rotated"):
        assert mode in data["regimes"]
        assert 0.0 <= data["regimes"][mode]["transfer_accuracy"] <= 1.0
