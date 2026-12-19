"""Invariant tests for v1.26.0 release: MEM-10, GEO-09, and GEO-10 quantization geometry."""

import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import run_geo10_quantization_geometry as geo10


def test_hadamard_basis_is_orthogonal():
    h = geo10.hadamard_matrix(64)
    ident = torch.eye(64)
    assert torch.allclose(h @ h.T, ident, atol=1e-5)


def test_rotated_ternary_reduces_outlier_weight_error():
    torch.manual_seed(0)
    w = torch.randn(32, 64) * 0.2
    w[:, 0] += 8.0  # Strong channel outlier
    w_t = geo10.quantize_weight_tensor(w, "Ternary")
    w_r = geo10.quantize_weight_tensor(w, "Ternary_Rotated")
    err_t = float(torch.linalg.norm(w_t - w).item())
    err_r = float(torch.linalg.norm(w_r - w).item())
    assert err_r < err_t, f"Expected rotated ternary error ({err_r}) < plain ternary ({err_t})"


def test_stage23_24_25_reports_exist_and_valid():
    for rel in (
        "reports/mem/Stage23_MEM10_BlindBenchmark.json",
        "reports/geo/Stage24_GEO09_CrossModelGeometry.json",
        "reports/geo/Stage25_GEO10_QuantizationGeometry.json",
    ):
        p = ROOT / rel
        assert p.exists(), f"Missing report: {rel}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert data.get("repo_version") == (Path(__file__).resolve().parent.parent / "VERSION").read_text(encoding="utf-8").strip()
