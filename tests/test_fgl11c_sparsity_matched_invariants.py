"""Live JumpReLU L0 calibration test + report schema invariants for FGL-11c (P1)."""

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp
import run_fgl11c_sparsity_matched_sae as f11c


def test_fgl11c_jumprelu_l0_calibration_live():
    torch.manual_seed(42)
    pre = torch.relu(torch.randn(128, 512))
    theta = f11c.calibrate_jumprelu_threshold(pre, target_l0=24.0)
    l0 = float((pre > theta).float().sum(dim=-1).mean().item())
    assert l0 <= 32.0, f"Calibrated JumpReLU L0 exceeded budget: {l0}"


def test_fgl11c_report_schema_and_sparsity_match():
    rep_p = ROOT / "reports" / "fgl" / "FGL11c_Sparsity_Matched_SAE.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert data["overall_verdict"] in fp.VALID_VERDICTS
    for v in ("topk_baseline", "auxk_sae", "jumprelu_l0_matched"):
        r = data["variants"][v]
        assert r["mean_l0"] <= 32.0
        assert r["sparsity_matched"] is True
        assert 0.0 <= r["dead_ratio"] <= 1.0


def test_fgl11c_no_eval_threshold_leakage():
    """Regression guard: calibrate_jumprelu_threshold must never receive eval tensors (pre_ev/X_ev)."""
    import ast

    src = (ROOT / "scripts" / "run_fgl11c_sparsity_matched_sae.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else None)
            if name == "calibrate_jumprelu_threshold":
                calls.append(node)
                for arg in node.args + [kw.value for kw in node.keywords]:
                    if isinstance(arg, ast.Name):
                        assert arg.id not in ("pre_ev", "X_ev"), (
                            f"Eval threshold leakage at line {node.lineno}: {arg.id}"
                        )
    assert len(calls) >= 2
