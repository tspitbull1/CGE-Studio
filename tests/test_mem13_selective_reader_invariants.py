"""Schema & coverage-risk invariants for MEM-13 (P1)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp


def test_mem13_curve_schema_and_bounds():
    rep_p = ROOT / "reports" / "mem" / "MEM13_Selective_Reader_Coverage_Risk.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert "script_sha256" in data["provenance"]
    for mname in ("GuppyLM_baseline", "MorbLM_v0.3c_sft", "Qwen2.5-0.5B-Instruct"):
        curve = data["models"][mname]["curve"]
        assert len(curve) == 5
        for pt in curve:
            assert 0.0 <= pt["coverage"] <= 1.0
            assert 0.0 <= pt["selective_accuracy"] <= 1.0
            assert abs((pt["selective_accuracy"] + pt["risk"]) - 1.0) < 1e-3 or pt["coverage"] == 0.0


def test_mem13_script_passes_abstain_bias():
    """Regression guard: MEM-13 must forward abstain_bias on every FSM generation call."""
    import ast

    src = (ROOT / "scripts" / "run_mem13_selective_reader.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else None)
            if name in ("generate_with_fsm_and_bias", "orig_fn"):
                calls.append(node)
    assert len(calls) >= 2, f"Expected >=2 FSM generation calls in MEM-13, found {len(calls)}"
    for call in calls:
        kw_names = {kw.arg for kw in call.keywords if kw.arg is not None}
        assert "abstain_bias" in kw_names, f"Missing abstain_bias kwarg at line {call.lineno}"
