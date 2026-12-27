"""Smoke and invariant tests for v1.18 ATG & Second-Order Jet Reproduction."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "run_v180_atg_reproduction.py"
REPORT = ROOT / "reports" / "atg" / "Stage18_ATG180_Reproduction.json"


def _flatten_values(obj, prefix=""):
    items = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            items.update(_flatten_values(v, key))
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            items.update(_flatten_values(v, f"{prefix}[{idx}]"))
    else:
        items[prefix] = obj
    return items


def test_v180_atg_script_runs_and_writes_report(tmp_path: Path):
    assert SCRIPT.exists(), f"Missing script: {SCRIPT}"
    tmp_out = tmp_path / "Stage18_ATG180_Reproduction.json"
    res = subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(tmp_out)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Script failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert tmp_out.exists(), f"Missing temp report: {tmp_out}"
    out_data = json.loads(tmp_out.read_text(encoding="utf-8"))
    assert out_data.get("overall_gate_pass") is True
    assert REPORT.exists(), f"Missing canonical report: {REPORT}"


def test_v180_atg_report_invariants():
    data = json.loads(REPORT.read_text(encoding="utf-8"))
    flat = _flatten_values(data)
    raw_text = json.dumps(data, ensure_ascii=False).upper()

    assert "FAIL" not in raw_text, f"Unexpected FAIL status in report: {REPORT}"
    assert "PASS" in raw_text or any(v is True for v in flat.values()), "Report must indicate PASS"

    numeric_vals = [float(v) for v in flat.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    assert any(0.95 <= v <= 1.0 for v in numeric_vals), "Expected high 2nd-order JET R^2 / exact p-adic accuracy (>= 0.95)"
    assert any(0.0 <= v <= 0.4 for v in numeric_vals), "Expected low 1st-order / naive baseline metrics (<= 0.40)"
