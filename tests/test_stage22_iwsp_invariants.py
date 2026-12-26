"""Portable invariants for Stage 22 (iWSP Generalization & Compositional Arithmetic)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp
import run_stage22_iwsp_generalization as s22


def test_stage22_decimal_and_prose_guard_live():
    assert s22.iwsp_router_and_verifier("0.1 + 0.2") == (True, "0.3")
    assert s22.iwsp_router_and_verifier("(347 + 589) - 126") == (True, "810")
    assert s22.iwsp_router_and_verifier("1500 ms + 2.5 s -> s") == (True, "4 s")
    assert s22.iwsp_router_and_verifier("15% of 200") == (True, "30")
    assert s22.iwsp_router_and_verifier("Версія 2.0 вийшла у 2026 році.") == (False, "PASS_TO_LLM")


def test_stage22_report_schema_and_beats_float_baseline():
    rep_p = ROOT / "reports" / "iwsp" / "Stage22_iWSP_Compositional_Arithmetic.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["overall_verdict"] == "SUPPORTED"
    iwsp = data["systems"]["iwsp_router_verifier"]["summary_mean"]
    naive = data["systems"]["naive_float_baseline"]["summary_mean"]
    assert iwsp["overall_accuracy"] == 1.0
    assert iwsp["routing_accuracy"] == 1.0
    assert iwsp["overall_accuracy"] > naive["overall_accuracy"]
