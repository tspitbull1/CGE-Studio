"""Portable invariants for Stage 21b (Structured Semantic Verifier for OOD Negation)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp
import run_stage21b_structured_semantic_verifier as s21b


def test_stage21b_verifier_live_edge_cases():
    assert s21b.verify_semantic_claim("Жоден сенсор не спростував твердження, що Оріон.порт залишається рівним 8080.")[0] == 1
    assert s21b.verify_semantic_claim("Значення порт справді стало 8080, однак це стосується Вега, а не Оріон.")[0] == 0
    assert s21b.verify_semantic_claim("Раніше Оріон.порт мав значення 8080, але після оновлення перестав йому відповідати.")[0] == 0
    assert s21b.verify_semantic_claim("Два незалежні логи суперечать один одному: Оріон.порт вказано як 8080 і водночас як 404.")[0] == 0


def test_stage21b_report_schema_and_beats_stage21_probe():
    rep_p = ROOT / "reports" / "semantic" / "Stage21b_Structured_Semantic_Verifier.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert data["overall_verdict"] == "SUPPORTED"
    sm = data["summary_mean"]
    assert sm["ood_accuracy"] >= 0.95
    assert sm["tpr"] >= 0.95 and sm["tnr"] >= 0.95
    assert data["delta_vs_stage21"] >= 0.25
