"""Live naturalistic negation tests + report schema invariants for Stage 21c (P1)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp
import run_stage21c_naturalistic_negation as s21c


def test_stage21c_naturalistic_phrases_live():
    assert s21c.predict_verifier("Сервіс працює стабільно та відповідає на запити.") == 1
    assert s21c.predict_verifier("Цей вузол не є активним у поточному кластері.") == 0
    assert s21c.predict_verifier("Це твердження не підтверджено жодним джерелом.") == 0
    assert s21c.predict_verifier("Не можна сказати, що модель не має обмежень.") == 0
    assert s21c.predict_verifier("Because the model did not converge, training was halted.") == 0


def test_stage21c_report_schema_and_categories():
    rep_p = ROOT / "reports" / "semantic" / "Stage21c_Naturalistic_Negation_OOD.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert data["n_items"] == 48
    for cat in ("affirmation", "direct_negation", "epistemic_rejection", "double_negation", "causal_negation"):
        assert cat in data["per_category_accuracy"]
