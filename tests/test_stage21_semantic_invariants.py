"""Portable schema invariants for Stage 21 (Semantic Generalization — Out-of-Template Negation)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp


def test_stage21_semantic_generalization_schema():
    rep_p = ROOT / "reports" / "semantic" / "Stage21_Semantic_Generalization.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert data["seeds"] == [42, 137, 2026]
    assert data["n_train"] == 240 and data["n_ood"] == 300
    assert data["overall_verdict"] in fp.VALID_VERDICTS
    for mname in ("GuppyLM_baseline", "MorbLM_v0.3c_sft", "Qwen2.5-0.5B-Instruct"):
        sm = data["models"][mname]["summary_mean"]
        assert 0.0 <= sm["ood_accuracy"] <= 1.0
        assert len(sm["per_category_accuracy"]) == 6
