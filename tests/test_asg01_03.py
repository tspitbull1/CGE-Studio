"""Unit and report-invariant tests for ASG-01..03 (Arithmetic-Spectral Geometry)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_asg01_03_benchmark as asg

REPORT = ROOT / "reports" / "asg" / "Stage21_ASG01_03_Benchmark.json"


def test_padic_valuation_examples_and_order3():
    assert asg.padic_val(3, 3) == 1
    assert asg.padic_val(9, 3) == 2
    assert asg.padic_val(27, 3) == 3
    assert asg.padic_val(81, 3) == 4
    assert asg.padic_val(54, 3) == 3
    assert asg.padic_val(-54, 3) == 3
    assert asg.padic_val(10, 3) == 0
    assert asg.padic_val(0, 3) == 0
    assert asg.padic_val((2 ** 4) * (3 ** 3) * (5 ** 2), 3) == 3


def test_asg03_shared_input_beats_shuffled_live():
    res = asg.run_asg03_experiment(seed=42)
    shared = res["regime_2_shared_input"]
    shuffled = res["regime_3_shuffled_dependency"]

    assert shared["heldout_bal_acc"] >= 0.75
    assert shared["heldout_bal_acc"] > shuffled["heldout_bal_acc"]
    assert shared["heldout_auroc"] > shuffled["heldout_auroc"]


def test_stage21_report_invariants():
    assert REPORT.exists(), f"Missing Stage 21 report: {REPORT}"
    data = json.loads(REPORT.read_text(encoding="utf-8"))

    assert data.get("version") == "asg-0.1.0"
    a03 = data["asg03_shared_input_overlap"]
    assert a03["regime_2_shared_input"]["heldout_bal_acc"] > a03["regime_3_shuffled_dependency"]["heldout_bal_acc"]
    assert a03["regime_2_shared_input"]["heldout_auroc"] > a03["regime_3_shuffled_dependency"]["heldout_auroc"]

    sp = data["asg01b_real_spectral_multiplicity"]
    assert len(sp) >= 1
    for model_name, entry in sp.items():
        mt = entry["metrics"]
        spec_acc = mt["spectral_probe"]["heldout_bal_acc"]
        rand_acc = mt["random_control"]["heldout_bal_acc"]
        perm_acc = mt["permutation_control"]["heldout_bal_acc"]
        assert spec_acc - rand_acc >= 0.30, f"{model_name}: spectral probe did not beat random control by 0.30"
        assert spec_acc - perm_acc >= 0.30, f"{model_name}: spectral probe did not beat permutation control by 0.30"
