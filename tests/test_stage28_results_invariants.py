"""Schema & reproducibility tests for Stage 28A, 28B, and 28C outputs (software verification only)."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_VER = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
VALID_VERDICTS = ("SUPPORTED", "INCONCLUSIVE", "FALSIFIED")


def test_stage28a_geo11c_report_invariants():
    p = ROOT / "reports" / "geo" / "Stage28A_GEO11c_Specificity.json"
    assert p.exists(), f"Missing {p}"
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["repo_version"] == EXPECTED_VER
    assert d["weights_modified"] is False
    assert d["seeds"] == [314, 2718, 9001]
    assert d["draws_per_seed"] == 20
    for pkey, pr in d["pairs"].items():
        assert pr["verdict"] in VALID_VERDICTS
        assert pr["geom_antisym_cos_max"] <= -0.999
        assert "pc1_orth_90_n60" in pr["null_summaries_abs_delta_m"]
        assert "out_of_subspace_90_n60" in pr["null_summaries_abs_delta_m"]
        assert len(pr["telemetry_draws"]) >= 180


def test_stage28b_mem11c_report_invariants():
    p = ROOT / "reports" / "mem" / "Stage28B_MEM11c_SlotLocked.json"
    assert p.exists(), f"Missing {p}"
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["repo_version"] == EXPECTED_VER
    assert d["weights_modified"] is False
    assert d["architecture_h1_nl_240"]["upgraded_v126_nl_pipeline"]["n"] == 240
    h2 = d["verbalizer_h2_stratified_random_96"]
    assert h2["n"] == 96
    for m, r in h2["models"].items():
        assert r["model_verbalizer_verdict"] in VALID_VERDICTS
        for key in ("verbalizer_accuracy", "system_accuracy", "slot_integrity", "validator_safety", "fallback_rate", "semantic_substitution_rate"):
            assert key in r, f"Missing {key} for {m}"


def test_stage28c_psr01_report_invariants():
    p = ROOT / "reports" / "geo" / "Stage28C_PSR01_SelfRefinement.json"
    assert p.exists(), f"Missing {p}"
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["repo_version"] == EXPECTED_VER
    assert d["weights_modified"] is False
    for m, r in d["psr_a_intra_model"].items():
        assert r["verdict"] in VALID_VERDICTS
        assert len(r["tiers"]) == 3
    for pkey, r in d["psr_b_cross_model_calibration_aligned"].items():
        assert r["verdict"] in VALID_VERDICTS
        assert "baseline_1_unaligned_direct" in r
        assert "baseline_2_aligned_without_psr" in r
