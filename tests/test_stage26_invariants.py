"""Regression and schema invariants for Stage 26 (ASG-05 + GEO-11, HYP-GEO-UNIVERSAL-001)."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports" / "asg" / "Stage26_ASG05_GEO11_UniversalInvariants.json"


def test_stage26_report_schema_and_pre_registration():
    assert REPORT.exists(), f"Missing Stage 26 report: {REPORT}"
    data = json.loads(REPORT.read_text(encoding="utf-8"))

    assert data["repo_version"] == (Path(__file__).resolve().parent.parent / "VERSION").read_text(encoding="utf-8").strip()
    assert data["hypothesis"] == "HYP-GEO-UNIVERSAL-001"
    assert data["seeds"] == [42, 137, 2026]

    asg05 = data["asg05_local_to_global"]
    assert "GuppyLM_baseline" in asg05
    assert "MorbLM_v0.3c_sft" in asg05
    assert "Qwen2.5-0.5B-Instruct" in asg05

    for mname, entry in asg05.items():
        assert entry["verdict"] in ("SUPPORTED", "FALSIFIED_OR_INCONCLUSIVE")
        for ctrl in ("ctrl_marginal_quadratic", "ctrl_token_length_only", "ctrl_random_features", "ctrl_permutation"):
            assert ctrl in entry["summary"], f"Missing control {ctrl} for {mname}"

    geo11 = data["geo11_matched_kl_causal_transfer"]
    assert len(geo11) >= 3
    for pkey, entry in geo11.items():
        assert entry["verdict"] in ("SUPPORTED", "FALSIFIED_OR_INCONCLUSIVE")
        for method in (
            "target_oracle_matched_kl",
            "transferred_procrustes_matched_kl",
            "transferred_qp_matched_kl",
            "random_ortho_matched_kl",
            "shuffled_alignment_matched_kl",
        ):
            assert method in entry["summary"], f"Missing GEO-11 method {method} in {pkey}"
            assert entry["summary"][method]["achieved_kl_mean"] > 0.0
