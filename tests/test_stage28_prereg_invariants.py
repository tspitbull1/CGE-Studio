"""Anti-self-confirming mathematical and pre-registration tests for Stage 28 (v1.26.0)."""

import json
import math
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import stage28_protocol as p28


def test_preregistration_manifest_and_hashes_present():
    assert p28.VERSION_PATH.exists()
    assert p28.PREREG_PATH.exists()
    data = json.loads(p28.PREREG_PATH.read_text(encoding="utf-8"))
    assert data["weights_frozen"] is True
    assert data["independent_stage_verdicts"] is True
    assert data["verdict_states"] == ["SUPPORTED", "INCONCLUSIVE", "FALSIFIED"]
    assert data["protocol_module_sha256"] == p28.sha256_file(ROOT / "scripts" / "stage28_protocol.py")
    assert len(data["base_commit_sha"]) == 40
    assert "GuppyLM_baseline.pt" in data["model_weight_hashes"]
    assert "MorbLM_v0.3c_sft.pt" in data["model_weight_hashes"]


def test_exact_geodesic_angle_and_antisymmetry():
    torch.manual_seed(7)
    v0 = p28.unit(torch.randn(24))
    n = torch.randn(24)
    for deg in (0, 45, 90, 135, 180):
        v_th = p28.exact_geodesic_rotation(v0, n, deg)
        assert abs(float(v_th.norm().item()) - 1.0) < 1e-5
        assert abs(float((v_th @ v0).item()) - math.cos(math.radians(deg))) < 1e-5
    v_180 = p28.exact_geodesic_rotation(v0, n, 180)
    assert torch.allclose(v_180, -v0, atol=1e-5)


def test_pc1_variant_a_orthogonal_and_variant_b_projection_matched():
    torch.manual_seed(19)
    k = 24
    u_pc1 = torch.zeros(k)
    u_pc1[0] = 1.0
    w0 = p28.unit(torch.randn(k))
    orig_proj = float((w0 @ u_pc1).item())
    n = torch.randn(k)

    # Variant A: strictly orthogonal to PC1 across ALL angles
    for deg in (0, 45, 90, 135, 180):
        w_a, w0_perp = p28.build_pc1_orthogonal_vector(w0, u_pc1, deg, n)
        assert abs(float((w_a @ u_pc1).item())) < 1e-5
        assert abs(float((w_a @ w0_perp).item()) - math.cos(math.radians(deg))) < 1e-5

    # Variant B: PC1 projection stays identically equal to orig_proj across ALL phi
    for phi in (0, 45, 90, 135, 180):
        w_b, c = p28.build_pc1_projection_matched_vector(w0, u_pc1, phi, n)
        assert abs(c - orig_proj) < 1e-5
        assert abs(float(w_b.norm().item()) - 1.0) < 1e-5
        assert abs(float((w_b @ u_pc1).item()) - orig_proj) < 1e-5


def test_holm_bonferroni_step_down():
    res = p28.holm_bonferroni([0.01, 0.04, 0.03], alpha=0.05)
    # Sorted: 0.01 (*3 = 0.03 <= 0.05), 0.03 (*2 = 0.06 > 0.05), 0.04 (*1 = 0.04 -> max(0.06, 0.04)=0.06)
    assert res["adjusted_p"] == [0.03, 0.06, 0.06]
    assert res["rejected"] == [True, False, False]


def test_verdict_classifier_blocks_inflation():
    clean_curves = [
        {0: 2.6, 45: 1.8, 90: 0.1, 135: -1.7, 180: -2.5},
        {0: 2.7, 45: 1.9, 90: -0.1, 135: -1.8, 180: -2.6},
        {0: 2.5, 45: 1.7, 90: 0.0, 135: -1.6, 180: -2.4},
    ]
    tight_null = [0.1 * ((i % 5) - 2) for i in range(60)]

    # 1) Clean signal must be SUPPORTED
    ok = p28.classify_geo11c_verdict(
        geom_antisym_cos=-1.0, calibration_failed_count=0, seed_curves=clean_curves,
        abs_delta0_mean=2.6, null_pc1_orth_90_abs=tight_null, null_shuffled_abs=tight_null,
        null_random_ortho_abs=tight_null, pc1_matched_flatness_ratio=0.10,
        distinct2_drop=0.02, neutral_nll_drift=0.05,
    )
    assert ok["verdict"] == "SUPPORTED"

    # 2) Same sign on 0 and 180 -> MUST be FALSIFIED
    bad_sign = [{0: 2.6, 45: 1.8, 90: 0.5, 135: 0.2, 180: 0.4}] * 3
    f1 = p28.classify_geo11c_verdict(
        geom_antisym_cos=-1.0, calibration_failed_count=0, seed_curves=bad_sign,
        abs_delta0_mean=2.6, null_pc1_orth_90_abs=tight_null, null_shuffled_abs=tight_null,
        null_random_ortho_abs=tight_null, pc1_matched_flatness_ratio=0.10,
        distinct2_drop=0.02, neutral_nll_drift=0.05,
    )
    assert f1["verdict"] == "FALSIFIED"

    # 3) Calibration failure -> CANNOT be SUPPORTED
    inc1 = p28.classify_geo11c_verdict(
        geom_antisym_cos=-1.0, calibration_failed_count=1, seed_curves=clean_curves,
        abs_delta0_mean=2.6, null_pc1_orth_90_abs=tight_null, null_shuffled_abs=tight_null,
        null_random_ortho_abs=tight_null, pc1_matched_flatness_ratio=0.10,
        distinct2_drop=0.02, neutral_nll_drift=0.05,
    )
    assert inc1["verdict"] == "INCONCLUSIVE"

    # 4) PC1 confounding (flat pc1_projection_matched curve) -> CANNOT be SUPPORTED
    inc2 = p28.classify_geo11c_verdict(
        geom_antisym_cos=-1.0, calibration_failed_count=0, seed_curves=clean_curves,
        abs_delta0_mean=2.6, null_pc1_orth_90_abs=tight_null, null_shuffled_abs=tight_null,
        null_random_ortho_abs=tight_null, pc1_matched_flatness_ratio=0.92,
        distinct2_drop=0.02, neutral_nll_drift=0.05,
    )
    assert inc2["verdict"] == "INCONCLUSIVE"


def test_mem11c_separates_system_and_verbalizer_and_detects_semantic_sub():
    assert p28.detect_semantic_substitution(
        "Значення OrionMQ.cache_mb дорівнює 64.",
        expected_entity="AtlasFS", expected_attr="cache_mb", expected_ts="2028-03-01T12:00:00",
        distractor_entities=["OrionMQ"], distractor_attrs=["retry_cap"], distractor_timestamps=[],
    ) is True

    # Model always fails, Validator catches & falls back -> SystemAccuracy=1.0, VerbalizerAccuracy=0.0
    recs = [
        {
            "slot_preserved": False,
            "verbalizer_correct_pre_validator": False,
            "semantic_substitution": False,
            "validator_blocked_bad": True,
            "had_bad_verbalizer": True,
            "used_fallback": True,
            "final_system_correct": True,
        }
        for _ in range(10)
    ]
    m = p28.compute_mem11c_metrics(recs)
    assert m["system_accuracy"] == 1.0
    assert m["verbalizer_accuracy"] == 0.0
    assert m["fallback_rate"] == 1.0
    assert m["validator_safety"] == 1.0
