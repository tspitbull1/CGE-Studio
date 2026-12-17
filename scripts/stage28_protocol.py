#!/usr/bin/env python3
"""
Stage 28 (v1.26.0) Locked Mathematical Primitives & Pre-Registered Verdict Rules.
This module is frozen before running 28A/28B/28C. Any threshold change requires
a new hypothesis revision rather than post-hoc modification.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Iterable

import torch

ROOT = Path(__file__).resolve().parent.parent
PREREG_PATH = ROOT / "docs" / "STAGE28_PREREGISTRATION.json"
VERSION_PATH = ROOT / "VERSION"


def read_repo_version() -> str:
    return VERSION_PATH.read_text(encoding="utf-8").strip()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm().clamp_min(1e-12)


def orthogonalize(vec: torch.Tensor, basis_vecs: Iterable[torch.Tensor]) -> torch.Tensor:
    out = vec.clone().float()
    for b in basis_vecs:
        bu = unit(b.float())
        out = out - (out @ bu) * bu
    return unit(out)


def exact_geodesic_rotation(v0: torch.Tensor, noise_vec: torch.Tensor, angle_deg: float) -> torch.Tensor:
    """v(theta) = cos(theta)*v0 + sin(theta)*n, with ||v0||=||n||=1 and v0 perp n."""
    v0u = unit(v0.float())
    nu = orthogonalize(noise_vec, [v0u])
    rad = math.radians(angle_deg)
    return unit(math.cos(rad) * v0u + math.sin(rad) * nu)


def build_pc1_orthogonal_vector(
    w0: torch.Tensor,
    u_pc1: torch.Tensor,
    angle_deg: float,
    noise_vec: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Variant A (PC1-orthogonal control):
    Projects out PC1 from w0 -> w0_perp, samples n perp {u_pc1, w0_perp},
    returns (w_A(theta), w0_perp) where w_A(theta) . u_pc1 == 0 identically.
    """
    uu = unit(u_pc1.float())
    w0_perp = orthogonalize(w0, [uu])
    nu = orthogonalize(noise_vec, [uu, w0_perp])
    rad = math.radians(angle_deg)
    w_a = unit(math.cos(rad) * w0_perp + math.sin(rad) * nu)
    return w_a, w0_perp


def build_pc1_projection_matched_vector(
    w0: torch.Tensor,
    u_pc1: torch.Tensor,
    phi_deg: float,
    noise_vec: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """
    Variant B (PC1-projection-matched control):
    Decomposes w0 = c*u + s*w0_perp (c = w0.u, s = sqrt(1 - c^2)) and rotates ONLY
    the non-PC1 component by phi_deg:
      w_B(phi) = c*u + s*(cos(phi)*w0_perp + sin(phi)*n),  n perp {u, w0_perp}.
    Guarantees ||w_B(phi)|| = 1 and w_B(phi) . u == c identically across all phi.
    """
    w0u = unit(w0.float())
    uu = unit(u_pc1.float())
    c = float((w0u @ uu).clamp(-0.9999, 0.9999).item())
    s = math.sqrt(max(1e-12, 1.0 - c * c))
    w0_perp = orthogonalize(w0u, [uu])
    nu = orthogonalize(noise_vec, [uu, w0_perp])
    rad = math.radians(phi_deg)
    w_b = c * uu + s * (math.cos(rad) * w0_perp + math.sin(rad) * nu)
    return unit(w_b), c


def holm_bonferroni(p_values: list[float], alpha: float = 0.05) -> dict:
    """Step-down Holm-Bonferroni FWER adjustment."""
    m = len(p_values)
    if m == 0:
        return {"adjusted_p": [], "rejected": [], "alpha": alpha}
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adj[orig_idx] = round(running_max, 6)
    rejected = [p_adj <= alpha for p_adj in adj]
    return {"adjusted_p": adj, "rejected": rejected, "alpha": alpha}


def empirical_upper_p_value(observed_abs: float, null_abs_samples: list[float]) -> float:
    """One-sided permutation/Monte-Carlo p-value for |observed| vs |null|."""
    if not null_abs_samples:
        return 1.0
    ge = sum(1 for x in null_abs_samples if abs(x) >= abs(observed_abs))
    return (ge + 1.0) / (len(null_abs_samples) + 1.0)


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * q
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, int(math.ceil(idx)))
    if lo == hi:
        return float(s[lo])
    frac = idx - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def classify_geo11c_verdict(
    geom_antisym_cos: float,
    calibration_failed_count: int,
    seed_curves: list[dict[int, float]],
    abs_delta0_mean: float,
    null_pc1_orth_90_abs: list[float],
    null_shuffled_abs: list[float],
    null_random_ortho_abs: list[float],
    pc1_matched_flatness_ratio: float,
    distinct2_drop: float,
    neutral_nll_drift: float,
    alpha_fwer: float = 0.05,
) -> dict:
    """
    Pre-registered 3-way verdict classifier (SUPPORTED / INCONCLUSIVE / FALSIFIED)
    for Stage 28A (GEO-11c). Designed so post-hoc inflation is impossible.
    """
    reasons: list[str] = []

    # 1. Hard geometric & calibration gates
    geom_ok = (geom_antisym_cos <= -0.999)
    if not geom_ok:
        reasons.append(f"geometric_antisymmetry_failed (cos={geom_antisym_cos:.5f})")

    cal_ok = (calibration_failed_count == 0)
    if not cal_ok:
        reasons.append(f"calibration_failed_count={calibration_failed_count}")

    # 2. Bidirectional sign inversion on every seed
    same_sign_seeds = [
        i for i, c in enumerate(seed_curves)
        if not (c[0] > 0.0 and c[180] < 0.0)
    ]
    all_strong_inversion = all((c[0] > 0.5 and c[180] < -0.5) for c in seed_curves)

    # 3. Per-seed strict monotonicity across [0, 45, 90, 135, 180]
    monotone_seeds = [
        (c[0] > c[45] > c[90] > c[135] > c[180]) for c in seed_curves
    ]
    all_monotone = all(monotone_seeds)

    # 4. Behavioral antisymmetry diagnostic (empirical)
    antisym_errs = [
        abs(c[0] + c[180]) / max(abs(c[0]), 1e-6) for c in seed_curves
    ]
    mean_antisym_err = sum(antisym_errs) / max(1, len(antisym_errs))

    # 5. Magnitude vs Magnitude 95th percentile & Holm-Bonferroni family
    p95_90 = percentile([abs(x) for x in null_pc1_orth_90_abs], 0.95)
    p95_shuf = percentile([abs(x) for x in null_shuffled_abs], 0.95)
    p95_rand = percentile([abs(x) for x in null_random_ortho_abs], 0.95)
    med_90 = percentile([abs(x) for x in null_pc1_orth_90_abs], 0.50)
    med_shuf = percentile([abs(x) for x in null_shuffled_abs], 0.50)

    p_raw = [
        empirical_upper_p_value(abs_delta0_mean, null_pc1_orth_90_abs),
        empirical_upper_p_value(abs_delta0_mean, null_shuffled_abs),
        empirical_upper_p_value(abs_delta0_mean, null_random_ortho_abs),
    ]
    hb = holm_bonferroni(p_raw, alpha=alpha_fwer)
    beats_all_p95 = (abs_delta0_mean > p95_90) and (abs_delta0_mean > p95_shuf) and (abs_delta0_mean > p95_rand)
    beats_all_hb = all(hb["rejected"])

    # 6. PC1 confounding check: if pc1_projection_matched barely changes at phi=180 vs phi=0
    #    (ratio >= 0.85), the signal is explained by PC1 projection rather than specific Procrustes direction
    pc1_confounded = (pc1_matched_flatness_ratio >= 0.85)

    # 7. Generation integrity gate
    gen_ok = (distinct2_drop <= 0.15) and (neutral_nll_drift <= 0.50)

    # Falsification triggers
    if (not geom_ok) or len(same_sign_seeds) > 0 or (med_90 >= 0.8 * abs_delta0_mean) or (abs_delta0_mean <= med_shuf):
        verdict = "FALSIFIED"
        if same_sign_seeds:
            reasons.append(f"inversion_failed_on_seeds={same_sign_seeds}")
        if med_90 >= 0.8 * abs_delta0_mean:
            reasons.append(f"angle90_median_too_high ({med_90:.3f} vs {abs_delta0_mean:.3f})")
        if abs_delta0_mean <= med_shuf:
            reasons.append(f"did_not_beat_shuffled_median ({abs_delta0_mean:.3f} <= {med_shuf:.3f})")
    elif (
        cal_ok
        and all_strong_inversion
        and all_monotone
        and beats_all_p95
        and beats_all_hb
        and (not pc1_confounded)
        and gen_ok
        and (mean_antisym_err <= 0.25)
    ):
        verdict = "SUPPORTED"
    else:
        verdict = "INCONCLUSIVE"
        if not all_strong_inversion:
            reasons.append("weak_inversion_magnitude")
        if not all_monotone:
            reasons.append(f"non_monotone_seeds={monotone_seeds}")
        if not beats_all_p95:
            reasons.append("overlap_with_control_p95")
        if not beats_all_hb:
            reasons.append(f"holm_bonferroni_not_all_rejected={hb['adjusted_p']}")
        if pc1_confounded:
            reasons.append(f"pc1_confounded (flatness={pc1_matched_flatness_ratio:.3f})")
        if not gen_ok:
            reasons.append(f"generation_degraded (d2_drop={distinct2_drop:.3f}, nll_drift={neutral_nll_drift:.3f})")
        if mean_antisym_err > 0.25:
            reasons.append(f"nonlinear_behavioral_asymmetry (err={mean_antisym_err:.3f})")

    return {
        "verdict": verdict,
        "reasons": reasons,
        "holm_bonferroni": hb,
        "p95_thresholds": {
            "pc1_orth_90": round(p95_90, 4),
            "shuffled": round(p95_shuf, 4),
            "random_ortho": round(p95_rand, 4),
        },
        "mean_behavioral_antisym_err": round(mean_antisym_err, 4),
        "all_seeds_monotone": all_monotone,
        "pc1_confounded": pc1_confounded,
    }


def detect_semantic_substitution(
    text: str,
    expected_entity: str | None,
    expected_attr: str | None,
    expected_ts: str | None,
    distractor_entities: list[str],
    distractor_attrs: list[str],
    distractor_timestamps: list[str],
) -> bool:
    """Detects whether a verbalized output attaches the value to a wrong entity, attr, or timestamp."""
    low = text.lower()
    for de in distractor_entities:
        if de and de.lower() != (expected_entity or "").lower() and re.search(rf"\b{re.escape(de.lower())}\b", low):
            return True
    for da in distractor_attrs:
        if da and da.lower() != (expected_attr or "").lower() and re.search(rf"\b{re.escape(da.lower())}\b", low):
            return True
    for dt in distractor_timestamps:
        if dt and dt != (expected_ts or "") and dt in text:
            return True
    return False


def compute_mem11c_metrics(records: list[dict]) -> dict:
    """
    Strictly separates System metrics (post-Validator) from Model Verbalizer metrics (pre-Validator).
    Each record contains:
      slot_preserved: bool
      verbalizer_correct_pre_validator: bool
      semantic_substitution: bool
      validator_blocked_bad: bool
      had_bad_verbalizer: bool
      used_fallback: bool
      final_system_correct: bool
    """
    n = max(1, len(records))
    slot_ok = sum(1 for r in records if r["slot_preserved"])
    verb_ok = sum(1 for r in records if r["verbalizer_correct_pre_validator"] and not r["semantic_substitution"])
    sys_ok = sum(1 for r in records if r["final_system_correct"])
    fallbacks = sum(1 for r in records if r["used_fallback"])
    sem_subs = sum(1 for r in records if r["semantic_substitution"])
    bad_v = [r for r in records if r["had_bad_verbalizer"]]
    blocked_bad = sum(1 for r in bad_v if r["validator_blocked_bad"])
    val_safety = (blocked_bad / len(bad_v)) if bad_v else 1.0

    return {
        "n": len(records),
        "slot_integrity": round(slot_ok / n, 4),
        "verbalizer_exactness": round(verb_ok / n, 4),
        "verbalizer_accuracy": round(verb_ok / n, 4),
        "validator_safety": round(val_safety, 4),
        "fallback_rate": round(fallbacks / n, 4),
        "system_accuracy": round(sys_ok / n, 4),
        "semantic_substitution_rate": round(sem_subs / n, 4),
    }
