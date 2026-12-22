#!/usr/bin/env python3
"""
Feature Geometry Lab (FGL) Frozen Protocol & Mathematical Primitives.
Locked at FGL-00 before running FGL-01..FGL-10.
Preserves all CGE Studio scientific safeguards:
  - Single source of truth VERSION
  - SHA-256 weight locks (GuppyLM_baseline immutable, MorbLM_v0.3c_sft frozen until FGL-10)
  - Strict HeldOutVault isolation (zero entity/prompt overlap with dev corpus)
  - 3-state verdict discipline (SUPPORTED / INCONCLUSIVE / FALSIFIED)
  - Holm-Bonferroni FWER control & anti-inflation checks
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent.parent
VERSION_PATH = ROOT / "VERSION"
FGL_PREREG_PATH = ROOT / "docs" / "FGL_PREREGISTRATION.json"
DEFAULT_CGE_DATA_DIR = Path(os.environ.get("CGE_DATA_DIR", str(Path.home() / "CGE_DATA"))).expanduser()
FGL_CACHE_DIR = DEFAULT_CGE_DATA_DIR / "fgl_cache"


def resolve_data_path(raw: str | Path) -> Path:
    s = str(raw)
    if s.startswith("~/CGE_DATA/"):
        return DEFAULT_CGE_DATA_DIR / s[len("~/CGE_DATA/"):]
    if s == "~/CGE_DATA":
        return DEFAULT_CGE_DATA_DIR
    return Path(s).expanduser()


def portable_data_path(path: str | Path) -> str:
    p = Path(path).expanduser().resolve()
    home = Path.home().resolve()
    try:
        rel = p.relative_to(home)
        return f"~/{rel.as_posix()}"
    except ValueError:
        return str(path)

FGL_SEEDS = [42, 137, 2026]
VALID_VERDICTS = ("SUPPORTED", "INCONCLUSIVE", "FALSIFIED")


def read_repo_version() -> str:
    return VERSION_PATH.read_text(encoding="utf-8").strip()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def holm_bonferroni(p_values: list[float], alpha: float = 0.05) -> dict:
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
    return {
        "adjusted_p": adj,
        "rejected": [p_adj <= alpha for p_adj in adj],
        "alpha": alpha,
    }


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(float(v) for v in values)
    idx = (len(s) - 1) * q
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, int(math.ceil(idx)))
    if lo == hi:
        return s[lo]
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def distinct_2(texts: Iterable[str]) -> float:
    total, uniq = 0, set()
    for t in texts:
        toks = t.lower().split()
        for a, b in zip(toks, toks[1:]):
            uniq.add((a, b))
            total += 1
    return round(len(uniq) / max(1, total), 4) if total > 0 else 0.0


def verify_fgl_locks(allow_vault_open: bool = False) -> dict:
    """Verifies frozen weights, protocol module SHA-256, and HeldOutVault integrity."""
    assert FGL_PREREG_PATH.exists(), f"Missing {FGL_PREREG_PATH}"
    prereg = json.loads(FGL_PREREG_PATH.read_text(encoding="utf-8"))
    proto_sha = sha256_file(ROOT / "scripts" / "fgl_protocol.py")
    assert proto_sha == prereg["fgl_protocol_sha256"], "scripts/fgl_protocol.py changed after FGL-00 lock!"

    for name, info in prereg["model_weight_hashes"].items():
        if "path" in info and "sha256" in info:
            p = resolve_data_path(info["path"])
            assert p.is_file(), f"Missing locked checkpoint: {p}"
            assert sha256_file(p) == info["sha256"], f"Locked weights modified for {name}!"

    vault_p = resolve_data_path(prereg["heldout_vault"]["path"])
    assert vault_p.is_file(), f"Missing HeldOutVault: {vault_p}"
    assert sha256_file(vault_p) == prereg["heldout_vault"]["sha256"], "HeldOutVault tampered!"
    if not allow_vault_open:
        assert prereg["heldout_vault"]["sealed_until_stage"] == "FGL-10"
    return prereg


def classify_fgl_gate(
    primary_metric_mean: float,
    min_threshold: float,
    control_values: list[float],
    seeds_pass_flags: list[bool],
    side_effect_nll_drift: float,
    max_nll_drift: float = 0.30,
    distinct2_drop: float = 0.0,
    max_distinct2_drop: float = 0.15,
    calibration_failed_count: int = 0,
) -> dict:
    """
    Generic anti-inflation 3-state verdict gate for FGL-01..FGL-10.
    Prevents SUPPORTED when controls overlap, calibration fails, or side effects degrade.
    """
    reasons: list[str] = []
    med_ctrl = percentile(control_values, 0.50) if control_values else 0.0
    p95_ctrl = percentile(control_values, 0.95) if control_values else 0.0

    if primary_metric_mean <= med_ctrl:
        reasons.append(f"did_not_beat_control_median ({primary_metric_mean:.4f} <= {med_ctrl:.4f})")
        return {
            "verdict": "FALSIFIED",
            "reasons": reasons,
            "control_median": round(med_ctrl, 4),
            "control_p95": round(p95_ctrl, 4),
        }

    ok_thresh = primary_metric_mean >= min_threshold
    ok_p95 = primary_metric_mean > p95_ctrl
    ok_seeds = bool(seeds_pass_flags) and all(seeds_pass_flags)
    ok_side = (side_effect_nll_drift <= max_nll_drift) and (distinct2_drop <= max_distinct2_drop)
    ok_cal = (calibration_failed_count == 0)

    if ok_thresh and ok_p95 and ok_seeds and ok_side and ok_cal:
        verdict = "SUPPORTED"
    else:
        verdict = "INCONCLUSIVE"
        if not ok_thresh:
            reasons.append(f"below_threshold ({primary_metric_mean:.4f} < {min_threshold:.4f})")
        if not ok_p95:
            reasons.append(f"overlap_with_control_p95 ({primary_metric_mean:.4f} <= {p95_ctrl:.4f})")
        if not ok_seeds:
            reasons.append(f"not_all_seeds_passed ({seeds_pass_flags})")
        if not ok_side:
            reasons.append(f"side_effect_exceeded (nll={side_effect_nll_drift:.3f}, d2_drop={distinct2_drop:.3f})")
        if not ok_cal:
            reasons.append(f"calibration_failed_count={calibration_failed_count}")

    return {
        "verdict": verdict,
        "reasons": reasons,
        "control_median": round(med_ctrl, 4),
        "control_p95": round(p95_ctrl, 4),
    }
