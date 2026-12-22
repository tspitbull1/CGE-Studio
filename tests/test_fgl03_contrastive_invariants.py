"""Software & anti-leakage invariants for FGL-03 (Contrastive Feature Discovery)."""

import json
import sys
from pathlib import Path
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp
import run_fgl03_contrastive_features as fgl03


def test_binary_auroc_exact_and_no_sign_flip_leakage():
    y = torch.tensor([0, 0, 0, 1, 1, 1])
    assert abs(fgl03.binary_auroc(y, torch.tensor([0.1, 0.2, 0.3, 0.8, 0.9, 1.0])) - 1.0) < 1e-6
    # Inverted scores MUST return 0.0 (proves no post-hoc sign flipping on eval)
    assert abs(fgl03.binary_auroc(y, torch.tensor([1.0, 0.9, 0.8, 0.3, 0.2, 0.1])) - 0.0) < 1e-6
    assert abs(fgl03.binary_auroc(y, torch.ones(6)) - 0.5) < 1e-6


def test_fgl03_report_schema_and_registry():
    rep_p = ROOT / "reports" / "fgl" / "FGL03_Contrastive_Features.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert data["heldout_vault_sealed"] is True
    assert data["seeds"] == [42, 137, 2026]
    assert data["null_draws_total_per_family"] == 120
    assert data["overall_verdict"] in fp.VALID_VERDICTS
    assert set(data["best_per_family"].keys()) == set(fgl03.FAMILIES)
    for fam, entry in data["best_per_family"].items():
        assert entry["verdict"] in fp.VALID_VERDICTS
        assert "p_value_holm_bonferroni" in entry
        assert "mean_token_length_auroc" in entry
        assert len(entry["top_stable_features"]) >= 1
    if not fp.FGL_CACHE_DIR.exists():
        pytest.skip("External CGE_DATA cache not present in this environment")
    reg = fp.resolve_data_path(data["discovered_registry_path"])
    assert reg.is_file(), f"Missing discovered feature registry: {reg}"
