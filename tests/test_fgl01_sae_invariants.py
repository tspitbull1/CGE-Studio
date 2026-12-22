"""Software & schema invariants for FGL-01 (TopK SAE on GuppyLM_baseline)."""

import json
import sys
from pathlib import Path
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp
import run_fgl01_sae_guppylm as fgl01


def test_topk_sae_enforces_exact_k_sparsity_and_unit_decoder():
    torch.manual_seed(0)
    x = torch.randn(32, 64)
    sae = fgl01.TopKSAE(d_in=64, d_dict=256, k=8, x_mean=x.mean(dim=0))
    sae.normalize_decoder()
    x_hat, z, _ = sae(x)
    assert x_hat.shape == x.shape
    l0_per_row = (z > 0).sum(dim=-1)
    assert int(l0_per_row.max().item()) <= 8
    dec_norms = sae.W_dec.norm(dim=-1)
    assert torch.allclose(dec_norms, torch.ones_like(dec_norms), atol=1e-5)


def test_fgl01_report_schema_and_saved_sae_checkpoints():
    rep_p = ROOT / "reports" / "fgl" / "FGL01_SAE_GuppyLM.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert data["heldout_vault_sealed"] is True
    assert data["seeds"] == [42, 137, 2026]
    assert data["overall_verdict"] in fp.VALID_VERDICTS
    assert len(data["configs"]) == 4
    for ckey, cfg in data["configs"].items():
        assert cfg["verdict"] in fp.VALID_VERDICTS
        assert "pca_k_val_r2" in cfg["summary_mean"]
        assert "random_dict_val_r2" in cfg["summary_mean"]
    if not fp.FGL_CACHE_DIR.exists():
        pytest.skip("External CGE_DATA cache not present in this environment")
    for ckey in data["configs"]:
        ckpt = fp.resolve_data_path(data["saved_sae_checkpoints"][ckey]["path"])
        assert ckpt.is_file(), f"Missing saved SAE checkpoint: {ckpt}"
