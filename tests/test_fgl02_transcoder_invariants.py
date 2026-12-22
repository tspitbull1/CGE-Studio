"""Software & schema invariants for FGL-02 (Sparse MLP Transcoder on GuppyLM_baseline)."""

import json
import sys
from pathlib import Path
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp
import run_fgl02_transcoder_guppylm as fgl02


def test_topk_transcoder_sparsity_and_shapes():
    torch.manual_seed(1)
    x = torch.randn(16, 64)
    y = torch.randn(16, 64)
    tc = fgl02.TopKTranscoder(d_in=64, d_dict=128, d_out=64, k=8, x_mean=x.mean(dim=0), y_mean=y.mean(dim=0))
    tc.normalize_decoder()
    y_hat, z, _ = tc(x)
    assert y_hat.shape == y.shape
    assert int((z > 0).sum(dim=-1).max().item()) <= 8
    assert torch.allclose(tc.W_dec.norm(dim=-1), torch.ones(128), atol=1e-5)


def test_fgl02_report_schema_and_checkpoints():
    rep_p = ROOT / "reports" / "fgl" / "FGL02_Transcoder_GuppyLM.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert data["heldout_vault_sealed"] is True
    assert data["seeds"] == [42, 137, 2026]
    assert data["overall_verdict"] in fp.VALID_VERDICTS
    assert len(data["layers"]) == 2
    for ckey, entry in data["layers"].items():
        assert entry["verdict"] in fp.VALID_VERDICTS
        s = entry["summary_mean"]
        for req in ("val_r2", "linear_mlp_val_r2", "shuffled_io_val_r2", "logit_recovery", "linear_mlp_logit_recovery", "shuffled_io_logit_recovery"):
            assert req in s
    if not fp.FGL_CACHE_DIR.exists():
        pytest.skip("External CGE_DATA cache not present in this environment")
    for ckey in data["layers"]:
        ckpt = fp.resolve_data_path(data["saved_transcoder_checkpoints"][ckey]["path"])
        assert ckpt.is_file(), f"Missing saved transcoder checkpoint: {ckpt}"
