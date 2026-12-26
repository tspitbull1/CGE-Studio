"""Live ROME rank-1 & TTT tests + report schema invariants for CGE-UMB-02."""

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp
import run_cge_umb02_hard_ood_rome_ttt as umb02


def test_cge_umb02_rome_rank1_exact_key_update_live():
    W = torch.zeros((1, 16), dtype=torch.float32)
    k = torch.randn(16)
    v_star = torch.tensor([-3.5])
    W_new = umb02.apply_rome_rank1_edit(W, k, v_star)
    assert torch.allclose(W_new @ k, v_star, atol=1e-4)


def test_cge_umb02_report_schema_and_all_six_methods():
    rep_p = ROOT / "reports" / "benchmark" / "CGE_UMB02_Hard_OOD_ROME_TTT.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert data["overall_verdict"] in fp.VALID_VERDICTS
    for m in (
        "ia3_scaling",
        "lora_adapter",
        "activation_steering",
        "gor_organ",
        "rome_rank1_edit",
        "ttt_test_time_adapt",
    ):
        r = data["methods"][m]
        assert 0.0 <= r["ood_accuracy"] <= 1.0
        assert len(r["per_category_ood"]) == 6
