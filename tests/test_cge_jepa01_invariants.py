"""Live anti-collapse & OOD split tests + report schema invariants for CGE-JEPA-01."""

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp
import run_cge_jepa01_predictive_latent as jepa01


def test_cge_jepa01_ood_disjoint_and_collapse_loss_live():
    assert set(jepa01.TRAIN_ENTITIES).isdisjoint(set(jepa01.OOD_ENTITIES))
    assert set(jepa01.TRAIN_VALS).isdisjoint(set(jepa01.OOD_VALS))
    collapsed = torch.ones((32, 16), dtype=torch.float32)
    healthy = torch.randn((32, 16), dtype=torch.float32) * 1.5
    assert jepa01.variance_anti_collapse_loss(collapsed).item() > 0.9
    assert jepa01.variance_anti_collapse_loss(healthy).item() < 0.2


def test_cge_jepa01_report_schema_and_controls():
    rep_p = ROOT / "reports" / "jepa" / "CGE_JEPA01_Predictive_Latent_Geometry.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert data["overall_verdict"] in fp.VALID_VERDICTS
    for m in ("GuppyLM_baseline", "MorbLM_v0.3c_sft"):
        for ctrl in ("jepa_predictor", "linear_predictor", "persistence_baseline", "ctrl_random_predictor", "ctrl_shuffled_temporal"):
            assert ctrl in data["models"][m]
