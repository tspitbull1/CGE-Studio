"""Live pruning mask test + report schema invariants for Stage 32 (P2)."""

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp
import run_stage32_functional_organ_compression as s32


def test_stage32_pruning_mask_exact_sparsity_live():
    w = torch.ones((1, 100), dtype=torch.float32)
    scores = torch.arange(1, 101, dtype=torch.float32).unsqueeze(0)
    w75 = s32.apply_pruning_mask(w, scores, 0.75)
    assert int((w75 == 0).sum().item()) == 75
    assert int((w75 != 0).sum().item()) == 25


def test_stage32_report_schema_and_provenance():
    rep_p = ROOT / "reports" / "compression" / "Stage32_Functional_Organ_Compression.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert data["overall_verdict"] in fp.VALID_VERDICTS
    for mname in ("MorbLM_v0.3c_sft", "Qwen2.5-0.5B-Instruct"):
        for method in ("activation_importance", "fisher_importance", "ctrl_random_pruning"):
            assert "75%" in data["models"][mname][method]
            assert "90%" in data["models"][mname][method]
