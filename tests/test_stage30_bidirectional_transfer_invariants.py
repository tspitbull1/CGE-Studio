"""Live algorithmic CCA check + report schema invariants for Stage 30 (P1)."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp
import run_stage30_bidirectional_causal_portability as s30


def test_stage30_cca_projection_shapes_live():
    rng = np.random.default_rng(42)
    X_s = rng.standard_normal((50, 16)).astype(np.float32)
    X_t = rng.standard_normal((50, 24)).astype(np.float32)
    A, B = s30.fit_cca_projection(X_s, X_t, k=8)
    assert A.shape == (16, 8) and B.shape == (24, 8)


def test_stage30_report_schema_and_bidirectional_controls():
    rep_p = ROOT / "reports" / "transfer" / "Stage30_Bidirectional_Causal_Portability.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert data["overall_verdict"] in fp.VALID_VERDICTS
    assert len(data["pairs"]) == 4
    assert "MorbLM_v0.3c_sft->Qwen2.5-0.5B-Instruct" in data["pairs"]
    assert "Qwen2.5-0.5B-Instruct->MorbLM_v0.3c_sft" in data["pairs"]
