"""Software/schema reproducibility invariants for Stage 27A (GEO-11b) & Stage 27B (MEM-11)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import run_stage27b_mem11_evidence_reader as mem11

R27A = ROOT / "reports" / "geo" / "Stage27A_GEO11b_BidirectionalTransfer.json"
R27B = ROOT / "reports" / "mem" / "Stage27B_MEM11_EvidenceConditionedReader.json"


def test_mem11_pipeline_adversarial_unit_cases():
    pipe = mem11.StructuredEvidencePipeline()
    # Resolved conflict: earlier conflict superseded by later update
    msg1 = (
        "Факти: Джерело A повідомляє AtlasFS.cache_mb = 16 о 2028-03-01T08:00:00; "
        "Джерело B повідомляє AtlasFS.cache_mb = 28 о 2028-03-01T08:00:00; "
        "AtlasFS.cache_mb змінився з 28 на 64 о 2028-03-01T16:00:00.\n"
        "Питання: Яке актуальне значення AtlasFS.cache_mb?"
    )
    assert pipe.run(msg1)["value"] == "64"

    # Corroborated sources at same timestamp -> NOT conflict
    msg2 = (
        "Факти: Джерело A повідомляє AtlasFS.cache_mb = 64 о 2028-03-01T12:00:00; "
        "Джерело B повідомляє AtlasFS.cache_mb = 64 о 2028-03-01T12:00:00.\n"
        "Питання: Яке актуальне значення AtlasFS.cache_mb?"
    )
    assert pipe.run(msg2)["value"] == "64"

    # Prefix trap -> strict key mismatch must abstain
    msg3 = "Факти: AtlasFS.cache_mb = 64 о 2028-03-01T12:00:00.\nПитання: Яке актуальне значення AtlasFS.cache_mb_max?"
    assert pipe.run(msg3)["value"] == "ABSTAIN: INSUFFICIENT_EVIDENCE"


def test_stage27a_and_27b_reports_schema():
    assert R27A.exists(), f"Missing {R27A}"
    assert R27B.exists(), f"Missing {R27B}"

    d27a = json.loads(R27A.read_text(encoding="utf-8"))
    assert d27a["repo_version"] == (Path(__file__).resolve().parent.parent / "VERSION").read_text(encoding="utf-8").strip()
    assert d27a["weights_modified"] is False
    assert d27a["seeds"] == [314, 2718, 9001]
    assert "MorbLM_v0.3c_sft -> Qwen2.5-0.5B-Instruct" in d27a["exp_ab_bidirectional_transfer"]
    for sw in ("pca_rank_sweep", "depth_sweep", "kl_budget_sweep", "donor_noise_sweep"):
        assert sw in d27a["exp_c_geometric_robustness"]

    d27b = json.loads(R27B.read_text(encoding="utf-8"))
    assert d27b["repo_version"] == (Path(__file__).resolve().parent.parent / "VERSION").read_text(encoding="utf-8").strip()
    assert d27b["weights_modified"] is False
    assert d27b["hypothesis_1_architecture_only"]["mem10_blind_360"]["n"] == 360
    assert d27b["hypothesis_1_architecture_only"]["mem11_hard_120"]["n"] == 120
    assert "GuppyLM_baseline" in d27b["hypothesis_2_model_verbalizer_faithfulness"]
