"""Live algorithmic no-leakage tests + report schema tests for Stage 29 (P0 Audit)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp
import run_stage29_mem_gold_leakage_audit as s29


def test_stage29_no_gold_leakage_live_algorithm():
    """Live algorithmic check: every task must include distractors + ABSTAIN (never [gold] alone)."""
    for seed in (42, 137, 2026):
        tasks = s29.build_non_leaky_tasks(seed=seed)
        assert len(tasks) == 10
        for t in tasks:
            cands = t["candidates"]
            assert len(cands) >= 2, f"Gold leakage in {t['cat']}: only {len(cands)} candidate(s)"
            assert t["gold"] in cands
            assert s29.ABSTAIN_STR in cands
            if t["cat"] in ("EXACT", "TEMPORAL"):
                assert len(cands) >= 4, "EXACT/TEMPORAL must include multiple distractor VALUE|SRC candidates"


def test_stage29_report_schema_and_provenance():
    rep_p = ROOT / "reports" / "mem" / "Stage29_MEM_Gold_Leakage_Audit.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert data["overall_verdict"] in fp.VALID_VERDICTS
    prov = data["provenance"]
    assert len(prov["script_sha256"]) == 64
    assert "reference_model" in prov and "candidate_model" in prov
    for mname in ("GuppyLM_baseline", "MorbLM_v0.3c_sft", "Qwen2.5-0.5B-Instruct"):
        m = data["models"][mname]
        assert m["oracle_ceiling"]["verdict"] == "ORACLE_CEILING_ONLY"
        assert "candidate_set_fsm" in m and "free_greedy" in m
