"""Unit & schema invariants for MEM-12 (Slot-Locked Verbalizer Benchmark)."""

import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp
import run_mem12_slot_locked_verbalizer as mem12


def test_prefix_trie_fsm_blocks_all_invalid_tokens():
    fsm = mem12.PrefixTrieFSM([[10, 20], [30]], eos_id=99)
    logits = torch.zeros(100)
    logits[5] = 100.0  # Invalid hallucination token with huge logit
    logits[10] = 2.0
    logits[30] = 1.0
    masked = fsm.mask_logits(logits, prefix=[])
    assert int(masked.argmax().item()) == 10
    assert torch.isneginf(masked[5])
    # Step 2 after token 10: only token 20 is allowed
    masked2 = fsm.mask_logits(logits, prefix=[10])
    assert int(masked2.argmax().item()) == 20
    # Step 3 after [10, 20]: only EOS (99) is allowed
    masked3 = fsm.mask_logits(logits, prefix=[10, 20])
    assert int(masked3.argmax().item()) == 99


def test_mem12_report_schema_and_slot_integrity():
    rep_p = ROOT / "reports" / "mem" / "MEM12_SlotLocked_Verbalizer.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert data["seeds"] == [42, 137, 2026]
    assert data["overall_verdict"] in fp.VALID_VERDICTS
    for mname in ("GuppyLM_baseline", "MorbLM_v0.3c_sft", "Qwen2.5-0.5B-Instruct"):
        assert mname in data["models"]
        fsm_m = data["models"][mname]["fsm_slot_locked"]["summary_mean"]
        assert fsm_m["slot_integrity"] == 1.0
        assert fsm_m["semantic_substitution_rate"] == 0.0
