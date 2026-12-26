"""Portable invariants for Stage 24 (Organ Communication Protocol 16B-128B vs Random 32B)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp


def test_stage24_protocol_schema_and_beats_random_control():
    rep_p = ROOT / "reports" / "transfer" / "Stage24_Organ_Communication_Protocol.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["overall_verdict"] == "SUPPORTED"
    for name in ("packet_16B", "packet_32B", "packet_64B", "packet_128B", "ctrl_random_32B"):
        assert name in data["protocols"]
    p32 = data["protocols"]["packet_32B"]["summary_mean"]
    r32 = data["protocols"]["ctrl_random_32B"]["summary_mean"]
    assert p32["answer_accuracy"] >= 0.95
    assert p32["uncertainty_accuracy"] >= 0.95
    assert p32["provenance_accuracy"] >= 0.95
    assert p32["causal_flip_rate"] >= 0.90
    assert p32["answer_accuracy"] > r32["answer_accuracy"] + 0.5
