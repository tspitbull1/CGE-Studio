"""Software & schema invariants for FGL-04 (Feature Attribution Graphs & Activation Patching)."""

import json
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp


def test_fgl04_report_schema_and_causal_registry():
    rep_p = ROOT / "reports" / "fgl" / "FGL04_Attribution_Graphs.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert data["heldout_vault_sealed"] is True
    assert data["seeds"] == [42, 137, 2026]
    assert data["k_patched"] <= 20
    assert data["overall_verdict"] in fp.VALID_VERDICTS
    assert len(data["layers"]) == 2
    for lkey, entry in data["layers"].items():
        assert entry["verdict"] in fp.VALID_VERDICTS
        s = entry["summary_mean"]
        for req in ("topK_causal_recovery", "random_active_recovery", "shuffled_edges_recovery"):
            assert req in s
        assert len(entry["top_causal_features"]) >= 1
    if not fp.FGL_CACHE_DIR.exists():
        pytest.skip("External CGE_DATA cache not present in this environment")
    reg = fp.resolve_data_path(data["causal_registry_path"])
    assert reg.is_file(), f"Missing causal registry: {reg}"
