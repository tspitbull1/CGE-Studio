"""Live parameter-count checks + report schema invariants for CGE-UMB-01 (P1)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp
import run_cge_umb01_universal_benchmark as umb


def test_cge_umb01_module_param_counts_live():
    ia3 = umb.IA3Head(64)
    lora = umb.LoRAAdapterHead(64, r=4)
    assert umb.count_params(ia3) == 64 + 65
    assert umb.count_params(lora) == (64 * 4 * 2) + 65


def test_cge_umb01_report_schema_and_zero_forgetting():
    rep_p = ROOT / "reports" / "benchmark" / "CGE_UMB01_Universal_Benchmark.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert data["overall_verdict"] in fp.VALID_VERDICTS
    for m in ("ia3_scaling", "lora_adapter", "activation_steering", "gor_organ"):
        r = data["methods"][m]
        assert r["base_retention"] == 1.0 and r["forgetting_delta"] == 0.0
        assert r["extra_params"] > 0
