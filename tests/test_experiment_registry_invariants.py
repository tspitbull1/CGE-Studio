"""Verifies experiment_registry.json status_counts and SHA-256 integrity."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_experiment_registry_matches_disk_verdicts_and_counts():
    reg_p = ROOT / "reports" / "audit" / "experiment_registry.json"
    assert reg_p.exists()
    reg = json.loads(reg_p.read_text(encoding="utf-8"))
    assert reg["total_reports"] == len(reg["reports"])
    assert sum(reg["status_counts"].values()) == reg["total_reports"]
    for key in reg["status_counts"]:
        assert not key.startswith(("{", "[")), f"Serialized dict/list verdict in status_counts: {key}"
    # Spot-check key audit reports for exact SHA-256 and non-inflated verdicts
    by_path = {r["report"]: r for r in reg["reports"]}
    for r in reg["reports"]:
        assert not r["verdict"].startswith(("{", "[")), f"Serialized verdict in {r['report']}: {r['verdict']}"
    assert by_path["reports/stage12_gor04_socket_control.json"]["verdict"] == "RECORDED"
    assert by_path["reports/mem/Stage29_MEM_Gold_Leakage_Audit.json"]["verdict"] == "FALSIFIED"
    assert by_path["reports/compression/Stage32_Functional_Organ_Compression.json"]["verdict"] == "INCONCLUSIVE"
    assert by_path["reports/quant/Stage34_GEO12_Quantization_Transfer.json"]["verdict"] == "SUPPORTED"
    for key in (
        "reports/mem/Stage29_MEM_Gold_Leakage_Audit.json",
        "reports/compression/Stage32_Functional_Organ_Compression.json",
        "reports/quant/Stage34_GEO12_Quantization_Transfer.json",
    ):
        fp_disk = ROOT / key
        assert hashlib.sha256(fp_disk.read_bytes()).hexdigest() == by_path[key]["sha256"]
