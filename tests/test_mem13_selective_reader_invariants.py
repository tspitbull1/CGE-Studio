"""AST regression test (abstain_bias passthrough) + schema & coverage-risk invariants for MEM-13."""

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp
import morblm_modular_runtime as rt


def test_mem13_ast_passes_abstain_bias_keyword():
    """Prevents regression where bias parameter was silently dropped."""
    src = (ROOT / "scripts" / "run_mem13_selective_reader.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    hits = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "abstain_bias":
                    hits += 1
    assert hits >= 2, f"Expected >=2 abstain_bias= keyword calls in MEM-13, found {hits}"


def test_runtime_memory_graph_source_selection_deterministic():
    facts = [
        "t=2 | Оріон.порт = 8080 | джерело=SRC-C",
        "t=2 | Оріон.порт = 8080 | джерело=SRC-A",
        "t=2 | Оріон.порт = 8080 | джерело=SRC-B",
    ]
    answers = {rt.solve_memory_graph("Яке значення Оріон.порт?", facts)[0] for _ in range(10)}
    assert answers == {"8080 | SRC-A"}


def test_mem13_curve_schema_and_bounds():
    rep_p = ROOT / "reports" / "mem" / "MEM13_Selective_Reader_Coverage_Risk.json"
    assert rep_p.exists(), f"Missing {rep_p}"
    data = json.loads(rep_p.read_text(encoding="utf-8"))
    assert data["repo_version"] == fp.read_repo_version()
    assert data["weights_modified"] is False
    assert "script_sha256" in data["provenance"]
    for mname in ("GuppyLM_baseline", "MorbLM_v0.3c_sft", "Qwen2.5-0.5B-Instruct"):
        curve = data["models"][mname]["curve"]
        assert len(curve) == 5
        covs = [pt["coverage"] for pt in curve]
        assert max(covs) > min(covs), f"Coverage did not vary across abstain_bias for {mname}: {covs}"
        for pt in curve:
            assert 0.0 <= pt["coverage"] <= 1.0
            assert 0.0 <= pt["selective_accuracy"] <= 1.0
            assert 0.0 <= pt["risk"] <= 1.0
            assert pt["selective_accuracy"] + pt["risk"] <= 1.0 + 1e-3
