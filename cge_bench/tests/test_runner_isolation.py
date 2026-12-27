"""Unit tests for runner isolation, mutation guards, timeout/cancel, and HF adapters."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import pytest

pytest.importorskip("pydantic")
pytest.importorskip("psutil")

from cge_bench.catalog.registry_data import load_catalog
from cge_bench.llm.hardware import probe_environment
from cge_bench.runner.executor import BenchmarkExecutor
from cge_bench.runner.storage import RunStorage, validate_safe_id
from cge_bench.schemas import ExecutionStatus, ScientificVerdict


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _wait_terminal(executor: BenchmarkExecutor, run_id: str, timeout: float = 45.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = executor.get_run_state(run_id)
        if state is not None and state.status in ("completed", "cancelled", "failed"):
            return state
        time.sleep(0.1)
    raise AssertionError(f"Run {run_id} did not finish within {timeout}s")


def test_storage_rejects_path_traversal(tmp_path: Path) -> None:
    for bad in ("../etc/passwd", "a/b", "a\\b", "..", ""):
        with pytest.raises(ValueError):
            validate_safe_id(bad)

    storage = RunStorage(runs_dir=tmp_path / "runs")
    p1 = storage.get_artifact_path("run-1", "scripts/run_mem06_autonomous_loop.py")
    p2 = storage.get_artifact_path("run-1", "scripts/run_mem06_split_benchmark.py")
    assert p1 != p2
    assert storage.runs_dir in p1.parents
    assert storage.runs_dir in p2.parents


def test_runner_isolates_v180_atg_and_preserves_sha256(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent.parent
    report_path = repo_root / "reports" / "atg" / "Stage18_ATG180_Reproduction.json"
    pre_sha = _sha256(report_path)

    catalog = load_catalog(repo_root)
    by_path = {e.path: e for e in catalog}
    atg_entry = by_path["tests/test_v180_atg.py"]
    stub_entry = by_path["scripts/run_mem_reader_benchmark.py"]

    storage = RunStorage(runs_dir=tmp_path / "runs")
    executor = BenchmarkExecutor(repo_root=repo_root, storage=storage)
    env = probe_environment(repo_root=repo_root)
    run_id = executor.start_run(
        models=[],
        test_ids=[atg_entry.id, stub_entry.id],
        mode="fast",
        device="cpu",
        timeout_sec=30,
        env=env,
    )
    run = _wait_terminal(executor, run_id)
    assert run.status == "completed"
    assert _sha256(report_path) == pre_sha, "test_v180_atg.py mutated repo report!"
    assert run.manifest_sha256 and len(run.manifest_sha256) == 64
    res_map = {r.test_id: r for r in run.results}
    assert res_map[atg_entry.id].execution_status == ExecutionStatus.PASSED
    assert res_map[stub_entry.id].execution_status == ExecutionStatus.EXCLUDED_STUB
    assert res_map[stub_entry.id].scientific_verdict == ScientificVerdict.STUB_EXCLUDED
