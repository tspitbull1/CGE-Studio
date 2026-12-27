"""Focused Wave 1 regression tests for dual-model isolation, reporting, black-box API, and report guards."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("pydantic")
pytest.importorskip("psutil")

from cge_bench.catalog.registry_data import CAVEAT_DESCRIPTIONS, load_catalog
from cge_bench.llm.hardware import probe_environment
from cge_bench.llm.prober import probe_api_endpoint, probe_local_model
from cge_bench.reporting import export_html, export_markdown, generate_analysis
from cge_bench.runner.adapters import run_black_box_api_entry
from cge_bench.runner.executor import BenchmarkExecutor
from cge_bench.runner.storage import RunStorage
from cge_bench.schemas import (
    BenchmarkRun,
    ExecutionStatus,
    ModelKind,
    ModelPassport,
    ScientificVerdict,
    TestRunResult,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_E2E_DIR = Path(__file__).resolve().parent.parent / "e2e"
if str(_E2E_DIR) not in sys.path:
    sys.path.insert(0, str(_E2E_DIR))


def _wait_terminal(executor: BenchmarkExecutor, run_id: str, timeout: float = 90.0) -> BenchmarkRun:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = executor.get_run_state(run_id)
        if state is not None and state.status in ("completed", "cancelled", "failed"):
            return state
        time.sleep(0.1)
    raise AssertionError(f"Run {run_id} did not finish within {timeout}s")


def _snapshot_reports_dir(reports_dir: Path) -> dict[str, str]:
    snap: dict[str, str] = {}
    for p in sorted(reports_dir.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(reports_dir))
            snap[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return snap


def test_dual_model_independent_by_model_and_zero_no_llm_bleed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    import helpers

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    llama_dir = helpers.create_synthetic_hf_dir(
        tmp_path / "synth_llama", arch="llama", num_layers=2, hidden_size=32, vocab_size=64, intermediate_size=64, num_heads=2
    )
    gpt2_dir = helpers.create_synthetic_hf_dir(
        tmp_path / "synth_gpt2", arch="gpt2", num_layers=2, hidden_size=32, vocab_size=64, intermediate_size=64, num_heads=2
    )
    m_llama = probe_local_model(llama_dir, display_name="RegLlama")
    m_gpt2 = probe_local_model(gpt2_dir, display_name="RegGPT2")

    catalog = load_catalog(REPO_ROOT)
    by_path = {e.path: e for e in catalog}
    test_ids = [
        by_path["scripts/run_fgl07_cross_model_alignment.py"].id,
        by_path["scripts/run_stage_b_cross_arch.py"].id,
        by_path["scripts/run_stage21c_naturalistic_negation.py"].id,
        by_path["tests/test_experiment_registry_invariants.py"].id,
    ]

    storage = RunStorage(runs_dir=tmp_path / "runs")
    executor = BenchmarkExecutor(repo_root=REPO_ROOT, storage=storage)
    env = probe_environment(repo_root=REPO_ROOT)
    run_id = executor.start_run(
        models=[m_llama, m_gpt2],
        test_ids=test_ids,
        mode="fast",
        device="cpu",
        timeout_sec=60,
        env=env,
    )
    run = _wait_terminal(executor, run_id)
    assert run.status == "completed"

    by_id = {r.test_id: r for r in run.results}
    for non_llm_path in (
        "scripts/run_stage21c_naturalistic_negation.py",
        "tests/test_experiment_registry_invariants.py",
    ):
        nr = by_id[by_path[non_llm_path].id]
        assert nr.model_id is None, f"{non_llm_path} bled model_id={nr.model_id!r}"
        assert nr.compared_model_ids == [], f"{non_llm_path} bled compared_model_ids={nr.compared_model_ids!r}"

    for hf_path in (
        "scripts/run_fgl07_cross_model_alignment.py",
        "scripts/run_stage_b_cross_arch.py",
    ):
        hr = by_id[by_path[hf_path].id]
        assert hr.execution_status == ExecutionStatus.PASSED
        pm = (hr.metrics or {}).get("per_model", {})
        assert m_llama.model_id in pm and m_gpt2.model_id in pm
        assert pm[m_llama.model_id]["throughput_tok_s"] > 0
        assert pm[m_gpt2.model_id]["throughput_tok_s"] > 0

    by_model = run.summary["by_model"]
    assert m_llama.model_id in by_model
    assert m_gpt2.model_id in by_model
    assert "no_llm" in by_model
    assert by_model[m_llama.model_id]["total"] == 2
    assert by_model[m_gpt2.model_id]["total"] == 2
    assert by_model["no_llm"]["total"] == 2
    assert by_model["no_llm"]["avg_throughput_tok_s"] is None
    assert by_model[m_llama.model_id]["avg_throughput_tok_s"] is not None
    assert by_model[m_gpt2.model_id]["avg_throughput_tok_s"] is not None
    assert by_model[m_llama.model_id]["avg_throughput_tok_s"] != by_model[m_gpt2.model_id]["avg_throughput_tok_s"]


def test_analyzer_resolves_real_uk_en_caveat_tuples() -> None:
    env = probe_environment(repo_root=REPO_ROOT)
    caveat_codes = [
        "LEXICAL_MARKERS",
        "MISSING_FROM_EG",
        "TRANSITIVE_IMPORT_TRAP",
        "HARDCODED_UA_STATUS",
        "MODEL_LAYERS_ONLY",
    ]
    for code in caveat_codes:
        assert isinstance(CAVEAT_DESCRIPTIONS[code], tuple) and len(CAVEAT_DESCRIPTIONS[code]) == 2

    run = BenchmarkRun(
        run_id="run-caveat-001",
        created_at="2026-12-27T00:00:00+00:00",
        finished_at="2026-12-27T00:00:01+00:00",
        status="completed",
        mode="fast",
        device="cpu",
        repo_commit=env.repo_commit,
        repo_version=env.repo_version,
        environment=env,
        models=[],
        selected_test_ids=["run:stage21c_naturalistic_negation"],
        results=[
            TestRunResult(
                run_id="run-caveat-001",
                test_id="run:stage21c_naturalistic_negation",
                execution_mode="native",
                execution_status=ExecutionStatus.PASSED,
                scientific_verdict=ScientificVerdict.POSITIVE_SUPPORTED,
                verdict_raw="SUPPORTED",
                verdict_rule="json_overall_verdict",
                latency_sec=0.1,
                caveat_codes=caveat_codes,
                started_at="2026-12-27T00:00:00+00:00",
                finished_at="2026-12-27T00:00:01+00:00",
            )
        ],
        summary={"total_tests": 1, "execution_passed": 1, "scientific_positive": 1},
        manifest_sha256="b" * 64,
    )

    uk = generate_analysis(run, lang="uk")
    en = generate_analysis(run, lang="en")
    uk_map = {c["code"]: c["note"] for c in uk["caveats"]}
    en_map = {c["code"]: c["note"] for c in en["caveats"]}
    for code in caveat_codes:
        expected_uk, expected_en = CAVEAT_DESCRIPTIONS[code]
        assert uk_map[code] == expected_uk and uk_map[code] != code
        assert en_map[code] == expected_en and en_map[code] != code
        assert uk_map[code] != en_map[code]


def test_exports_include_comparison_table_h2h_models_col_offline_xss_safe() -> None:
    import helpers

    env = probe_environment(repo_root=REPO_ROOT)
    xss_a = 'ModelA <script>alert("A")</script>'
    xss_b = 'ModelB <img src=x onerror=alert("B")>'
    m_a = ModelPassport(
        model_id="hf:model-a",
        display_name=xss_a,
        kind=ModelKind.HF_LOCAL,
        source_uri="/tmp/a",
        arch_class="LlamaForCausalLM",
        block_accessor="model.layers",
        supports_hooks=True,
        registered_at="2026-12-27T00:00:00+00:00",
    )
    m_b = ModelPassport(
        model_id="hf:model-b",
        display_name=xss_b,
        kind=ModelKind.HF_LOCAL,
        source_uri="/tmp/b",
        arch_class="GPT2LMHeadModel",
        block_accessor="transformer.h",
        supports_hooks=True,
        registered_at="2026-12-27T00:00:00+00:00",
    )
    results = [
        TestRunResult(
            run_id="run-cmp-001",
            test_id="run:fgl07_cross_model_alignment",
            model_id=m_a.model_id,
            compared_model_ids=[m_a.model_id, m_b.model_id],
            execution_mode="hf_adapted_pair",
            execution_status=ExecutionStatus.PASSED,
            scientific_verdict=ScientificVerdict.INCONCLUSIVE,
            verdict_raw="PARTIAL",
            verdict_rule="hf_adapted_pair",
            latency_sec=1.5,
            metrics={
                "per_model": {
                    m_a.model_id: {
                        "throughput_tok_s": 100.0,
                        "mean_entropy": 2.5,
                        "hidden_anisotropy": 0.12,
                        "int8_logit_cosine": 0.999,
                        "load_sec": 0.3,
                        "forward_sec": 0.2,
                    },
                    m_b.model_id: {
                        "throughput_tok_s": 250.0,
                        "mean_entropy": 3.1,
                        "hidden_anisotropy": 0.24,
                        "int8_logit_cosine": 0.995,
                        "load_sec": 0.2,
                        "forward_sec": 0.1,
                    },
                }
            },
            started_at="2026-12-27T00:00:00+00:00",
            finished_at="2026-12-27T00:00:01+00:00",
        ),
        TestRunResult(
            run_id="run-cmp-001",
            test_id="pytest:experiment_registry_invariants",
            model_id=None,
            compared_model_ids=[],
            execution_mode="pytest",
            execution_status=ExecutionStatus.PASSED,
            scientific_verdict=ScientificVerdict.CONTRACT_VERIFIED,
            verdict_raw="PASS",
            verdict_rule="pytest_exit_0",
            latency_sec=0.4,
            started_at="2026-12-27T00:00:01+00:00",
            finished_at="2026-12-27T00:00:02+00:00",
        ),
    ]
    run = BenchmarkRun(
        run_id="run-cmp-001",
        created_at="2026-12-27T00:00:00+00:00",
        finished_at="2026-12-27T00:00:02+00:00",
        status="completed",
        mode="fast",
        device="cpu",
        repo_commit=env.repo_commit,
        repo_version=env.repo_version,
        environment=env,
        models=[m_a, m_b],
        selected_test_ids=[r.test_id for r in results],
        results=results,
        summary={"total_tests": 2, "execution_passed": 2, "scientific_contract_verified": 1, "scientific_inconclusive": 1},
        manifest_sha256="c" * 64,
    )

    analysis_en = generate_analysis(run, lang="en")
    h2h = analysis_en["head_to_head"]
    assert h2h is not None
    assert h2h["throughput_ratio_b_over_a"] == 2.5

    for lang, cmp_heading, h2h_heading in (
        ("uk", "Порівняння моделей", "Дельти віч-на-віч"),
        ("en", "Model Comparison", "Head-to-Head Deltas"),
    ):
        md = export_markdown(run, lang=lang)
        html_out = export_html(run, lang=lang)
        assert cmp_heading in md and h2h_heading in md
        assert "Model(s)" in md
        assert "100.00" in md and "250.00" in md and "2.5000x" in md
        assert cmp_heading in html_out and h2h_heading in html_out
        assert "Model(s)" in html_out
        assert "100.00" in html_out and "250.00" in html_out and "2.5000x" in html_out
        assert helpers.find_external_urls_in_html(html_out) == []
        assert "<script" not in html_out.lower()
        helpers.assert_no_raw_xss(md, payloads=[xss_a, xss_b], allow_inline_script=False)
        helpers.assert_no_raw_xss(html_out, payloads=[xss_a, xss_b], allow_inline_script=False)


def test_black_box_api_http_probe_and_secret_scrub(tmp_path: Path) -> None:
    import mock_servers

    secret = "sk-secret-wave1-verify-987654"
    catalog = load_catalog(REPO_ROOT)
    by_path = {e.path: e for e in catalog}
    bb_entry = by_path["scripts/run_mem08_observer_v2_eval.py"]

    with mock_servers.MockOpenAIAPIServer(
        model_ids=["mock-bb-a"],
        canned_reply=f"Echo test reply with {secret}",
        required_api_key=secret,
    ) as srv:
        passport = probe_api_endpoint(srv.base_url, "mock-bb-a", api_key=secret, display_name="MockBB-A")
        assert passport.probe_status == "ok"
        assert passport.black_box_only is True

        art_dir = tmp_path / "bb_art"
        art_dir.mkdir()
        res = run_black_box_api_entry(
            run_id="run-bb-001",
            entry=bb_entry,
            models=[passport],
            artifact_dir=art_dir,
            execution_mode="black_box_api",
            mode="fast",
            timeout_sec=30,
            api_keys={passport.model_id: secret},
        )
        post_reqs = [r for r in srv.requests if r.method == "POST" and r.path == "/v1/chat/completions"]
        assert len(post_reqs) >= 2
        assert res.execution_status == ExecutionStatus.PASSED
        assert res.scientific_verdict == ScientificVerdict.RECORDED_NO_THRESHOLD
        assert res.verdict_rule == "black_box_api_text_gen_probe"
        pm = (res.metrics or {}).get("per_model", {}).get(passport.model_id, {})
        assert pm.get("api_success_rate") == 1.0
        assert pm.get("endpoint_used") == "/v1/chat/completions"

        assert secret not in res.model_dump_json()
        for f in art_dir.rglob("*"):
            if f.is_file():
                assert secret not in f.read_text(encoding="utf-8", errors="ignore"), f"Secret leaked in {f}"

    # Verify executor dispatches black-box API runs cleanly too (unauthenticated mock)
    with mock_servers.MockOpenAIAPIServer(model_ids=["mock-bb-exec"], canned_reply="Executor API ok.") as srv2:
        p2 = probe_api_endpoint(srv2.base_url, "mock-bb-exec", display_name="MockBB-Exec")
        storage = RunStorage(runs_dir=tmp_path / "bb_runs")
        executor = BenchmarkExecutor(repo_root=REPO_ROOT, storage=storage)
        env = probe_environment(repo_root=REPO_ROOT)
        run_id = executor.start_run(
            models=[p2],
            test_ids=[bb_entry.id],
            mode="fast",
            device="cpu",
            timeout_sec=30,
            env=env,
        )
        run = _wait_terminal(executor, run_id)
        assert run.status == "completed"
        assert run.results[0].execution_status == ExecutionStatus.PASSED
        assert any(r.method == "POST" and r.path == "/v1/chat/completions" for r in srv2.requests)


def test_extra_build_research_evidence_graph_isolated_zero_mutation(tmp_path: Path) -> None:
    reports_dir = REPO_ROOT / "reports"
    pre_snap = _snapshot_reports_dir(reports_dir)

    catalog = load_catalog(REPO_ROOT)
    by_id = {e.id: e for e in catalog}
    eg_entry = by_id["extra:build_research_evidence_graph"]

    storage = RunStorage(runs_dir=tmp_path / "eg_runs")
    executor = BenchmarkExecutor(repo_root=REPO_ROOT, storage=storage)
    env = probe_environment(repo_root=REPO_ROOT)
    run_id = executor.start_run(
        models=[],
        test_ids=[eg_entry.id],
        mode="fast",
        device="cpu",
        timeout_sec=60,
        env=env,
    )
    run = _wait_terminal(executor, run_id)
    assert run.status == "completed"
    res = run.results[0]
    assert res.execution_status == ExecutionStatus.PASSED
    assert res.scientific_verdict == ScientificVerdict.CONTRACT_VERIFIED
    assert res.model_id is None
    assert res.compared_model_ids == []

    post_snap = _snapshot_reports_dir(reports_dir)
    assert post_snap == pre_snap, "extra:build_research_evidence_graph mutated repo_root/reports/!"
