"""Unit tests for analyzer, offline XSS-safe exporters, and owner-only GitHub gate."""

from __future__ import annotations

import json
import stat
import sys
from pathlib import Path

import pytest

pytest.importorskip("pydantic")
pytest.importorskip("psutil")

from cge_bench.llm.hardware import probe_environment
from cge_bench.reporting import (
    check_github_owner,
    clear_github_token,
    export_html,
    export_json,
    export_markdown,
    generate_analysis,
    save_github_token,
    upload_run_to_github,
    write_export_bundle,
)
from cge_bench.schemas import (
    BenchmarkRun,
    ExecutionStatus,
    ModelKind,
    ModelPassport,
    ScientificVerdict,
    TestRunResult,
)

_E2E_DIR = Path(__file__).resolve().parent.parent / "e2e"
if str(_E2E_DIR) not in sys.path:
    sys.path.insert(0, str(_E2E_DIR))


def _sample_run() -> BenchmarkRun:
    repo_root = Path(__file__).resolve().parent.parent.parent
    env = probe_environment(repo_root=repo_root)
    xss_model = ModelPassport(
        model_id="hf:xss-test",
        display_name='<script>alert(1)</script><img src=x onerror=alert(1)>',
        kind=ModelKind.HF_LOCAL,
        source_uri="/tmp/xss",
        arch_class="LlamaForCausalLM",
        block_accessor="model.layers",
        supports_hooks=True,
        registered_at="2026-12-27T00:00:00+00:00",
    )
    results = [
        TestRunResult(
            run_id="run-sample-001",
            test_id="pytest:repo_consistency",
            execution_mode="pytest",
            execution_status=ExecutionStatus.PASSED,
            scientific_verdict=ScientificVerdict.CONTRACT_VERIFIED,
            verdict_raw="PASS",
            verdict_rule="pytest_exit_0",
            latency_sec=0.4,
            started_at="2026-12-27T00:00:00+00:00",
            finished_at="2026-12-27T00:00:01+00:00",
        ),
        TestRunResult(
            run_id="run-sample-001",
            test_id="run:mem_reader_benchmark",
            execution_mode="incompatible",
            execution_status=ExecutionStatus.EXCLUDED_STUB,
            scientific_verdict=ScientificVerdict.STUB_EXCLUDED,
            verdict_raw="STUB_EXCLUDED",
            verdict_rule="catalog_is_stub",
            latency_sec=0.0,
            started_at="2026-12-27T00:00:01+00:00",
            finished_at="2026-12-27T00:00:01+00:00",
        ),
    ]
    return BenchmarkRun(
        run_id="run-sample-001",
        created_at="2026-12-27T00:00:00+00:00",
        finished_at="2026-12-27T00:00:02+00:00",
        status="completed",
        mode="fast",
        device="cpu",
        repo_commit=env.repo_commit,
        repo_version=env.repo_version,
        environment=env,
        models=[xss_model],
        selected_test_ids=[r.test_id for r in results],
        results=results,
        summary={
            "total_tests": 2,
            "execution_passed": 1,
            "scientific_positive": 0,
            "scientific_contract_verified": 1,
            "scientific_stub_excluded": 1,
            "pass_rate_pct": 50.0,
            "positive_rate_pct": 0.0,
        },
        manifest_sha256="a" * 64,
    )


def test_analyzer_and_exports_xss_safe_offline(tmp_path: Path) -> None:
    import helpers

    run = _sample_run()
    uk = generate_analysis(run, lang="uk")
    en = generate_analysis(run, lang="en")
    assert uk != en
    assert "executive_summary" in uk and "recommendations" in uk
    assert "executive_summary" in en and "recommendations" in en

    j = json.loads(export_json(run))
    assert j["manifest_sha256"] == "a" * 64

    md = export_markdown(run, lang="uk")
    html_out = export_html(run, lang="uk")
    assert "STUB_EXCLUDED" in md
    assert helpers.find_external_urls_in_html(html_out) == []
    helpers.assert_no_raw_xss(md, allow_inline_script=False)
    helpers.assert_no_raw_xss(html_out, allow_inline_script=False)

    bundle = write_export_bundle(run, tmp_path / "bundle", lang="en")
    assert all(Path(p).is_file() for p in bundle.values())


def test_github_owner_gate_triple_check_and_contents_upload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import mock_servers

    monkeypatch.setenv("CGE_BENCH_HOME", str(tmp_path / "gh_home"))
    run = _sample_run()

    with mock_servers.MockGitHubServer() as gh:
        gh.register_token("tok-owner", "owner_app_token")
        gh.register_token("tok-case", "owner_case_variant")
        gh.register_token("tok-spoof", "spoofed_login_wrong_id")
        gh.register_token("tok-nopush", "owner_no_push")
        gh.register_token("tok-collab", "non_owner_with_push")

        # 0600 token save & clear
        p = save_github_token("tok-owner")
        assert p is not None and stat.S_IMODE(p.stat().st_mode) == 0o600
        st_owner = check_github_owner(api_base_url=gh.base_url)
        assert st_owner.is_owner is True
        clear_github_token()
        assert not p.exists()

        # Case-insensitive owner allowed
        assert check_github_owner(api_base_url=gh.base_url, token="tok-case").is_owner is True
        # Spoofed login, missing push, collaborator rejected
        for bad_tok in ("tok-spoof", "tok-nopush", "tok-collab"):
            assert check_github_owner(api_base_url=gh.base_url, token=bad_tok).is_owner is False
            with pytest.raises(PermissionError):
                upload_run_to_github(run, api_base_url=gh.base_url, token=bad_tok)

        # Protected branches refused client-side
        for bad_branch in ("main", "refs/heads/main", "master"):
            with pytest.raises(ValueError):
                upload_run_to_github(run, branch=bad_branch, api_base_url=gh.base_url, token="tok-owner")

        # Dry run writes nothing
        dry = upload_run_to_github(run, dry_run=True, api_base_url=gh.base_url, token="tok-owner")
        assert dry["dry_run"] is True
        assert gh.put_files("benchmark-results") == {}

        # Real upload + re-upload uses existing blob sha without 409
        up1 = upload_run_to_github(run, branch="benchmark-results", api_base_url=gh.base_url, token="tok-owner")
        up2 = upload_run_to_github(run, branch="benchmark-results", api_base_url=gh.base_url, token="tok-owner")
        assert up1["uploaded"] is True and up2["uploaded"] is True
        gh.assert_no_main_writes()
        assert len(gh.put_files("benchmark-results")) >= 4
