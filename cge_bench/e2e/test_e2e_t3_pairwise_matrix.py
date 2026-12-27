"""Tier 3 E2E tests: pairwise cross-feature integration matrix (P01-P14).

Covers 14 opaque-box pairwise integration tests (``@pytest.mark.tier3``).
Zero module-level imports of ``cge_bench`` or optional third-party packages.
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import pytest

import helpers
import mock_servers
import ui_selectors

pytestmark = pytest.mark.tier3

_TOK_OWNER = "e2e-mock-t3-owner-001"
_TOK_NON_OWNER = "e2e-mock-t3-guest-002"
_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
_INT_RE = re.compile(r"\d+")


def _catalog_items(base_url: str) -> list[dict[str, Any]]:
    resp = helpers.http_request("GET", f"{base_url}/api/catalog", timeout=30.0)
    assert resp.status == 200, f"GET /api/catalog failed: {resp.status} {resp.text[:300]}"
    payload = resp.json()
    if isinstance(payload, list):
        return payload
    for key in ("entries", "items", "catalog", "tests"):
        if isinstance(payload.get(key), list):
            return payload[key]
    raise AssertionError(f"Unexpected /api/catalog shape: {list(payload.keys())}")


def _find_entry(items: Sequence[Mapping[str, Any]], suffix: str) -> dict[str, Any]:
    norm = suffix.replace("\\", "/")
    for item in items:
        p = str(item.get("path", "")).replace("\\", "/")
        if p == norm or p.endswith("/" + norm):
            return dict(item)
    raise AssertionError(f"Catalog entry not found for {suffix!r}")


def _decisions_map(payload: Any) -> dict[str, dict[str, Any]]:
    raw = payload.get("decisions", payload) if isinstance(payload, dict) else payload
    if isinstance(raw, list):
        return {str(d["test_id"]): d for d in raw}
    if isinstance(raw, dict):
        return {str(k): v for k, v in raw.items()}
    raise AssertionError(f"Unexpected /api/match shape: {type(payload)}")


def _extract_model_id(payload: Mapping[str, Any]) -> str:
    if isinstance(payload.get("model_id"), str) and payload["model_id"]:
        return payload["model_id"]
    if isinstance(payload.get("model"), Mapping) and isinstance(payload["model"].get("model_id"), str):
        return payload["model"]["model_id"]
    raise AssertionError(f"Missing model_id in payload: {payload}")


def _register_local(base_url: str, path: Path, name: str) -> str:
    resp = helpers.http_request(
        "POST",
        f"{base_url}/api/models/register-local",
        json_body={"path": str(path), "display_name": name},
        timeout=30.0,
    )
    assert resp.status in (200, 201), f"Local register failed: {resp.status} {resp.text[:300]}"
    return _extract_model_id(resp.json())


def _register_api(base_url: str, api_url: str, model_name: str) -> str:
    resp = helpers.http_request(
        "POST",
        f"{base_url}/api/models/register-api",
        json_body={"base_url": api_url, "api_model_name": model_name},
        timeout=30.0,
    )
    assert resp.status in (200, 201), f"API register failed: {resp.status} {resp.text[:300]}"
    return _extract_model_id(resp.json())


def _start_run(
    base_url: str,
    *,
    model_ids: Sequence[str] = (),
    test_ids: Sequence[str] = (),
    mode: str = "fast",
    timeout_sec: int = 45,
    auto_upload: bool = False,
) -> str:
    resp = helpers.http_request(
        "POST",
        f"{base_url}/api/runs",
        json_body={
            "model_ids": list(model_ids),
            "test_ids": list(test_ids),
            "mode": mode,
            "device": "cpu",
            "timeout_sec": timeout_sec,
            "auto_upload": auto_upload,
        },
        timeout=30.0,
    )
    assert resp.status in (200, 201, 202), f"POST /api/runs failed: {resp.status} {resp.text[:300]}"
    return str(resp.json()["run_id"])


def _wait_run_terminal(base_url: str, run_id: str, *, timeout: float = 90.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        resp = helpers.http_request("GET", f"{base_url}/api/runs/{run_id}", timeout=10.0)
        assert resp.status == 200, f"GET /api/runs/{run_id} failed: {resp.status}"
        last = resp.json()
        if last.get("status") in ("completed", "cancelled", "failed"):
            return last
        time.sleep(0.25)
    raise AssertionError(f"Run {run_id} timed out; last status={last.get('status')}")


def _set_token(base_url: str, token: str) -> None:
    resp = helpers.http_request("POST", f"{base_url}/api/github/token", json_body={"token": token}, timeout=15.0)
    assert resp.status == 200, f"POST /api/github/token failed: {resp.status} {resp.text[:200]}"


def _parse_first_int(text: str) -> int:
    match = _INT_RE.search(text)
    if not match:
        raise AssertionError(f"Expected integer inside UI text {text!r}")
    return int(match.group(0))


def _make_installer_env(tmp_path: Path, repo_root: Path) -> tuple[Path, dict[str, str]]:
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir(parents=True, exist_ok=True)
    env = helpers.build_isolated_env(
        tmp_path / "inst_env",
        repo_root=repo_root,
        extra_env={
            "HOME": str(fake_home),
            "XDG_DATA_HOME": str(fake_home / ".local" / "share"),
            "XDG_CACHE_HOME": str(fake_home / ".cache"),
            "XDG_CONFIG_HOME": str(fake_home / ".config"),
            "CGE_BENCH_HOME": None,
        },
    )
    return fake_home, env


# ---------------------------------------------------------------------------
# P01-P14 Pairwise Cross-Feature Integration Tests
# ---------------------------------------------------------------------------
@pytest.mark.playwright
def test_t3_p01_capability_change_whitebox_to_blackbox_ui(
    cge_server: Any,
    browser_page: Any,
    mock_openai: mock_servers.MockOpenAIAPIServer,
    synthetic_hf_model_dir: Callable[..., Path],
) -> None:
    hf_dir = synthetic_hf_model_dir("p01_llama", arch="llama")
    hf_id = _register_local(cge_server.base_url, hf_dir, "P01-WhiteBox")
    api_id = _register_api(cge_server.base_url, mock_openai.base_url, "mock-gpt-tiny")

    hf_match = _decisions_map(
        helpers.http_request("POST", f"{cge_server.base_url}/api/match", json_body={"model_ids": [hf_id]}).json()
    )
    api_match = _decisions_map(
        helpers.http_request("POST", f"{cge_server.base_url}/api/match", json_body={"model_ids": [api_id]}).json()
    )
    hf_compat = sum(1 for d in hf_match.values() if d.get("compatible"))
    api_compat = sum(1 for d in api_match.values() if d.get("compatible"))
    assert hf_compat > api_compat, f"Expected white-box HF ({hf_compat}) > black-box API ({api_compat})"

    page = browser_page.page
    page.goto(f"{cge_server.base_url}/#models", wait_until="networkidle")
    ui_selectors.by_testid(page, ui_selectors.model_select(hf_id)).click()
    page.wait_for_timeout(400)
    ui_hf_count = _parse_first_int(ui_selectors.by_testid(page, ui_selectors.COMPARE_COMPATIBLE_COUNT).inner_text())

    ui_selectors.by_testid(page, ui_selectors.model_select(hf_id)).click()
    ui_selectors.by_testid(page, ui_selectors.model_select(api_id)).click()
    page.wait_for_timeout(400)
    ui_api_count = _parse_first_int(ui_selectors.by_testid(page, ui_selectors.COMPARE_COMPATIBLE_COUNT).inner_text())
    assert ui_hf_count > ui_api_count, f"UI compatible count did not decrease: HF={ui_hf_count}, API={ui_api_count}"

    ui_selectors.by_testid(page, ui_selectors.GOTO_ARENA_BTN).click()
    ui_selectors.by_testid(page, ui_selectors.WINDOW_ARENA).wait_for(state="visible", timeout=15_000)
    skipped_ids = [tid for tid, dec in api_match.items() if dec.get("execution_mode") == "black_box_skipped"]
    assert skipped_ids, "Expected black_box_skipped rows for API model"
    reason_text = ui_selectors.by_testid(page, ui_selectors.match_reason(skipped_ids[0])).inner_text()
    assert reason_text.strip() != ""
    browser_page.assert_clean()


def test_t3_p02_whitebox_vs_blackbox_comparison_run_report(
    cge_server: Any,
    mock_openai: mock_servers.MockOpenAIAPIServer,
    synthetic_hf_model_dir: Callable[..., Path],
) -> None:
    hf_dir = synthetic_hf_model_dir("p02_llama", arch="llama")
    hf_id = _register_local(cge_server.base_url, hf_dir, "P02-WhiteBox-HF")
    api_id = _register_api(cge_server.base_url, mock_openai.base_url, "mock-gpt-tiny")

    catalog = _catalog_items(cge_server.base_url)
    wb_entry = _find_entry(catalog, "scripts/run_stage_b1_forensic_audit.py")
    no_llm_entry = _find_entry(catalog, "tests/test_experiment_registry_invariants.py")

    run_id = _start_run(
        cge_server.base_url,
        model_ids=[hf_id, api_id],
        test_ids=[wb_entry["id"], no_llm_entry["id"]],
        mode="fast",
    )
    run = _wait_run_terminal(cge_server.base_url, run_id)
    assert run["status"] == "completed"
    md_en = helpers.http_request("GET", f"{cge_server.base_url}/api/runs/{run_id}/export/md?lang=en")
    assert md_en.status == 200
    assert "P02-WhiteBox-HF" in md_en.text and "mock-gpt-tiny" in md_en.text
    assert run.get("analysis_uk") and run.get("analysis_en")
    res_by_id = {r["test_id"]: r for r in run["results"]}
    assert res_by_id[no_llm_entry["id"]]["model_id"] is None
    assert res_by_id[no_llm_entry["id"]]["compared_model_ids"] == []
    by_model = run["summary"]["by_model"]
    assert by_model["no_llm"]["total"] == 1
    assert by_model["no_llm"]["avg_throughput_tok_s"] is None
    assert run["analysis_en"]["head_to_head"] is not None
    assert run["analysis_en"]["head_to_head"]["model_a_id"] == hf_id
    assert run["analysis_en"]["head_to_head"]["model_b_id"] == api_id


def test_t3_p03_run_completion_auto_upload_owner(
    start_cge_server: Callable[..., Any],
    mock_github: mock_servers.MockGitHubServer,
) -> None:
    mock_github.register_token(_TOK_OWNER, "owner_app_token")
    srv = start_cge_server({"CGE_GITHUB_API_URL": mock_github.base_url})
    _set_token(srv.base_url, _TOK_OWNER)

    catalog = _catalog_items(srv.base_url)
    target = _find_entry(catalog, "tests/test_experiment_registry_invariants.py")
    run_id = _start_run(srv.base_url, test_ids=[target["id"]], mode="fast", auto_upload=True)
    run = _wait_run_terminal(srv.base_url, run_id)
    assert run["status"] == "completed"
    gh_up = run.get("github_upload") or {}
    assert gh_up.get("status") == "uploaded", f"Expected owner auto_upload uploaded, got {gh_up}"
    assert mock_github.put_files("benchmark-results"), "Expected uploaded files on benchmark-results"
    mock_github.assert_no_main_writes()
    mock_github.assert_no_token_leak(_TOK_OWNER, str(run))


def test_t3_p04_run_completion_auto_upload_non_owner(
    start_cge_server: Callable[..., Any],
    mock_github: mock_servers.MockGitHubServer,
) -> None:
    mock_github.register_token(_TOK_NON_OWNER, "non_owner_readonly")
    srv = start_cge_server({"CGE_GITHUB_API_URL": mock_github.base_url})
    _set_token(srv.base_url, _TOK_NON_OWNER)

    catalog = _catalog_items(srv.base_url)
    target = _find_entry(catalog, "tests/test_experiment_registry_invariants.py")
    run_id = _start_run(srv.base_url, test_ids=[target["id"]], mode="fast", auto_upload=True)
    run = _wait_run_terminal(srv.base_url, run_id)
    assert run["status"] == "completed"
    gh_up = run.get("github_upload") or {}
    assert gh_up.get("status") != "uploaded", f"Non-owner auto_upload must never succeed: {gh_up}"
    assert mock_github.put_files("benchmark-results") == {}
    for fmt in ("json", "md", "html"):
        exp = helpers.http_request("GET", f"{srv.base_url}/api/runs/{run_id}/export/{fmt}")
        assert exp.status == 200, f"Local export {fmt} failed for non-owner"


@pytest.mark.playwright
def test_t3_p05_uk_en_toggle_ui_and_exports(
    cge_server: Any,
    browser_page: Any,
) -> None:
    catalog = _catalog_items(cge_server.base_url)
    target = _find_entry(catalog, "tests/test_experiment_registry_invariants.py")
    run_id = _start_run(cge_server.base_url, test_ids=[target["id"]], mode="fast")
    _wait_run_terminal(cge_server.base_url, run_id)

    page = browser_page.page
    page.goto(f"{cge_server.base_url}/#arena", wait_until="networkidle")
    ui_selectors.by_testid(page, ui_selectors.LANG_TOGGLE_UK).click()
    assert ui_selectors.by_testid(page, ui_selectors.LANG_TOGGLE_UK).get_attribute("aria-pressed") == "true"
    uk_heading = ui_selectors.by_testid(page, ui_selectors.NAV_WINDOW_MODELS).inner_text()
    assert _CYRILLIC_RE.search(uk_heading), f"Expected Ukrainian nav label, got {uk_heading!r}"

    ui_selectors.by_testid(page, ui_selectors.LANG_TOGGLE_EN).click()
    assert ui_selectors.by_testid(page, ui_selectors.LANG_TOGGLE_EN).get_attribute("aria-pressed") == "true"
    en_heading = ui_selectors.by_testid(page, ui_selectors.NAV_WINDOW_MODELS).inner_text()
    assert not _CYRILLIC_RE.search(en_heading), f"Expected English nav label, got {en_heading!r}"

    md_uk = helpers.http_request("GET", f"{cge_server.base_url}/api/runs/{run_id}/export/md?lang=uk").text
    md_en = helpers.http_request("GET", f"{cge_server.base_url}/api/runs/{run_id}/export/md?lang=en").text
    html_uk = helpers.http_request("GET", f"{cge_server.base_url}/api/runs/{run_id}/export/html?lang=uk").text
    html_en = helpers.http_request("GET", f"{cge_server.base_url}/api/runs/{run_id}/export/html?lang=en").text
    assert _CYRILLIC_RE.search(md_uk) and _CYRILLIC_RE.search(html_uk)
    assert md_uk != md_en and html_uk != html_en
    browser_page.assert_clean()


def test_t3_p06_v180_atg_and_evidence_graph_sha256_preserved(
    cge_server: Any,
    repo_lock_snapshot: Any,
    repo_root: Path,
) -> None:
    catalog = _catalog_items(cge_server.base_url)
    atg = _find_entry(catalog, "tests/test_v180_atg.py")
    ev = _find_entry(catalog, "tests/test_evidence_graph_auditor.py")

    run_id = _start_run(cge_server.base_url, test_ids=[atg["id"], ev["id"]], mode="standard", timeout_sec=60)
    run = _wait_run_terminal(cge_server.base_url, run_id, timeout=90.0)
    assert run["status"] == "completed"
    statuses = {r["test_id"]: r["execution_status"] for r in run["results"]}
    assert statuses[atg["id"]] == "PASSED"
    assert statuses[ev["id"]] == "PASSED"

    repo_lock_snapshot.verify()
    ev_check = helpers.verify_evidence_graph_pairs(repo_root)
    assert ev_check["ok"] is True and ev_check["total_pairs"] == 20 and ev_check["mismatches"] == []


@pytest.mark.installer
@pytest.mark.slow
def test_t3_p07_installer_to_doctor_catalog_run_report(
    installer_guard: Path,
    repo_root: Path,
    tmp_path: Path,
) -> None:
    fake_home, env = _make_installer_env(tmp_path, repo_root)
    inst = subprocess.run(
        ["bash", str(installer_guard)],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert inst.returncode == 0, f"install.sh failed:\n{inst.stdout[-1500:]}\n{inst.stderr[-1500:]}"

    launcher = fake_home / ".local" / "bin" / "cge-bench"
    assert launcher.is_file() and os.access(launcher, os.X_OK)

    doc = helpers.run_cli(["doctor"], env=env, executable=str(launcher), timeout=60.0)
    cat = helpers.run_cli(["catalog"], env=env, executable=str(launcher), timeout=60.0)
    assert doc.returncode == 0, doc.stderr
    assert cat.returncode == 0 and "192" in cat.stdout

    run_proc = helpers.run_cli(["run", "--mode", "fast"], env=env, executable=str(launcher), timeout=180.0)
    assert run_proc.returncode == 0, f"CLI run failed:\n{run_proc.stdout[-1000:]}\n{run_proc.stderr[-1000:]}"

    out_dir = tmp_path / "p07_report_bundle"
    rep_proc = helpers.run_cli(["report", "latest", "--out", str(out_dir)], env=env, executable=str(launcher), timeout=60.0)
    assert rep_proc.returncode == 0, f"CLI report failed:\n{rep_proc.stdout}\n{rep_proc.stderr}"
    exported = list(out_dir.glob("*"))
    assert any(p.suffix == ".json" for p in exported)
    assert any(p.suffix == ".md" for p in exported)
    assert any(p.suffix == ".html" for p in exported)


def test_t3_p08_register_restart_persistence(
    start_cge_server: Callable[..., Any],
    synthetic_hf_model_dir: Callable[..., Path],
) -> None:
    model_dir = synthetic_hf_model_dir("p08_persist_llama", arch="llama")
    port_a = helpers.free_port()
    srv1 = start_cge_server(port=port_a)
    model_id = _register_local(srv1.base_url, model_dir, "P08-Persistent-Model")
    srv1.stop()

    port_b = helpers.free_port()
    assert port_b != port_a
    srv2 = start_cge_server(port=port_b)
    listing = helpers.http_request("GET", f"{srv2.base_url}/api/models").json()
    items = listing if isinstance(listing, list) else listing.get("models", [])
    found = [m for m in items if m.get("model_id") == model_id]
    assert len(found) == 1 and found[0]["display_name"] == "P08-Persistent-Model"


def test_t3_p09_model_delete_updates_matcher_preserves_history(
    cge_server: Any,
    synthetic_hf_model_dir: Callable[..., Path],
) -> None:
    model_dir = synthetic_hf_model_dir("p09_del_llama", arch="llama")
    model_id = _register_local(cge_server.base_url, model_dir, "P09-Transient-Model")
    catalog = _catalog_items(cge_server.base_url)
    target = _find_entry(catalog, "tests/test_experiment_registry_invariants.py")

    run_id = _start_run(cge_server.base_url, model_ids=[model_id], test_ids=[target["id"]], mode="fast")
    run = _wait_run_terminal(cge_server.base_url, run_id)
    assert run["status"] == "completed"

    del_resp = helpers.http_request("DELETE", f"{cge_server.base_url}/api/models/{model_id}")
    assert del_resp.status in (200, 204), f"DELETE failed: {del_resp.status} {del_resp.text[:200]}"
    listing = helpers.http_request("GET", f"{cge_server.base_url}/api/models").json()
    items = listing if isinstance(listing, list) else listing.get("models", [])
    assert all(m.get("model_id") != model_id for m in items)

    match_after = helpers.http_request("POST", f"{cge_server.base_url}/api/match", json_body={"model_ids": [model_id]})
    assert match_after.status in (200, 400, 404, 422)
    hist = helpers.http_request("GET", f"{cge_server.base_url}/api/runs/{run_id}")
    assert hist.status == 200 and hist.json()["run_id"] == run_id
    for fmt in ("json", "md", "html"):
        assert helpers.http_request("GET", f"{cge_server.base_url}/api/runs/{run_id}/export/{fmt}").status == 200


@pytest.mark.playwright
def test_t3_p10_two_axis_counts_consistent_across_layers(
    cge_server: Any,
    browser_page: Any,
) -> None:
    catalog = _catalog_items(cge_server.base_url)
    pytest_ok = _find_entry(catalog, "tests/test_experiment_registry_invariants.py")
    stub = _find_entry(catalog, "scripts/run_mem_reader_benchmark.py")

    run_id = _start_run(cge_server.base_url, test_ids=[pytest_ok["id"], stub["id"]], mode="fast")
    run = _wait_run_terminal(cge_server.base_url, run_id)
    summary = run["summary"]

    page = browser_page.page
    page.goto(f"{cge_server.base_url}/#arena", wait_until="networkidle")
    ui_selectors.by_testid(page, ui_selectors.run_history_item(run_id)).click()
    page.wait_for_timeout(400)

    ui_pass = _parse_first_int(ui_selectors.by_testid(page, ui_selectors.RESULTS_PASS_COUNT).inner_text())
    ui_stub = _parse_first_int(ui_selectors.by_testid(page, ui_selectors.RESULTS_STUB_COUNT).inner_text())
    assert ui_pass == int(summary.get("passed", summary.get("execution_passed", 0)))
    assert ui_stub == int(summary.get("stub_excluded", summary.get("stubs", 0)))

    svg_count = ui_selectors.by_testid(page, ui_selectors.CHART_VERDICT_STACKED).locator("svg").count()
    assert svg_count >= 1
    md_text = helpers.http_request("GET", f"{cge_server.base_url}/api/runs/{run_id}/export/md?lang=en").text
    html_text = helpers.http_request("GET", f"{cge_server.base_url}/api/runs/{run_id}/export/html?lang=en").text
    assert str(ui_pass) in md_text and str(ui_pass) in html_text
    assert str(ui_stub) in md_text and str(ui_stub) in html_text
    browser_page.assert_clean()


@pytest.mark.playwright
def test_t3_p11_caveats_propagate_runner_ui_and_report(
    cge_server: Any,
    browser_page: Any,
) -> None:
    catalog = _catalog_items(cge_server.base_url)
    caveat_paths = (
        "scripts/run_mem13_selective_reader.py",
        "scripts/run_stage29_mem_gold_leakage_audit.py",
        "scripts/run_cge_umb01_universal_benchmark.py",
        "scripts/run_cge_umb02_hard_ood_rome_ttt.py",
        "scripts/run_fgl11c_sparsity_matched_sae.py",
        "scripts/run_stage21c_naturalistic_negation.py",
        "scripts/run_stage34_geo12_quantization_transfer.py",
    )
    for rel in caveat_paths:
        entry = _find_entry(catalog, rel)
        assert entry.get("caveat_codes"), f"Catalog entry missing caveat_codes: {rel}"

    stage21c = _find_entry(catalog, "scripts/run_stage21c_naturalistic_negation.py")
    run_id = _start_run(cge_server.base_url, test_ids=[stage21c["id"]], mode="fast", timeout_sec=45)
    run = _wait_run_terminal(cge_server.base_url, run_id)
    res = run["results"][0]
    assert res["caveat_codes"], "Runner result dropped caveat_codes for Stage 21c"

    page = browser_page.page
    page.goto(f"{cge_server.base_url}/#arena", wait_until="networkidle")
    ui_selectors.by_testid(page, ui_selectors.run_history_item(run_id)).click()
    badge = ui_selectors.by_testid(page, ui_selectors.result_caveat_badge(stage21c["id"]))
    badge.wait_for(state="visible", timeout=15_000)
    assert badge.inner_text().strip() != ""
    caveat_panel = ui_selectors.by_testid(page, ui_selectors.ANALYSIS_CAVEATS_LIST).inner_text()
    assert caveat_panel.strip() != ""

    md_text = helpers.http_request("GET", f"{cge_server.base_url}/api/runs/{run_id}/export/md?lang=uk").text
    html_text = helpers.http_request("GET", f"{cge_server.base_url}/api/runs/{run_id}/export/html?lang=en").text
    assert any(code in md_text for code in res["caveat_codes"])
    assert any(code in html_text for code in res["caveat_codes"])
    browser_page.assert_clean()


def test_t3_p12_midbatch_cancel_partial_and_clean_retry(cge_server: Any) -> None:
    catalog = _catalog_items(cge_server.base_url)
    batch = [
        _find_entry(catalog, p)["id"]
        for p in (
            "tests/test_v180_atg.py",
            "tests/test_morblm_modular_runtime.py",
            "tests/test_repo_consistency.py",
            "tests/test_experiment_registry_invariants.py",
            "tests/test_evidence_graph_auditor.py",
        )
    ]
    run1_id = _start_run(cge_server.base_url, test_ids=batch, mode="standard", timeout_sec=60)
    time.sleep(0.15)
    helpers.http_request("POST", f"{cge_server.base_url}/api/runs/{run1_id}/cancel")
    run1 = _wait_run_terminal(cge_server.base_url, run1_id, timeout=30.0)
    assert run1["status"] in ("cancelled", "completed")

    fast_id = _find_entry(catalog, "tests/test_experiment_registry_invariants.py")["id"]
    run2_id = _start_run(cge_server.base_url, test_ids=[fast_id], mode="fast", timeout_sec=30)
    assert run2_id != run1_id
    run2 = _wait_run_terminal(cge_server.base_url, run2_id, timeout=30.0)
    assert run2["status"] == "completed"
    # Confirm run 1 remained untouched.
    run1_after = helpers.http_request("GET", f"{cge_server.base_url}/api/runs/{run1_id}").json()
    assert run1_after["status"] == run1["status"]


def test_t3_p13_owner_dry_run_then_real_upload_matches_manifest(
    start_cge_server: Callable[..., Any],
    mock_github: mock_servers.MockGitHubServer,
) -> None:
    mock_github.register_token(_TOK_OWNER, "owner_app_token")
    srv = start_cge_server({"CGE_GITHUB_API_URL": mock_github.base_url})
    _set_token(srv.base_url, _TOK_OWNER)

    catalog = _catalog_items(srv.base_url)
    target = _find_entry(catalog, "tests/test_experiment_registry_invariants.py")
    run_id = _start_run(srv.base_url, test_ids=[target["id"]], mode="fast")
    _wait_run_terminal(srv.base_url, run_id)

    dry = helpers.http_request(
        "POST",
        f"{srv.base_url}/api/runs/{run_id}/upload",
        json_body={"branch": "benchmark-results", "dry_run": True},
    )
    assert dry.status == 200, f"dry_run failed: {dry.status} {dry.text[:200]}"
    planned_paths = sorted(p.lstrip("/") for p in dry.json().get("files", dry.json().get("planned_files", [])))
    assert planned_paths, f"dry_run returned no planned paths: {dry.json()}"
    assert [r for r in mock_github.requests if r.method in ("PUT", "POST")] == []

    real = helpers.http_request(
        "POST",
        f"{srv.base_url}/api/runs/{run_id}/upload",
        json_body={"branch": "benchmark-results", "dry_run": False},
    )
    assert real.status == 200, f"Real upload failed: {real.status} {real.text[:200]}"
    actual_paths = sorted(mock_github.put_files("benchmark-results").keys())
    assert actual_paths == planned_paths, f"Uploaded paths {actual_paths} != dry_run planned {planned_paths}"
    mock_github.assert_no_main_writes()


@pytest.mark.playwright
def test_t3_p14_token_lifecycle_none_nonowner_owner_clear(
    start_cge_server: Callable[..., Any],
    mock_github: mock_servers.MockGitHubServer,
    browser_page: Any,
) -> None:
    mock_github.register_token(_TOK_NON_OWNER, "non_owner_readonly")
    mock_github.register_token(_TOK_OWNER, "owner_app_token")
    srv = start_cge_server({"CGE_GITHUB_API_URL": mock_github.base_url})
    page = browser_page.page

    # 1. None
    st0 = helpers.http_request("GET", f"{srv.base_url}/api/github/status").json()
    assert st0["authenticated"] is False and st0["is_owner"] is False
    page.goto(f"{srv.base_url}/#arena", wait_until="networkidle")
    assert ui_selectors.by_testid(page, ui_selectors.GITHUB_UPLOAD_LOCKED_BANNER).is_visible()

    # 2. Non-owner
    _set_token(srv.base_url, _TOK_NON_OWNER)
    st1 = helpers.http_request("GET", f"{srv.base_url}/api/github/status").json()
    assert st1["authenticated"] is True and st1["is_owner"] is False
    page.reload(wait_until="networkidle")
    assert ui_selectors.by_testid(page, ui_selectors.GITHUB_UPLOAD_LOCKED_BANNER).is_visible()

    # 3. Owner
    _set_token(srv.base_url, _TOK_OWNER)
    st2 = helpers.http_request("GET", f"{srv.base_url}/api/github/status").json()
    assert st2["authenticated"] is True and st2["is_owner"] is True
    page.reload(wait_until="networkidle")
    assert not ui_selectors.by_testid(page, ui_selectors.GITHUB_UPLOAD_LOCKED_BANNER).is_visible()

    # 4. Clear
    _set_token(srv.base_url, "")
    st3 = helpers.http_request("GET", f"{srv.base_url}/api/github/status").json()
    assert st3["authenticated"] is False and st3["is_owner"] is False
    page.reload(wait_until="networkidle")
    assert ui_selectors.by_testid(page, ui_selectors.GITHUB_UPLOAD_LOCKED_BANNER).is_visible()
    browser_page.assert_clean()
