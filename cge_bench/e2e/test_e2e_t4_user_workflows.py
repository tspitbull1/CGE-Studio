"""Tier 4 E2E tests: complete real-world end-user workflows (W01, W02, W02b, W03-W09).

Covers 10 complete end-to-end user journeys (``@pytest.mark.tier4``).
Zero module-level imports of ``cge_bench`` or optional third-party packages.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import pytest

import helpers
import mock_servers
import ui_selectors

pytestmark = pytest.mark.tier4

_TOK_OWNER = "e2e-mock-t4-owner-001"
_TOK_GUEST = "e2e-mock-t4-guest-002"
_LIVE_MODEL_CANDIDATE = "sshleifer/tiny-gpt2"
_POSITIVE_VERDICTS = frozenset({"POSITIVE_SUPPORTED", "POSITIVE_PASS"})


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


def _start_run(
    base_url: str,
    *,
    model_ids: Sequence[str] = (),
    test_ids: Sequence[str] = (),
    mode: str = "fast",
    timeout_sec: int = 60,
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


def _wait_run_terminal(base_url: str, run_id: str, *, timeout: float = 120.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        resp = helpers.http_request("GET", f"{base_url}/api/runs/{run_id}", timeout=10.0)
        assert resp.status == 200
        last = resp.json()
        if last.get("status") in ("completed", "cancelled", "failed"):
            return last
        time.sleep(0.3)
    raise AssertionError(f"Run {run_id} did not finish in {timeout}s; last={last.get('status')}")


def _assert_svg_non_zero(page: Any, testid: str, *, timeout_sec: float = 15.0) -> None:
    svg = ui_selectors.by_testid(page, testid).locator("svg").first
    deadline = time.monotonic() + timeout_sec
    last_box: dict[str, float] | None = None
    while time.monotonic() < deadline:
        try:
            svg.wait_for(state="visible", timeout=2_000)
            last_box = svg.bounding_box()
            if last_box is not None and last_box["width"] > 0 and last_box["height"] > 0:
                return
        except Exception:
            pass
        page.wait_for_timeout(100)
    raise AssertionError(f"SVG {testid} has empty bbox: {last_box}")


def _verify_local_exports(base_url: str, run_id: str) -> dict[str, str]:
    j_resp = helpers.http_request("GET", f"{base_url}/api/runs/{run_id}/export/json")
    m_resp = helpers.http_request("GET", f"{base_url}/api/runs/{run_id}/export/md?lang=uk")
    h_resp = helpers.http_request("GET", f"{base_url}/api/runs/{run_id}/export/html?lang=uk")
    assert j_resp.status == 200 and m_resp.status == 200 and h_resp.status == 200
    parsed = j_resp.json()
    assert parsed.get("run_id") == run_id
    assert parsed.get("manifest_sha256")
    assert helpers.find_external_urls_in_html(h_resp.text) == []
    return {"json": j_resp.text, "md": m_resp.text, "html": h_resp.text}


def _set_token(base_url: str, token: str) -> None:
    resp = helpers.http_request("POST", f"{base_url}/api/github/token", json_body={"token": token}, timeout=15.0)
    assert resp.status == 200


# ---------------------------------------------------------------------------
# W01: Fresh Linux Install & Uninstall Lifecycle
# ---------------------------------------------------------------------------
@pytest.mark.installer
@pytest.mark.slow
def test_t4_w01_fresh_linux_install_and_uninstall(
    installer_guard: Path,
    repo_root: Path,
    tmp_path: Path,
    repo_lock_snapshot: Any,
) -> None:
    fake_home = tmp_path / "w01_home"
    fake_home.mkdir()
    env = helpers.build_isolated_env(
        tmp_path / "w01_env",
        repo_root=repo_root,
        extra_env={
            "HOME": str(fake_home),
            "XDG_DATA_HOME": str(fake_home / ".local" / "share"),
            "XDG_CACHE_HOME": str(fake_home / ".cache"),
            "XDG_CONFIG_HOME": str(fake_home / ".config"),
            "CGE_BENCH_HOME": None,
        },
    )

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
    venv_dir = fake_home / ".local" / "share" / "cge-bench" / "venv"
    assert launcher.is_file() and os.access(launcher, os.X_OK)
    assert venv_dir.is_dir()

    doc = helpers.run_cli(["doctor"], env=env, executable=str(launcher), timeout=60.0)
    cat = helpers.run_cli(["catalog"], env=env, executable=str(launcher), timeout=60.0)
    assert doc.returncode == 0 and cat.returncode == 0 and "192" in cat.stdout

    run_p = helpers.run_cli(["run", "--mode", "fast"], env=env, executable=str(launcher), timeout=180.0)
    assert run_p.returncode == 0, f"W01 run failed:\n{run_p.stderr[-1000:]}"
    bundle_dir = tmp_path / "w01_exports"
    rep_p = helpers.run_cli(["report", "latest", "--out", str(bundle_dir)], env=env, executable=str(launcher), timeout=60.0)
    assert rep_p.returncode == 0
    assert any(p.suffix == ".json" for p in bundle_dir.iterdir())
    assert any(p.suffix == ".md" for p in bundle_dir.iterdir())
    assert any(p.suffix == ".html" for p in bundle_dir.iterdir())

    uninst = subprocess.run(
        ["bash", str(installer_guard), "--uninstall"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert uninst.returncode == 0, f"--uninstall failed:\n{uninst.stderr}"
    assert not launcher.exists(), "Launcher remained after --uninstall"
    assert not venv_dir.exists(), "Venv directory remained after --uninstall"
    repo_lock_snapshot.verify()


# ---------------------------------------------------------------------------
# W02: Live HuggingFace 2-Window Flow (80+ Real Tests)
# ---------------------------------------------------------------------------
@pytest.mark.playwright
@pytest.mark.live_model
@pytest.mark.slow
def test_t4_w02_live_hf_two_window_80plus_tests(
    live_model_guard: None,
    require_hf_deps: None,
    cge_server: Any,
    browser_page: Any,
) -> None:
    page = browser_page.page
    page.goto(f"{cge_server.base_url}/#models", wait_until="networkidle")
    ui_selectors.by_testid(page, ui_selectors.HARDWARE_PANEL).wait_for(state="visible", timeout=15_000)

    dl_resp = helpers.http_request(
        "POST",
        f"{cge_server.base_url}/api/models/download",
        json_body={"repo_id": _LIVE_MODEL_CANDIDATE},
        timeout=30.0,
    )
    assert dl_resp.status in (200, 201, 202), f"Live HF download start failed: {dl_resp.status} {dl_resp.text[:300]}"
    job_id = dl_resp.json()["job_id"]
    events = helpers.read_sse_events(
        f"{cge_server.base_url}/api/models/downloads/{job_id}/events",
        timeout=180.0,
        stop_events={"complete", "completed", "error", "cancelled"},
    )
    assert events, "No SSE events received from live HF download"
    assert events[-1].event in ("complete", "completed"), f"Download did not complete: {events[-1]}"

    models_resp = helpers.http_request("GET", f"{cge_server.base_url}/api/models").json()
    models = models_resp if isinstance(models_resp, list) else models_resp.get("models", [])
    assert models, "Downloaded live HF model missing from library"
    passport = models[0]
    model_id = passport["model_id"]
    assert passport["supports_hooks"] is True and passport["supports_logits"] is True

    match_payload = helpers.http_request(
        "POST", f"{cge_server.base_url}/api/match", json_body={"model_ids": [model_id]}
    ).json()
    dec_map = _decisions_map(match_payload)
    compatible_ids = [tid for tid, d in dec_map.items() if d.get("compatible")]
    assert len(compatible_ids) >= 80, f"Expected >= 80 compatible CGE-Studio tests for live HF model, got {len(compatible_ids)}"

    page.reload(wait_until="networkidle")
    ui_selectors.by_testid(page, ui_selectors.model_select(model_id)).click()
    ui_selectors.by_testid(page, ui_selectors.GOTO_ARENA_BTN).click()
    ui_selectors.by_testid(page, ui_selectors.WINDOW_ARENA).wait_for(state="visible", timeout=15_000)

    run_id = _start_run(cge_server.base_url, model_ids=[model_id], test_ids=compatible_ids, mode="fast", timeout_sec=120)
    run = _wait_run_terminal(cge_server.base_url, run_id, timeout=360.0)
    assert run["status"] == "completed"
    assert len(run["results"]) >= 80

    page.reload(wait_until="networkidle")
    ui_selectors.by_testid(page, ui_selectors.run_history_item(run_id)).click()
    _assert_svg_non_zero(page, ui_selectors.CHART_VERDICT_STACKED)
    _assert_svg_non_zero(page, ui_selectors.CHART_FAMILY_HEATMAP)
    _verify_local_exports(cge_server.base_url, run_id)
    browser_page.assert_clean()


# ---------------------------------------------------------------------------
# W02b: Offline Synthetic HF 2-Window UX Companion
# ---------------------------------------------------------------------------
@pytest.mark.playwright
def test_t4_w02b_offline_synthetic_hf_two_window_ux(
    cge_server: Any,
    browser_page: Any,
    synthetic_hf_model_dir: Callable[..., Path],
) -> None:
    model_dir = synthetic_hf_model_dir("w02b_offline_llama", arch="llama")
    page = browser_page.page
    page.goto(f"{cge_server.base_url}/", wait_until="networkidle")
    ui_selectors.by_testid(page, ui_selectors.WINDOW_MODELS).wait_for(state="visible", timeout=15_000)
    assert ui_selectors.by_testid(page, ui_selectors.LANG_TOGGLE_UK).get_attribute("aria-pressed") == "true"

    ui_selectors.by_testid(page, ui_selectors.LOCAL_PATH_INPUT).fill(str(model_dir))
    ui_selectors.by_testid(page, ui_selectors.LOCAL_NAME_INPUT).fill("W02b-Offline-Llama")
    ui_selectors.by_testid(page, ui_selectors.LOCAL_REGISTER_SUBMIT).click()

    models_list: list[dict[str, Any]] = []
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        raw = helpers.http_request("GET", f"{cge_server.base_url}/api/models").json()
        models_list = raw if isinstance(raw, list) else raw.get("models", [])
        if models_list:
            break
        time.sleep(0.25)
    assert models_list, "Model registration via Window 1 UI did not persist"
    model_id = models_list[0]["model_id"]

    ui_selectors.by_testid(page, ui_selectors.model_select(model_id)).wait_for(state="visible", timeout=15_000)
    ui_selectors.by_testid(page, ui_selectors.model_select(model_id)).click()
    page.wait_for_timeout(400)
    ui_selectors.by_testid(page, ui_selectors.GOTO_ARENA_BTN).click()
    ui_selectors.by_testid(page, ui_selectors.WINDOW_ARENA).wait_for(state="visible", timeout=15_000)

    match_map = _decisions_map(
        helpers.http_request("POST", f"{cge_server.base_url}/api/match", json_body={"model_ids": [model_id]}).json()
    )
    compat_count = sum(1 for d in match_map.values() if d.get("compatible"))
    assert compat_count >= 40, f"Expected >= 40 compatible tests offline, got {compat_count}"

    catalog = _catalog_items(cge_server.base_url)
    fast_ids = [
        _find_entry(catalog, p)["id"]
        for p in (
            "tests/test_experiment_registry_invariants.py",
            "tests/test_morblm_modular_runtime.py",
            "scripts/run_stage21c_naturalistic_negation.py",
            "scripts/run_mem_reader_benchmark.py",
        )
    ]
    run_id = _start_run(cge_server.base_url, model_ids=[model_id], test_ids=fast_ids, mode="fast")
    run = _wait_run_terminal(cge_server.base_url, run_id)
    assert run["status"] == "completed"

    page.reload(wait_until="networkidle")
    ui_selectors.by_testid(page, ui_selectors.run_history_item(run_id)).click()
    _assert_svg_non_zero(page, ui_selectors.CHART_VERDICT_STACKED)
    _assert_svg_non_zero(page, ui_selectors.CHART_COMPARISON_BARS)
    _assert_svg_non_zero(page, ui_selectors.CHART_FAMILY_HEATMAP)
    assert ui_selectors.by_testid(page, ui_selectors.ANALYSIS_EXECUTIVE_SUMMARY).inner_text().strip() != ""
    _verify_local_exports(cge_server.base_url, run_id)
    browser_page.assert_clean()


# ---------------------------------------------------------------------------
# W03: Dual-Model Comparison
# ---------------------------------------------------------------------------
@pytest.mark.playwright
def test_t4_w03_dual_model_comparison(
    cge_server: Any,
    browser_page: Any,
    synthetic_hf_model_dir: Callable[..., Path],
) -> None:
    llama_dir = synthetic_hf_model_dir("w03_llama", arch="llama", num_layers=2, hidden_size=32)
    gpt2_dir = synthetic_hf_model_dir("w03_gpt2", arch="gpt2", num_layers=2, hidden_size=32)
    id_a = _register_local(cge_server.base_url, llama_dir, "W03-Llama-A")
    id_b = _register_local(cge_server.base_url, gpt2_dir, "W03-GPT2-B")

    page = browser_page.page
    page.goto(f"{cge_server.base_url}/#models", wait_until="networkidle")
    ui_selectors.by_testid(page, ui_selectors.model_select(id_a)).click()
    ui_selectors.by_testid(page, ui_selectors.model_select(id_b)).click()
    page.wait_for_timeout(300)
    assert "2" in ui_selectors.by_testid(page, ui_selectors.COMPARE_SELECTED_COUNT).inner_text()

    catalog = _catalog_items(cge_server.base_url)
    fast_ids = [
        _find_entry(catalog, p)["id"]
        for p in (
            "tests/test_experiment_registry_invariants.py",
            "scripts/run_stage21c_naturalistic_negation.py",
        )
    ]
    run_id = _start_run(cge_server.base_url, model_ids=[id_a, id_b], test_ids=fast_ids, mode="fast")
    run = _wait_run_terminal(cge_server.base_url, run_id)
    assert run["status"] == "completed"
    assert run.get("analysis_uk") and run.get("analysis_en")
    for r in run["results"]:
        assert r["model_id"] is None
        assert r["compared_model_ids"] == []
    by_model = run["summary"]["by_model"]
    assert list(by_model.keys()) == ["no_llm"]
    assert by_model["no_llm"]["total"] == 2
    assert by_model["no_llm"]["avg_throughput_tok_s"] is None
    assert run["analysis_en"]["head_to_head"] is not None
    assert run["analysis_en"]["head_to_head"]["model_a_id"] == id_a
    assert run["analysis_en"]["head_to_head"]["model_b_id"] == id_b

    ui_selectors.by_testid(page, ui_selectors.GOTO_ARENA_BTN).click()
    with page.expect_response(lambda resp: f"/api/runs/{run_id}" in resp.url and resp.status == 200):
        ui_selectors.by_testid(page, ui_selectors.run_history_item(run_id)).click()
    _assert_svg_non_zero(page, ui_selectors.CHART_COMPARISON_BARS)
    exports = _verify_local_exports(cge_server.base_url, run_id)
    assert "W03-Llama-A" in exports["md"] and "W03-GPT2-B" in exports["md"]
    browser_page.assert_clean()


# ---------------------------------------------------------------------------
# W04: Owner tspitbull1 Auto-Upload to benchmark-results
# ---------------------------------------------------------------------------
@pytest.mark.playwright
def test_t4_w04_owner_auto_upload_benchmark_results(
    start_cge_server: Callable[..., Any],
    mock_github: mock_servers.MockGitHubServer,
    browser_page: Any,
) -> None:
    mock_github.register_token(_TOK_OWNER, "owner_app_token")
    srv = start_cge_server({"CGE_GITHUB_API_URL": mock_github.base_url})
    _set_token(srv.base_url, _TOK_OWNER)

    page = browser_page.page
    page.goto(f"{srv.base_url}/#arena", wait_until="networkidle")
    assert not ui_selectors.by_testid(page, ui_selectors.GITHUB_UPLOAD_LOCKED_BANNER).is_visible()
    assert ui_selectors.by_testid(page, ui_selectors.AUTO_UPLOAD_TOGGLE).is_enabled()

    catalog = _catalog_items(srv.base_url)
    target = _find_entry(catalog, "tests/test_experiment_registry_invariants.py")
    run_id = _start_run(srv.base_url, test_ids=[target["id"]], mode="fast", auto_upload=True)
    run = _wait_run_terminal(srv.base_url, run_id)
    assert run["status"] == "completed"
    assert (run.get("github_upload") or {}).get("status") == "uploaded"
    assert "benchmark-results" in mock_github.branches

    uploaded = mock_github.put_files("benchmark-results")
    assert uploaded, "Zero files uploaded to benchmark-results"
    for path_key, raw in uploaded.items():
        text = raw.decode("utf-8")
        if path_key.endswith(".json"):
            parsed = json.loads(text)
            assert isinstance(parsed, (dict, list))
        mock_github.assert_no_token_leak(_TOK_OWNER, text)

    # Confirm manifest SHA-256 matches local export JSON manifest when present.
    local_json = helpers.http_request("GET", f"{srv.base_url}/api/runs/{run_id}/export/json").json()
    for path_key, raw in uploaded.items():
        if path_key.endswith("run.json") or path_key.endswith(f"{run_id}.json"):
            remote_json = json.loads(raw.decode("utf-8"))
            assert remote_json.get("manifest_sha256") == local_json.get("manifest_sha256")
            break
    # Verify git blob SHA-1 integrity for every uploaded file record.
    for path_key, rec in mock_github.file_records("benchmark-results").items():
        expected_blob = hashlib.sha1(f"blob {len(rec.raw_bytes)}\x00".encode("ascii") + rec.raw_bytes).hexdigest()
        assert rec.blob_sha == expected_blob, f"Blob SHA mismatch on {path_key}"

    mock_github.assert_no_main_writes()
    mock_github.assert_no_token_leak(_TOK_OWNER, json.dumps(run), srv.read_logs())
    browser_page.assert_clean()


# ---------------------------------------------------------------------------
# W05: Universal Non-Owner Experience
# ---------------------------------------------------------------------------
@pytest.mark.playwright
def test_t4_w05_universal_non_owner_full_workflow(
    start_cge_server: Callable[..., Any],
    mock_github: mock_servers.MockGitHubServer,
    browser_page: Any,
    synthetic_hf_model_dir: Callable[..., Path],
) -> None:
    mock_github.register_token(_TOK_GUEST, "non_owner_readonly")
    srv = start_cge_server({"CGE_GITHUB_API_URL": mock_github.base_url})
    model_dir = synthetic_hf_model_dir("w05_guest_llama", arch="llama")
    model_id = _register_local(srv.base_url, model_dir, "W05-Guest-Model")

    catalog = _catalog_items(srv.base_url)
    target = _find_entry(catalog, "tests/test_experiment_registry_invariants.py")
    run_id = _start_run(srv.base_url, model_ids=[model_id], test_ids=[target["id"]], mode="fast")
    run = _wait_run_terminal(srv.base_url, run_id)
    assert run["status"] == "completed" and run.get("analysis_uk") and run.get("analysis_en")

    _set_token(srv.base_url, _TOK_GUEST)
    page = browser_page.page
    page.goto(f"{srv.base_url}/#arena", wait_until="networkidle")
    with page.expect_response(lambda resp: f"/api/runs/{run_id}" in resp.url and resp.status == 200):
        ui_selectors.by_testid(page, ui_selectors.run_history_item(run_id)).click()
    _assert_svg_non_zero(page, ui_selectors.CHART_VERDICT_STACKED)
    assert ui_selectors.by_testid(page, ui_selectors.GITHUB_UPLOAD_LOCKED_BANNER).is_visible()
    assert ui_selectors.by_testid(page, ui_selectors.GITHUB_UPLOAD_BTN).is_disabled()
    assert ui_selectors.by_testid(page, ui_selectors.EXPORT_JSON_BTN).is_enabled()
    assert ui_selectors.by_testid(page, ui_selectors.EXPORT_MD_BTN).is_enabled()
    assert ui_selectors.by_testid(page, ui_selectors.EXPORT_HTML_BTN).is_enabled()

    up = helpers.http_request("POST", f"{srv.base_url}/api/runs/{run_id}/upload", json_body={"branch": "benchmark-results"})
    assert up.status == 403
    assert mock_github.put_files("benchmark-results") == {}
    _verify_local_exports(srv.base_url, run_id)
    mock_github.assert_no_token_leak(_TOK_GUEST, up.text)
    browser_page.assert_clean()


# ---------------------------------------------------------------------------
# W06: Headless SSH CLI Workflow (DISPLAY unset)
# ---------------------------------------------------------------------------
def test_t4_w06_headless_ssh_cli_workflow(
    require_cli: None,
    require_server: None,
    require_server_deps: None,
    isolated_env: dict[str, str],
    repo_root: Path,
    tmp_path: Path,
) -> None:
    env = dict(isolated_env)
    env.pop("DISPLAY", None)
    env["BROWSER"] = "/bin/false"

    doc = helpers.run_cli(["doctor"], env=env, timeout=30.0)
    cat = helpers.run_cli(["catalog"], env=env, timeout=30.0)
    mods = helpers.run_cli(["models"], env=env, timeout=30.0)
    assert doc.returncode == 0, doc.stderr
    assert cat.returncode == 0 and "192" in cat.stdout
    assert mods.returncode == 0, mods.stderr

    run_p = helpers.run_cli(["run", "--mode", "fast"], env=env, timeout=180.0)
    assert run_p.returncode == 0, f"headless run failed:\n{run_p.stderr[-1000:]}"

    out_uk = tmp_path / "w06_uk"
    out_en = tmp_path / "w06_en"
    rep_uk = helpers.run_cli(["report", "latest", "--lang", "uk", "--out", str(out_uk)], env=env, timeout=60.0)
    rep_en = helpers.run_cli(["report", "latest", "--lang", "en", "--out", str(out_en)], env=env, timeout=60.0)
    assert rep_uk.returncode == 0 and rep_en.returncode == 0
    assert list(out_uk.glob("*.html")) and list(out_en.glob("*.html"))

    port = helpers.free_port()
    proc = subprocess.Popen(
        [sys.executable, "-m", "cge_bench.cli", "serve", "--host", "127.0.0.1", "--port", str(port), "--no-browser"],
        cwd=str(repo_root),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        health = helpers.wait_for_http(f"http://127.0.0.1:{port}/api/health", timeout=20.0, process=proc)
        assert health.status == 200
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)


# ---------------------------------------------------------------------------
# W07: Evidence Graph & SHA-256 Lock Preservation
# ---------------------------------------------------------------------------
def test_t4_w07_evidence_graph_and_sha256_lock_preservation(
    cge_server: Any,
    repo_lock_snapshot: Any,
    repo_root: Path,
) -> None:
    for rel, expected in helpers.DEFAULT_LOCKED_FILES.items():
        actual = helpers.compute_sha256(repo_root / rel)
        assert actual == expected, f"Pre-run canonical lock mismatch for {rel}: {actual} != {expected}"

    catalog = _catalog_items(cge_server.base_url)
    ids = [
        _find_entry(catalog, p)["id"]
        for p in (
            "tests/test_v180_atg.py",
            "tests/test_evidence_graph_auditor.py",
            "tests/test_experiment_registry_invariants.py",
            "scripts/run_stage21c_naturalistic_negation.py",
        )
    ]
    run_id = _start_run(cge_server.base_url, test_ids=ids, mode="standard", timeout_sec=60)
    run = _wait_run_terminal(cge_server.base_url, run_id, timeout=120.0)
    assert run["status"] == "completed"
    for r in run["results"]:
        assert r["execution_status"] == "PASSED", f"Unexpected status in W07: {r['test_id']} -> {r['execution_status']}"

    ev_check = helpers.verify_evidence_graph_pairs(repo_root)
    assert ev_check["ok"] is True
    assert ev_check["total_pairs"] == 20
    assert ev_check["mismatches"] == []
    assert ev_check["verdict_counts"] == {"SUPPORTED": 12, "INCONCLUSIVE": 5, "FALSIFIED": 3}
    repo_lock_snapshot.verify()


# ---------------------------------------------------------------------------
# W08: Honest Caveat & Anti-Inflation Propagation (UK & EN)
# ---------------------------------------------------------------------------
def test_t4_w08_honest_caveat_and_stub_propagation_uk_en(
    cge_server: Any,
    require_catalog: None,
    require_reporting: None,
    repo_root: Path,
) -> None:
    registry = importlib.import_module("cge_bench.catalog.registry_data")
    verdicts = importlib.import_module("cge_bench.catalog.verdicts")
    analyzer = importlib.import_module("cge_bench.reporting.analyzer")
    schemas = importlib.import_module("cge_bench.schemas")
    hw_mod = importlib.import_module("cge_bench.llm.hardware")

    by_path = {str(e.path).replace("\\", "/"): e for e in registry.load_catalog(repo_root)}
    recorded_cases = (
        ("scripts/run_mem13_selective_reader.py", "reports/mem/MEM13_Selective_Reader_Coverage_Risk.json", "INCONCLUSIVE"),
        ("scripts/run_stage29_mem_gold_leakage_audit.py", "reports/mem/Stage29_MEM_Gold_Leakage_Audit.json", "NEGATIVE_FALSIFIED"),
        ("scripts/run_cge_umb01_universal_benchmark.py", "reports/benchmark/CGE_UMB01_Universal_Benchmark.json", None),
        ("scripts/run_cge_umb02_hard_ood_rome_ttt.py", "reports/benchmark/CGE_UMB02_Hard_OOD_ROME_TTT.json", "NEGATIVE_FALSIFIED"),
        ("scripts/run_fgl11c_sparsity_matched_sae.py", "reports/fgl/FGL11c_Sparsity_Matched_SAE.json", None),
        ("scripts/run_stage21c_naturalistic_negation.py", "reports/semantic/Stage21c_Naturalistic_Negation_OOD.json", None),
        ("scripts/run_stage34_geo12_quantization_transfer.py", "reports/quant/Stage34_GEO12_Quantization_Transfer.json", None),
    )

    results = []
    now_iso = "2026-12-27T00:00:00Z"
    all_caveat_codes: set[str] = set()
    for script_rel, report_rel, expected_verdict in recorded_cases:
        entry = by_path[script_rel]
        assert entry.caveat_codes, f"Missing caveat_codes on {script_rel}"
        all_caveat_codes.update(entry.caveat_codes)
        payload = json.loads((repo_root / report_rel).read_text(encoding="utf-8"))
        exec_st, sci_v, raw_v, rule, oracle_flag = verdicts.extract_verdict(entry, 0, "", "", payload, None)
        if expected_verdict is not None:
            assert sci_v.value == expected_verdict, f"{script_rel}: expected {expected_verdict}, got {sci_v.value}"
        if "run_stage29" in script_rel:
            assert oracle_flag is True or "oracle" in (entry.caveat_notes_en + entry.caveat_notes_uk).lower()
        results.append(
            schemas.TestRunResult(
                run_id="w08-audit",
                test_id=entry.id,
                execution_mode="native",
                execution_status=exec_st,
                scientific_verdict=sci_v,
                verdict_raw=raw_v,
                verdict_rule=rule,
                oracle_ceiling_flag=oracle_flag,
                caveat_codes=list(entry.caveat_codes),
                started_at=now_iso,
                finished_at=now_iso,
            )
        )

    stub_entry = by_path["scripts/run_mem_reader_benchmark.py"]
    s_exec, s_verdict, s_raw, s_rule, s_oracle = verdicts.extract_verdict(
        stub_entry, 0, "PASS", "", {"overall_verdict": "PASS"}, None
    )
    assert s_exec.value == "EXCLUDED_STUB" and s_verdict.value == "STUB_EXCLUDED"
    results.append(
        schemas.TestRunResult(
            run_id="w08-audit",
            test_id=stub_entry.id,
            execution_mode="incompatible",
            execution_status=s_exec,
            scientific_verdict=s_verdict,
            verdict_raw=s_raw,
            verdict_rule=s_rule,
            oracle_ceiling_flag=s_oracle,
            caveat_codes=list(stub_entry.caveat_codes),
            started_at=now_iso,
            finished_at=now_iso,
        )
    )

    env_profile = hw_mod.probe_environment(repo_root=repo_root)
    run_obj = schemas.BenchmarkRun(
        run_id="w08-audit",
        created_at=now_iso,
        finished_at=now_iso,
        status="completed",
        repo_commit=env_profile.repo_commit,
        repo_version=env_profile.repo_version,
        environment=env_profile,
        results=results,
    )
    uk_blob = json.dumps(analyzer.generate_analysis(run_obj, lang="uk"), ensure_ascii=False)
    en_blob = json.dumps(analyzer.generate_analysis(run_obj, lang="en"), ensure_ascii=False)
    for code in all_caveat_codes:
        assert code in uk_blob, f"Caveat {code!r} missing from UK analysis"
        assert code in en_blob, f"Caveat {code!r} missing from EN analysis"

    # Also verify live execution via API never inflates Stage 21c caveats or stub verdict.
    cat_api = _catalog_items(cge_server.base_url)
    api_s21c = _find_entry(cat_api, "scripts/run_stage21c_naturalistic_negation.py")
    api_stub = _find_entry(cat_api, "scripts/run_mem_reader_benchmark.py")
    live_id = _start_run(cge_server.base_url, test_ids=[api_s21c["id"], api_stub["id"]], mode="fast")
    live_run = _wait_run_terminal(cge_server.base_url, live_id)
    live_by_id = {r["test_id"]: r for r in live_run["results"]}
    assert live_by_id[api_stub["id"]]["scientific_verdict"] == "STUB_EXCLUDED"
    assert live_by_id[api_stub["id"]]["scientific_verdict"] not in _POSITIVE_VERDICTS
    assert live_by_id[api_s21c["id"]]["caveat_codes"]


# ---------------------------------------------------------------------------
# W09: Cancel, Server Restart & Recovery
# ---------------------------------------------------------------------------
@pytest.mark.playwright
def test_t4_w09_cancel_restart_recovery_and_retry(
    start_cge_server: Callable[..., Any],
    browser_page: Any,
    synthetic_hf_model_dir: Callable[..., Path],
) -> None:
    model_dir = synthetic_hf_model_dir("w09_recover_llama", arch="llama")
    port_a = helpers.free_port()
    srv1 = start_cge_server(port=port_a)
    model_id = _register_local(srv1.base_url, model_dir, "W09-Recovery-Model")

    catalog = _catalog_items(srv1.base_url)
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
    run1_id = _start_run(srv1.base_url, model_ids=[model_id], test_ids=batch, mode="standard", timeout_sec=60)

    page = browser_page.page
    page.goto(f"{srv1.base_url}/#arena", wait_until="networkidle")
    cancel_btn = ui_selectors.by_testid(page, ui_selectors.CANCEL_RUN_BTN)
    if cancel_btn.is_visible() and cancel_btn.is_enabled():
        cancel_btn.click()
    else:
        helpers.http_request("POST", f"{srv1.base_url}/api/runs/{run1_id}/cancel")
    run1 = _wait_run_terminal(srv1.base_url, run1_id, timeout=30.0)
    assert run1["status"] in ("cancelled", "completed")
    srv1.stop()

    port_b = helpers.free_port()
    assert port_b != port_a
    srv2 = start_cge_server(port=port_b)
    page.goto(f"{srv2.base_url}/#models", wait_until="networkidle")
    ui_selectors.by_testid(page, ui_selectors.model_card(model_id)).wait_for(state="visible", timeout=15_000)

    ui_selectors.by_testid(page, ui_selectors.NAV_WINDOW_ARENA).click()
    ui_selectors.by_testid(page, ui_selectors.run_history_item(run1_id)).wait_for(state="visible", timeout=15_000)

    fast_id = _find_entry(catalog, "tests/test_experiment_registry_invariants.py")["id"]
    run2_id = _start_run(srv2.base_url, model_ids=[model_id], test_ids=[fast_id], mode="fast")
    assert run2_id != run1_id
    run2 = _wait_run_terminal(srv2.base_url, run2_id, timeout=60.0)
    assert run2["status"] == "completed"
    _verify_local_exports(srv2.base_url, run2_id)
    browser_page.assert_clean()
