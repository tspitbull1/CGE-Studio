"""Tier 1 E2E tests: UI/SVG (6), Reports/Exports (6), GH Owner (6), Non-Owner (5), Installer (5).

Strictly opaque-box against ``PROJECT.md`` and ``TEST_INFRA.md`` public contracts.
Zero module-level imports of optional or unbuilt packages so repo-wide CI collection
remains green.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

import helpers
import mock_servers
import ui_selectors

OWNER_TOKEN = "tok-owner-app"
OWNER_UPLOAD_TOKEN = "tok-owner-upload"
OWNER_STORE_TOKEN = "tok-secret-store-0600"
OWNER_AUTO_TOKEN = "tok-owner-auto"
NON_OWNER_TOKEN = "tok-non-owner"
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _unwrap_list(payload: Any, keys: tuple[str, ...]) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in keys:
            if isinstance(payload.get(key), list):
                return payload[key]
    raise AssertionError(f"Expected list or dict containing one of {keys}, got {type(payload).__name__}: {str(payload)[:250]}")


def _catalog_by_path(base_url: str, timeout: int) -> dict[str, dict[str, Any]]:
    resp = helpers.http_request("GET", f"{base_url}/api/catalog", timeout=timeout)
    assert resp.status == 200, f"GET /api/catalog failed ({resp.status}): {resp.text[:300]}"
    return {e["path"]: e for e in _unwrap_list(resp.json(), ("entries", "items", "tests", "catalog"))}


def _start_and_wait_run(
    base_url: str,
    test_ids: list[str],
    *,
    timeout: int = 60,
    auto_upload: bool = False,
) -> dict[str, Any]:
    start_resp = helpers.http_request(
        "POST",
        f"{base_url}/api/runs",
        json_body={"test_ids": test_ids, "model_ids": [], "mode": "fast", "auto_upload": auto_upload},
        timeout=timeout,
    )
    assert start_resp.status in (200, 201, 202), f"POST /api/runs failed ({start_resp.status}): {start_resp.text[:400]}"
    run_id = start_resp.json().get("run_id") or start_resp.json().get("id")
    assert run_id and isinstance(run_id, str)
    deadline = time.monotonic() + max(60, timeout)
    last_state: dict[str, Any] = {}
    while time.monotonic() < deadline:
        resp = helpers.http_request("GET", f"{base_url}/api/runs/{run_id}", timeout=min(10.0, timeout))
        assert resp.status == 200, f"GET /api/runs/{run_id} failed ({resp.status}): {resp.text[:300]}"
        last_state = resp.json()
        if last_state.get("status") in ("completed", "failed", "cancelled"):
            return last_state
        time.sleep(0.25)
    raise TimeoutError(f"Run {run_id} timed out; last status={last_state.get('status')}")


def _open_run_in_arena(page: Any, base_url: str, run_id: str) -> None:
    page.goto(f"{base_url}/#arena", wait_until="domcontentloaded")
    ui_selectors.by_testid(page, ui_selectors.WINDOW_ARENA).wait_for(state="visible")
    item = ui_selectors.by_testid(page, ui_selectors.run_history_item(run_id))
    item.wait_for(state="visible")
    item.click()


def _installer_env(home_dir: Path) -> dict[str, str]:
    env = helpers.build_isolated_env(home_dir / "e2e_support")
    home_dir.mkdir(parents=True, exist_ok=True)
    xdg_data = home_dir / ".local" / "share"
    xdg_cache = home_dir / ".cache"
    xdg_config = home_dir / ".config"
    local_bin = home_dir / ".local" / "bin"
    for d in (xdg_data, xdg_cache, xdg_config, local_bin):
        d.mkdir(parents=True, exist_ok=True)
    env["HOME"] = str(home_dir)
    env["XDG_DATA_HOME"] = str(xdg_data)
    env["XDG_CACHE_HOME"] = str(xdg_cache)
    env["XDG_CONFIG_HOME"] = str(xdg_config)
    env["CGE_BENCH_HOME"] = str(xdg_data / "cge-bench")
    env["PATH"] = f"{local_bin}{os.pathsep}{env['PATH']}"
    return env


def _discover_installer_flags(help_text: str) -> dict[str, bool]:
    return {
        "has_dry_run": "--dry-run" in help_text,
        "has_uninstall": "--uninstall" in help_text,
        "has_repo": "--repo" in help_text or "--source" in help_text,
    }


@pytest.fixture(scope="module")
def _installed_prefix(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory, repo_root: Path) -> dict[str, Any]:
    script = repo_root / "cge_bench" / "install.sh"
    if not script.is_file():
        pytest.skip(f"Installer script not present yet: {script}")
    enabled = bool(request.config.getoption("--run-installer")) or os.getenv("CGE_E2E_INSTALLER") == "1"
    if not enabled:
        pytest.skip("installer E2E test skipped; pass --run-installer or set CGE_E2E_INSTALLER=1")

    base_dir = tmp_path_factory.mktemp("cge_bench_install_ro")
    home_dir = base_dir / "home"
    env = _installer_env(home_dir)
    proc = subprocess.run(
        ["bash", str(script)],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, f"install.sh failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
    return {"home": home_dir, "env": env, "script": script, "launcher": home_dir / ".local" / "bin" / "cge-bench"}


# ---------------------------------------------------------------------------
# Group 1: Web SPA UI & Inline SVG Charts (6 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
@pytest.mark.playwright
def test_t1_ui_loads_two_windows_uk_default_no_cdn(cge_server: Any, browser_page: Any) -> None:
    page = browser_page.page
    page.goto(f"{cge_server.base_url}/", wait_until="networkidle")

    header = ui_selectors.by_testid(page, ui_selectors.APP_HEADER)
    header.wait_for(state="visible")
    assert ui_selectors.by_testid(page, ui_selectors.NAV_WINDOW_MODELS).is_visible()
    assert ui_selectors.by_testid(page, ui_selectors.NAV_WINDOW_ARENA).is_visible()
    assert ui_selectors.by_testid(page, ui_selectors.WINDOW_MODELS).is_visible()
    assert ui_selectors.by_testid(page, ui_selectors.LANG_TOGGLE_UK).get_attribute("aria-pressed") == "true"

    ui_selectors.by_testid(page, ui_selectors.NAV_WINDOW_ARENA).click()
    ui_selectors.by_testid(page, ui_selectors.WINDOW_ARENA).wait_for(state="visible")
    assert page.url.endswith("#arena")
    browser_page.assert_clean()


@pytest.mark.tier1
@pytest.mark.playwright
def test_t1_ui_bilingual_uk_en_toggle_updates_labels(cge_server: Any, browser_page: Any) -> None:
    page = browser_page.page
    page.goto(f"{cge_server.base_url}/", wait_until="networkidle")

    uk_btn = ui_selectors.by_testid(page, ui_selectors.LANG_TOGGLE_UK)
    en_btn = ui_selectors.by_testid(page, ui_selectors.LANG_TOGGLE_EN)
    nav_models = ui_selectors.by_testid(page, ui_selectors.NAV_WINDOW_MODELS)

    uk_text = nav_models.inner_text().strip()
    assert uk_btn.get_attribute("aria-pressed") == "true"
    assert uk_text

    en_btn.click()
    assert en_btn.get_attribute("aria-pressed") == "true"
    assert uk_btn.get_attribute("aria-pressed") == "false"
    en_text = nav_models.inner_text().strip()
    assert en_text and en_text != uk_text, f"Expected locale switch to change label ({uk_text!r} vs {en_text!r})"

    uk_btn.click()
    assert uk_btn.get_attribute("aria-pressed") == "true"
    assert nav_models.inner_text().strip() == uk_text
    browser_page.assert_clean()


@pytest.mark.tier1
@pytest.mark.playwright
def test_t1_ui_window1_hardware_and_presets_render(cge_server: Any, browser_page: Any) -> None:
    page = browser_page.page
    page.goto(f"{cge_server.base_url}/#models", wait_until="networkidle")

    ui_selectors.by_testid(page, ui_selectors.HARDWARE_PANEL).wait_for(state="visible")
    for tid in (
        ui_selectors.HW_CPU,
        ui_selectors.HW_RAM,
        ui_selectors.HW_DISK,
        ui_selectors.HW_GPU,
        ui_selectors.HW_ASSETS,
    ):
        el = ui_selectors.by_testid(page, tid)
        el.wait_for(state="visible")
        assert el.inner_text().strip(), f"Hardware field {tid} rendered empty"

    preset_list = ui_selectors.by_testid(page, ui_selectors.PRESET_LIST)
    preset_list.wait_for(state="visible")
    preset_cards = preset_list.locator('[data-testid^="preset-card-"]')
    assert preset_cards.count() >= 1, "Expected at least one preset card in Window 1"
    browser_page.assert_clean()


@pytest.mark.tier1
@pytest.mark.playwright
def test_t1_ui_window1_register_local_and_select_for_arena(
    cge_server: Any,
    browser_page: Any,
    synthetic_hf_model_dir: Any,
) -> None:
    llama_dir = synthetic_hf_model_dir("ui_local_llama", arch="llama")
    page = browser_page.page
    page.goto(f"{cge_server.base_url}/#models", wait_until="networkidle")

    ui_selectors.by_testid(page, ui_selectors.LOCAL_PATH_INPUT).fill(str(llama_dir))
    ui_selectors.by_testid(page, ui_selectors.LOCAL_NAME_INPUT).fill("UI Local Llama")
    ui_selectors.by_testid(page, ui_selectors.LOCAL_REGISTER_SUBMIT).click()

    library = ui_selectors.by_testid(page, ui_selectors.MODEL_LIBRARY)
    library.locator('[data-testid^="model-card-"]').first.wait_for(state="visible")
    assert "UI Local Llama" in library.inner_text()

    sel_control = library.locator('[data-testid^="model-select-"]').first
    if sel_control.count() > 0:
        is_checked = sel_control.is_checked() if sel_control.get_attribute("type") == "checkbox" else sel_control.get_attribute("aria-pressed") == "true"
        if not is_checked:
            sel_control.click()

    bar = ui_selectors.by_testid(page, ui_selectors.COMPARE_SUMMARY_BAR)
    bar.wait_for(state="visible")
    sel_count_text = ui_selectors.by_testid(page, ui_selectors.COMPARE_SELECTED_COUNT).inner_text()
    compat_count_text = ui_selectors.by_testid(page, ui_selectors.COMPARE_COMPATIBLE_COUNT).inner_text()
    sel_match = re.search(r"\d+", sel_count_text)
    compat_match = re.search(r"\d+", compat_count_text)
    assert sel_match is not None, f"Expected numeric selected count, got {sel_count_text!r}"
    assert compat_match is not None, f"Expected numeric compatible count, got {compat_count_text!r}"
    assert int(sel_match.group(0)) >= 1
    assert int(compat_match.group(0)) > 0

    ui_selectors.by_testid(page, ui_selectors.GOTO_ARENA_BTN).click()
    ui_selectors.by_testid(page, ui_selectors.WINDOW_ARENA).wait_for(state="visible")
    ui_selectors.by_testid(page, ui_selectors.MATCH_TABLE).wait_for(state="visible")
    assert page.locator('[data-testid^="match-row-"]').count() >= 1
    browser_page.assert_clean()


@pytest.mark.tier1
@pytest.mark.playwright
def test_t1_ui_window2_run_renders_two_axis_cards_and_svg_charts(
    cge_server: Any,
    browser_page: Any,
    e2e_timeout: int,
) -> None:
    by_path = _catalog_by_path(cge_server.base_url, e2e_timeout)
    run = _start_and_wait_run(
        cge_server.base_url,
        [
            by_path["tests/test_evidence_graph_auditor.py"]["id"],
            by_path["scripts/run_mem_reader_benchmark.py"]["id"],
        ],
        timeout=e2e_timeout,
    )
    assert run["status"] == "completed"

    page = browser_page.page
    _open_run_in_arena(page, cge_server.base_url, run["run_id"])
    ui_selectors.by_testid(page, ui_selectors.RESULTS_SUMMARY_CARDS).wait_for(state="visible")
    for card_id in (
        ui_selectors.RESULTS_PASS_COUNT,
        ui_selectors.RESULTS_POSITIVE_COUNT,
        ui_selectors.RESULTS_STUB_COUNT,
    ):
        assert ui_selectors.by_testid(page, card_id).inner_text().strip()

    ui_selectors.by_testid(page, ui_selectors.RESULTS_TABLE).wait_for(state="visible")
    assert page.locator('[data-testid^="result-row-"]').count() == 2

    for chart_id in (
        ui_selectors.CHART_VERDICT_STACKED,
        ui_selectors.CHART_COMPARISON_BARS,
        ui_selectors.CHART_FAMILY_HEATMAP,
    ):
        container = ui_selectors.by_testid(page, chart_id)
        container.wait_for(state="visible")
        svg = container.locator("svg").first
        svg.wait_for(state="visible")
        box = svg.bounding_box()
        assert box is not None and box["width"] > 0 and box["height"] > 0, f"Chart {chart_id} SVG has zero bbox: {box}"
    browser_page.assert_clean()


@pytest.mark.tier1
@pytest.mark.playwright
def test_t1_ui_window2_result_drawer_and_analysis_panel(
    cge_server: Any,
    browser_page: Any,
    e2e_timeout: int,
) -> None:
    by_path = _catalog_by_path(cge_server.base_url, e2e_timeout)
    target_id = by_path["tests/test_evidence_graph_auditor.py"]["id"]
    run = _start_and_wait_run(cge_server.base_url, [target_id], timeout=e2e_timeout)
    assert run["status"] == "completed"

    page = browser_page.page
    _open_run_in_arena(page, cge_server.base_url, run["run_id"])
    ui_selectors.by_testid(page, ui_selectors.ANALYSIS_PANEL).wait_for(state="visible")
    exec_summary = ui_selectors.by_testid(page, ui_selectors.ANALYSIS_EXECUTIVE_SUMMARY)
    assert exec_summary.inner_text().strip()

    toggle = ui_selectors.by_testid(page, ui_selectors.result_drawer_toggle(target_id))
    toggle.wait_for(state="visible")
    toggle.click()
    drawer = ui_selectors.by_testid(page, ui_selectors.result_drawer(target_id))
    drawer.wait_for(state="visible")
    assert drawer.inner_text().strip()

    for btn_id in (ui_selectors.EXPORT_JSON_BTN, ui_selectors.EXPORT_MD_BTN, ui_selectors.EXPORT_HTML_BTN):
        btn = ui_selectors.by_testid(page, btn_id)
        assert btn.is_visible() and btn.is_enabled()
    browser_page.assert_clean()


# ---------------------------------------------------------------------------
# Group 2: Automated Analysis Reports & Local Exports (6 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_report_analysis_uk_and_en_structure(cge_server: Any, e2e_timeout: int) -> None:
    by_path = _catalog_by_path(cge_server.base_url, e2e_timeout)
    run = _start_and_wait_run(
        cge_server.base_url,
        [
            by_path["tests/test_evidence_graph_auditor.py"]["id"],
            by_path["scripts/run_mem_reader_benchmark.py"]["id"],
        ],
        timeout=e2e_timeout,
    )
    assert run["status"] == "completed"
    uk = run.get("analysis_uk")
    en = run.get("analysis_en")
    assert isinstance(uk, dict) and uk, "Missing analysis_uk on completed run"
    assert isinstance(en, dict) and en, "Missing analysis_en on completed run"
    assert uk != en, "analysis_uk and analysis_en must be localized distinctly"
    for lang_name, obj in (("uk", uk), ("en", en)):
        serialized = json.dumps(obj, ensure_ascii=False)
        assert len(serialized) > 80, f"analysis_{lang_name} looks too thin: {obj}"
        assert any("summary" in k.lower() for k in obj), f"analysis_{lang_name} missing summary field: {list(obj)}"
        assert any("recommend" in k.lower() for k in obj), f"analysis_{lang_name} missing recommendations field: {list(obj)}"


@pytest.mark.tier1
def test_t1_report_export_json_valid_and_sha256_manifest(cge_server: Any, e2e_timeout: int) -> None:
    by_path = _catalog_by_path(cge_server.base_url, e2e_timeout)
    run = _start_and_wait_run(cge_server.base_url, [by_path["tests/test_repo_consistency.py"]["id"]], timeout=e2e_timeout)
    resp = helpers.http_request("GET", f"{cge_server.base_url}/api/runs/{run['run_id']}/export/json", timeout=e2e_timeout)
    assert resp.status == 200, f"JSON export failed ({resp.status}): {resp.text[:300]}"
    exported = resp.json()
    assert exported["run_id"] == run["run_id"]
    assert isinstance(exported["results"], list) and len(exported["results"]) == 1
    assert isinstance(exported["summary"], dict)
    assert isinstance(exported["environment"], dict)
    assert HEX64_RE.match(str(exported["manifest_sha256"]))
    assert exported["manifest_sha256"] == run["manifest_sha256"]


@pytest.mark.tier1
def test_t1_report_export_markdown_uk_and_en_bilingual(cge_server: Any, e2e_timeout: int) -> None:
    by_path = _catalog_by_path(cge_server.base_url, e2e_timeout)
    run = _start_and_wait_run(cge_server.base_url, [by_path["tests/test_evidence_graph_auditor.py"]["id"]], timeout=e2e_timeout)
    md_uk = helpers.http_request("GET", f"{cge_server.base_url}/api/runs/{run['run_id']}/export/md?lang=uk", timeout=e2e_timeout)
    md_en = helpers.http_request("GET", f"{cge_server.base_url}/api/runs/{run['run_id']}/export/md?lang=en", timeout=e2e_timeout)
    assert md_uk.status == 200 and md_en.status == 200
    for md in (md_uk.text, md_en.text):
        assert "#" in md, "Markdown export missing heading"
        assert run["run_id"] in md
        assert len(md) > 120
        helpers.assert_no_raw_xss(md)


@pytest.mark.tier1
def test_t1_report_export_html_standalone_offline_no_cdn(cge_server: Any, e2e_timeout: int) -> None:
    by_path = _catalog_by_path(cge_server.base_url, e2e_timeout)
    run = _start_and_wait_run(cge_server.base_url, [by_path["tests/test_evidence_graph_auditor.py"]["id"]], timeout=e2e_timeout)
    resp = helpers.http_request("GET", f"{cge_server.base_url}/api/runs/{run['run_id']}/export/html", timeout=e2e_timeout)
    assert resp.status == 200
    assert "text/html" in (resp.header("content-type", "") or "").lower()
    html = resp.text
    assert "<html" in html.lower()
    assert run["run_id"] in html
    assert helpers.find_external_urls_in_html(html) == [], f"HTML export references external URLs: {helpers.find_external_urls_in_html(html)}"
    helpers.assert_no_raw_xss(html, allow_inline_script=False)


@pytest.mark.tier1
def test_t1_report_distinguishes_passed_vs_positive_and_stub(cge_server: Any, e2e_timeout: int) -> None:
    by_path = _catalog_by_path(cge_server.base_url, e2e_timeout)
    run = _start_and_wait_run(
        cge_server.base_url,
        [
            by_path["tests/test_evidence_graph_auditor.py"]["id"],
            by_path["scripts/run_mem_reader_benchmark.py"]["id"],
        ],
        timeout=e2e_timeout,
    )
    exported_json = helpers.http_request("GET", f"{cge_server.base_url}/api/runs/{run['run_id']}/export/json", timeout=e2e_timeout).json()
    exported_md = helpers.http_request("GET", f"{cge_server.base_url}/api/runs/{run['run_id']}/export/md", timeout=e2e_timeout).text

    by_test = {r["test_id"]: r for r in exported_json["results"]}
    stub_id = by_path["scripts/run_mem_reader_benchmark.py"]["id"]
    assert by_test[stub_id]["execution_status"] == "EXCLUDED_STUB"
    assert by_test[stub_id]["scientific_verdict"] == "STUB_EXCLUDED"
    assert "STUB_EXCLUDED" in exported_md or "EXCLUDED_STUB" in exported_md


@pytest.mark.tier1
def test_t1_cli_report_command_exports_bundle(
    require_cli: None,
    cge_server: Any,
    isolated_env: dict[str, str],
    repo_root: Path,
    tmp_path: Path,
    e2e_timeout: int,
) -> None:
    by_path = _catalog_by_path(cge_server.base_url, e2e_timeout)
    run = _start_and_wait_run(cge_server.base_url, [by_path["tests/test_repo_consistency.py"]["id"]], timeout=e2e_timeout)
    out_dir = tmp_path / "export_bundle"
    out_dir.mkdir(parents=True, exist_ok=True)

    help_proc = helpers.run_cli(["report", "--help"], env=isolated_env, cwd=repo_root, timeout=e2e_timeout)
    assert help_proc.returncode == 0
    help_text = f"{help_proc.stdout}\n{help_proc.stderr}"

    args = ["report", run["run_id"]]
    for out_flag in ("--out-dir", "--output-dir", "--out", "-o"):
        if out_flag in help_text:
            args.extend([out_flag, str(out_dir)])
            break

    proc = helpers.run_cli(args, env=isolated_env, cwd=repo_root, timeout=e2e_timeout)
    assert proc.returncode == 0, f"CLI report failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    exported_files = [p for p in out_dir.rglob("*") if p.is_file()]
    if exported_files:
        exts = {p.suffix.lower() for p in exported_files}
        assert exts & {".json", ".md", ".html"}, f"Expected JSON/MD/HTML exports in {out_dir}, found {[p.name for p in exported_files]}"
    else:
        assert run["run_id"] in proc.stdout and len(proc.stdout) > 80


# ---------------------------------------------------------------------------
# Group 3: Owner-Only GitHub Upload (`tspitbull1`, `353578039`) (6 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_github_status_owner_app_token_empty_scopes_accepted(
    start_cge_server: Any,
    mock_github: Any,
    e2e_timeout: int,
) -> None:
    mock_github.register_token(OWNER_TOKEN, "owner_app_token")
    handle = start_cge_server(
        env_overrides={
            "CGE_GITHUB_API_URL": mock_github.base_url,
            "GITHUB_TOKEN": OWNER_TOKEN,
        }
    )
    resp = helpers.http_request("GET", f"{handle.base_url}/api/github/status", timeout=e2e_timeout)
    assert resp.status == 200
    status = resp.json()
    assert status["authenticated"] is True
    assert status["login"] == mock_servers.OWNER_LOGIN
    assert status["user_id"] == mock_servers.OWNER_ID
    assert status["has_push_permission"] is True
    assert status["is_owner"] is True
    assert status["target_repo"] == mock_servers.TARGET_REPO
    assert status["target_branch"] == mock_servers.DEFAULT_RESULTS_BRANCH
    helpers.assert_no_secret_leak(OWNER_TOKEN, resp.text, handle.read_logs(), label="owner_token")


@pytest.mark.tier1
def test_t1_github_status_owner_case_insensitive_login(
    start_cge_server: Any,
    mock_github: Any,
    e2e_timeout: int,
) -> None:
    tok = "tok-owner-case"
    mock_github.register_token(tok, "owner_case_variant")
    handle = start_cge_server(
        env_overrides={
            "CGE_GITHUB_API_URL": mock_github.base_url,
            "GITHUB_TOKEN": tok,
        }
    )
    resp = helpers.http_request("GET", f"{handle.base_url}/api/github/status", timeout=e2e_timeout)
    assert resp.status == 200
    status = resp.json()
    assert status["authenticated"] is True
    assert status["user_id"] == mock_servers.OWNER_ID
    assert status["has_push_permission"] is True
    assert status["is_owner"] is True
    helpers.assert_no_secret_leak(tok, resp.text, label="owner_case_token")


@pytest.mark.tier1
def test_t1_github_token_endpoint_stores_0600_and_never_echoes_secret(
    start_cge_server: Any,
    mock_github: Any,
    isolated_env: dict[str, str],
    e2e_timeout: int,
) -> None:
    mock_github.register_token(OWNER_STORE_TOKEN, "owner_app_token")
    handle = start_cge_server(env_overrides={"CGE_GITHUB_API_URL": mock_github.base_url})

    save_resp = helpers.http_request(
        "POST",
        f"{handle.base_url}/api/github/token",
        json_body={"token": OWNER_STORE_TOKEN},
        timeout=e2e_timeout,
    )
    assert save_resp.status == 200, f"POST /api/github/token failed ({save_resp.status}): {save_resp.text[:300]}"
    helpers.assert_no_secret_leak(OWNER_STORE_TOKEN, save_resp.text, handle.read_logs(), label="stored_token")

    status_resp = helpers.http_request("GET", f"{handle.base_url}/api/github/status", timeout=e2e_timeout)
    assert status_resp.status == 200
    assert status_resp.json()["is_owner"] is True
    helpers.assert_no_secret_leak(OWNER_STORE_TOKEN, status_resp.text, label="status_after_save")

    token_files: list[Path] = []
    for root_key in ("XDG_CONFIG_HOME", "CGE_BENCH_HOME", "XDG_DATA_HOME"):
        root_dir = Path(isolated_env[root_key])
        if root_dir.is_dir():
            for f in root_dir.rglob("*"):
                if f.is_file():
                    try:
                        if OWNER_STORE_TOKEN in f.read_text(encoding="utf-8", errors="ignore"):
                            token_files.append(f)
                    except OSError:
                        continue
    assert token_files, "Expected token file stored inside isolated XDG config/data dir"
    for tf in token_files:
        mode = tf.stat().st_mode & 0o777
        assert (mode & 0o077) == 0, f"Stored GitHub token file {tf} has overly permissive mode {oct(mode)} (expected 0o600)"

    clear_resp = helpers.http_request(
        "POST",
        f"{handle.base_url}/api/github/token",
        json_body={"token": ""},
        timeout=e2e_timeout,
    )
    assert clear_resp.status == 200
    after_clear = helpers.http_request("GET", f"{handle.base_url}/api/github/status", timeout=e2e_timeout).json()
    assert after_clear["authenticated"] is False
    assert after_clear["is_owner"] is False


@pytest.mark.tier1
def test_t1_github_upload_dry_run_makes_zero_writes(
    start_cge_server: Any,
    mock_github: Any,
    e2e_timeout: int,
) -> None:
    mock_github.register_token(OWNER_TOKEN, "owner_app_token")
    handle = start_cge_server(
        env_overrides={
            "CGE_GITHUB_API_URL": mock_github.base_url,
            "GITHUB_TOKEN": OWNER_TOKEN,
        }
    )
    by_path = _catalog_by_path(handle.base_url, e2e_timeout)
    run = _start_and_wait_run(handle.base_url, [by_path["tests/test_repo_consistency.py"]["id"]], timeout=e2e_timeout)

    resp = helpers.http_request(
        "POST",
        f"{handle.base_url}/api/runs/{run['run_id']}/upload",
        json_body={"branch": "benchmark-results", "dry_run": True},
        timeout=e2e_timeout,
    )
    assert resp.status == 200, f"Dry-run upload failed ({resp.status}): {resp.text[:400]}"
    body = resp.json()
    assert body.get("dry_run") is True
    assert not any(r.method in ("PUT", "POST", "PATCH") for r in mock_github.requests), "Dry-run must make zero GitHub write requests"
    assert mock_github.put_files("benchmark-results") == {}
    mock_github.assert_no_main_writes()
    mock_github.assert_no_token_leak(OWNER_TOKEN, resp.text, handle.read_logs())


@pytest.mark.tier1
def test_t1_github_upload_owner_contents_api_to_benchmark_results(
    start_cge_server: Any,
    mock_github: Any,
    e2e_timeout: int,
) -> None:
    mock_github.register_token(OWNER_UPLOAD_TOKEN, "owner_app_token")
    handle = start_cge_server(
        env_overrides={
            "CGE_GITHUB_API_URL": mock_github.base_url,
            "GITHUB_TOKEN": OWNER_UPLOAD_TOKEN,
        }
    )
    by_path = _catalog_by_path(handle.base_url, e2e_timeout)
    run = _start_and_wait_run(handle.base_url, [by_path["tests/test_evidence_graph_auditor.py"]["id"]], timeout=e2e_timeout)

    resp = helpers.http_request(
        "POST",
        f"{handle.base_url}/api/runs/{run['run_id']}/upload",
        json_body={"branch": "benchmark-results", "dry_run": False},
        timeout=e2e_timeout,
    )
    assert resp.status == 200, f"Owner upload failed ({resp.status}): {resp.text[:400]}"
    mock_github.assert_no_main_writes()
    assert mock_github.branches["main"] == mock_servers.MAIN_SEED_SHA
    uploaded = mock_github.put_files("benchmark-results")
    assert uploaded, "Expected files uploaded to benchmark-results branch via Contents API"
    json_files = {p: raw for p, raw in uploaded.items() if p.endswith(".json")}
    assert json_files, f"Expected JSON report artifact in uploaded files: {sorted(uploaded)}"
    for path, raw in json_files.items():
        parsed = json.loads(raw.decode("utf-8"))
        assert isinstance(parsed, dict), f"Uploaded JSON {path} is not a dict"
    decoded_texts = [raw.decode("utf-8", errors="ignore") for raw in uploaded.values()]
    mock_github.assert_no_token_leak(OWNER_UPLOAD_TOKEN, resp.text, handle.read_logs(), *decoded_texts)


@pytest.mark.tier1
def test_t1_github_upload_owner_auto_upload_flag_on_run(
    start_cge_server: Any,
    mock_github: Any,
    e2e_timeout: int,
) -> None:
    mock_github.register_token(OWNER_AUTO_TOKEN, "owner_app_token")
    handle = start_cge_server(
        env_overrides={
            "CGE_GITHUB_API_URL": mock_github.base_url,
            "GITHUB_TOKEN": OWNER_AUTO_TOKEN,
        }
    )
    by_path = _catalog_by_path(handle.base_url, e2e_timeout)
    run = _start_and_wait_run(
        handle.base_url,
        [by_path["tests/test_evidence_graph_auditor.py"]["id"]],
        timeout=e2e_timeout,
        auto_upload=True,
    )
    assert run["status"] == "completed"
    upload_meta = run.get("github_upload")
    assert isinstance(upload_meta, dict) and upload_meta, f"Expected github_upload metadata after auto_upload=True: {run}"
    assert mock_github.put_files("benchmark-results"), "Expected auto_upload to upload files to benchmark-results"
    mock_github.assert_no_main_writes()
    mock_github.assert_no_token_leak(OWNER_AUTO_TOKEN, json.dumps(upload_meta), handle.read_logs())


# ---------------------------------------------------------------------------
# Group 4: Universal Non-Owner Experience (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_non_owner_unauthenticated_status_reports_not_owner(
    start_cge_server: Any,
    mock_github: Any,
    e2e_timeout: int,
) -> None:
    handle = start_cge_server(env_overrides={"CGE_GITHUB_API_URL": mock_github.base_url})
    resp = helpers.http_request("GET", f"{handle.base_url}/api/github/status", timeout=e2e_timeout)
    assert resp.status == 200
    status = resp.json()
    assert status["authenticated"] is False
    assert status["is_owner"] is False
    assert status["login"] is None
    assert status["has_push_permission"] is False
    assert status["auth_source"] == "none"


@pytest.mark.tier1
def test_t1_non_owner_upload_returns_403_zero_puts(
    start_cge_server: Any,
    mock_github: Any,
    e2e_timeout: int,
) -> None:
    mock_github.register_token(NON_OWNER_TOKEN, "non_owner_with_push")
    handle = start_cge_server(
        env_overrides={
            "CGE_GITHUB_API_URL": mock_github.base_url,
            "GITHUB_TOKEN": NON_OWNER_TOKEN,
        }
    )
    by_path = _catalog_by_path(handle.base_url, e2e_timeout)
    run = _start_and_wait_run(handle.base_url, [by_path["tests/test_repo_consistency.py"]["id"]], timeout=e2e_timeout)

    resp = helpers.http_request(
        "POST",
        f"{handle.base_url}/api/runs/{run['run_id']}/upload",
        json_body={"branch": "benchmark-results", "dry_run": False},
        timeout=e2e_timeout,
    )
    assert resp.status == 403, f"Non-owner upload MUST return HTTP 403, got {resp.status}: {resp.text[:300]}"
    assert not any(r.method in ("PUT", "POST", "PATCH") for r in mock_github.requests), "Non-owner upload issued GitHub writes!"
    assert mock_github.put_files("benchmark-results") == {}
    mock_github.assert_no_token_leak(NON_OWNER_TOKEN, resp.text, handle.read_logs())


@pytest.mark.tier1
@pytest.mark.playwright
def test_t1_non_owner_ui_shows_locked_banner_and_exports_enabled(
    start_cge_server: Any,
    mock_github: Any,
    browser_page: Any,
    e2e_timeout: int,
) -> None:
    handle = start_cge_server(env_overrides={"CGE_GITHUB_API_URL": mock_github.base_url})
    by_path = _catalog_by_path(handle.base_url, e2e_timeout)
    run = _start_and_wait_run(handle.base_url, [by_path["tests/test_repo_consistency.py"]["id"]], timeout=e2e_timeout)

    page = browser_page.page
    _open_run_in_arena(page, handle.base_url, run["run_id"])
    banner = ui_selectors.by_testid(page, ui_selectors.GITHUB_UPLOAD_LOCKED_BANNER)
    banner.wait_for(state="visible")
    assert banner.inner_text().strip()

    upload_btn = ui_selectors.by_testid(page, ui_selectors.GITHUB_UPLOAD_BTN)
    if upload_btn.count() > 0:
        assert upload_btn.is_disabled(), "Upload button must be disabled for non-owner"

    for btn_id in (ui_selectors.EXPORT_JSON_BTN, ui_selectors.EXPORT_MD_BTN, ui_selectors.EXPORT_HTML_BTN):
        btn = ui_selectors.by_testid(page, btn_id)
        assert btn.is_visible() and btn.is_enabled(), f"Export button {btn_id} must stay enabled for non-owner"
    browser_page.assert_clean()


@pytest.mark.tier1
def test_t1_non_owner_cli_full_local_report_export(
    require_cli: None,
    start_cge_server: Any,
    mock_github: Any,
    isolated_env: dict[str, str],
    repo_root: Path,
    tmp_path: Path,
    e2e_timeout: int,
) -> None:
    handle = start_cge_server(env_overrides={"CGE_GITHUB_API_URL": mock_github.base_url})
    by_path = _catalog_by_path(handle.base_url, e2e_timeout)
    run = _start_and_wait_run(handle.base_url, [by_path["tests/test_evidence_graph_auditor.py"]["id"]], timeout=e2e_timeout)

    for fmt in ("json", "md", "html"):
        resp = helpers.http_request("GET", f"{handle.base_url}/api/runs/{run['run_id']}/export/{fmt}", timeout=e2e_timeout)
        assert resp.status == 200 and len(resp.text) > 80

    out_dir = tmp_path / "non_owner_export"
    out_dir.mkdir(parents=True, exist_ok=True)
    help_proc = helpers.run_cli(["report", "--help"], env=isolated_env, cwd=repo_root, timeout=e2e_timeout)
    args = ["report", run["run_id"]]
    for out_flag in ("--out-dir", "--output-dir", "--out", "-o"):
        if out_flag in f"{help_proc.stdout}\n{help_proc.stderr}":
            args.extend([out_flag, str(out_dir)])
            break
    cli_env = dict(isolated_env)
    cli_env["CGE_GITHUB_API_URL"] = mock_github.base_url
    proc = helpers.run_cli(args, env=cli_env, cwd=repo_root, timeout=e2e_timeout)
    assert proc.returncode == 0, f"Non-owner CLI report failed ({proc.returncode}): {proc.stderr}"
    assert not any(r.method in ("PUT", "POST", "PATCH") for r in mock_github.requests)


@pytest.mark.tier1
def test_t1_non_owner_zero_github_write_calls_end_to_end(
    start_cge_server: Any,
    mock_github: Any,
    synthetic_hf_model_dir: Any,
    e2e_timeout: int,
) -> None:
    handle = start_cge_server(env_overrides={"CGE_GITHUB_API_URL": mock_github.base_url})
    assert helpers.http_request("GET", f"{handle.base_url}/api/environment", timeout=e2e_timeout).status == 200
    by_path = _catalog_by_path(handle.base_url, e2e_timeout)
    assert len(by_path) == 192

    llama_dir = synthetic_hf_model_dir("non_owner_llama", arch="llama")
    reg_resp = helpers.http_request(
        "POST",
        f"{handle.base_url}/api/models/register-local",
        json_body={"path": str(llama_dir), "display_name": "Non-Owner Llama"},
        timeout=e2e_timeout,
    )
    assert reg_resp.status in (200, 201)
    model_id = reg_resp.json().get("model_id") or reg_resp.json()["model"]["model_id"]

    match_resp = helpers.http_request(
        "POST", f"{handle.base_url}/api/match", json_body={"model_ids": [model_id]}, timeout=e2e_timeout
    )
    assert match_resp.status == 200

    run = _start_and_wait_run(
        handle.base_url, [by_path["tests/test_repo_consistency.py"]["id"]], timeout=e2e_timeout, auto_upload=False
    )
    assert run["status"] == "completed"
    for fmt in ("json", "md", "html"):
        assert helpers.http_request("GET", f"{handle.base_url}/api/runs/{run['run_id']}/export/{fmt}", timeout=e2e_timeout).status == 200

    write_calls = [r for r in mock_github.requests if r.method in ("PUT", "POST", "PATCH")]
    assert write_calls == [], f"Unexpected GitHub write calls during non-owner workflow: {write_calls}"


# ---------------------------------------------------------------------------
# Group 5: Linux Terminal Installer `cge_bench/install.sh` (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_installer_bash_syntax_and_help(
    require_installer_script: Path,
    isolated_env: dict[str, str],
    repo_root: Path,
    e2e_timeout: int,
) -> None:
    syntax = subprocess.run(["bash", "-n", str(require_installer_script)], capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, f"install.sh syntax error:\n{syntax.stderr}"

    help_proc = subprocess.run(
        ["bash", str(require_installer_script), "--help"],
        cwd=str(repo_root),
        env=isolated_env,
        capture_output=True,
        text=True,
        timeout=e2e_timeout,
        check=False,
    )
    assert help_proc.returncode == 0, f"install.sh --help failed ({help_proc.returncode}):\n{help_proc.stderr}"
    help_text = f"{help_proc.stdout}\n{help_proc.stderr}"
    assert "--uninstall" in help_text, f"install.sh --help should advertise --uninstall:\n{help_text}"


@pytest.mark.tier1
def test_t1_installer_cpu_cuda_detect_dry_run_inspection(
    require_installer_script: Path,
    tmp_path: Path,
    repo_root: Path,
    e2e_timeout: int,
) -> None:
    text = require_installer_script.read_text(encoding="utf-8")
    lower = text.lower()
    assert "cuda" in lower and "cpu" in lower, "install.sh must support CUDA vs CPU PyTorch auto-detection"
    assert "venv" in lower and "uv" in lower, "install.sh must support uv with python3 -m venv fallback"
    assert "uninstall" in lower, "install.sh must implement --uninstall"
    assert "xdg" in lower or ".local/share" in lower, "install.sh must respect XDG install locations"

    help_proc = subprocess.run(
        ["bash", str(require_installer_script), "--help"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=e2e_timeout,
        check=False,
    )
    flags = _discover_installer_flags(f"{help_proc.stdout}\n{help_proc.stderr}")
    if flags["has_dry_run"]:
        home_dir = tmp_path / "dry_run_home"
        env = _installer_env(home_dir)
        dry = subprocess.run(
            ["bash", str(require_installer_script), "--dry-run"],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=e2e_timeout,
            check=False,
        )
        assert dry.returncode == 0, f"install.sh --dry-run failed ({dry.returncode}):\n{dry.stderr}"
        assert not (home_dir / ".local" / "bin" / "cge-bench").exists(), "Dry-run must not write launcher"


@pytest.mark.tier1
@pytest.mark.installer
@pytest.mark.slow
def test_t1_installer_isolated_home_creates_launcher_and_venv(_installed_prefix: dict[str, Any]) -> None:
    home_dir: Path = _installed_prefix["home"]
    launcher: Path = _installed_prefix["launcher"]
    assert launcher.is_file() and os.access(launcher, os.X_OK), f"Launcher missing or not executable: {launcher}"
    venv_dir = home_dir / ".local" / "share" / "cge-bench" / "venv"
    venv_python = venv_dir / "bin" / "python"
    assert venv_dir.is_dir() and venv_python.is_file(), f"Isolated venv missing at {venv_dir}"


@pytest.mark.tier1
@pytest.mark.installer
@pytest.mark.slow
def test_t1_installer_post_install_doctor_and_catalog(
    _installed_prefix: dict[str, Any],
    repo_root: Path,
    e2e_timeout: int,
) -> None:
    launcher = str(_installed_prefix["launcher"])
    env = _installed_prefix["env"]

    doc = helpers.run_cli(["doctor"], env=env, cwd=repo_root, timeout=e2e_timeout, executable=launcher)
    assert doc.returncode == 0, f"Installed cge-bench doctor failed ({doc.returncode}):\n{doc.stderr}"
    assert "v1.29.2" in f"{doc.stdout}\n{doc.stderr}"

    cat = helpers.run_cli(["catalog"], env=env, cwd=repo_root, timeout=e2e_timeout, executable=launcher)
    assert cat.returncode == 0, f"Installed cge-bench catalog failed ({cat.returncode}):\n{cat.stderr}"
    for expected in ("192", "135", "11", "46"):
        assert expected in cat.stdout, f"Installed catalog missing {expected}: {cat.stdout[:600]}"


@pytest.mark.tier1
@pytest.mark.installer
@pytest.mark.slow
def test_t1_installer_uninstall_clean_removal(
    installer_guard: Path,
    repo_lock_snapshot: Any,
    tmp_path: Path,
    repo_root: Path,
) -> None:
    home_dir = tmp_path / "uninstall_home"
    env = _installer_env(home_dir)
    install_proc = subprocess.run(
        ["bash", str(installer_guard)],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert install_proc.returncode == 0, f"install.sh failed ({install_proc.returncode}):\n{install_proc.stderr[-2000:]}"

    launcher = home_dir / ".local" / "bin" / "cge-bench"
    venv_dir = home_dir / ".local" / "share" / "cge-bench" / "venv"
    assert launcher.exists() and venv_dir.is_dir()

    uninstall_proc = subprocess.run(
        ["bash", str(installer_guard), "--uninstall"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert uninstall_proc.returncode == 0, f"install.sh --uninstall failed ({uninstall_proc.returncode}):\n{uninstall_proc.stderr}"
    assert not launcher.exists(), f"Launcher was not removed by --uninstall: {launcher}"
    assert not venv_dir.exists(), f"Venv was not removed by --uninstall: {venv_dir}"
    repo_lock_snapshot.verify()
