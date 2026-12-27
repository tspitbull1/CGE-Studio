"""Tier 1 E2E tests: CLI & Health (6), Hardware Probe (5), and 192-Entry Catalog (6).

Strictly opaque-box against ``PROJECT.md`` public contracts. Zero module-level imports
of optional or unbuilt packages so repo-wide CI collection remains green.
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

import helpers

EXPECTED_CLI_SUBCOMMANDS = ("serve", "doctor", "models", "catalog", "run", "report", "upload")

EXPECTED_VERDICT_SCHEMA_COUNTS: dict[str, int] = {
    "NO_EXPLICIT_VERDICT": 54,
    "JSON_3STATE": 31,
    "JSON_PASS_FAIL_PARTIAL": 19,
    "MD_UA_HYPOTHESIS": 12,
    "MD_PASS_FAIL_TABLE": 5,
    "JSON_PASS_FAIL": 3,
    "JSON_SUB_VERDICT_3STATE": 3,
    "JSON_SUB_VERDICT": 2,
    "JSON_DICT_VERDICT": 1,
    "MD_PASS_FAIL_ASSERT": 1,
    "JSON_HARDCODED_3STATE": 1,
    "JSON_BOOL_GATE_PASS": 1,
    "JSON_STATUS_LOCK": 1,
    "STUB_EXCLUDED": 1,
}

EXPECTED_CAVEAT_SCRIPTS: tuple[str, ...] = (
    "scripts/run_mem13_selective_reader.py",
    "scripts/run_stage29_mem_gold_leakage_audit.py",
    "scripts/run_cge_umb01_universal_benchmark.py",
    "scripts/run_cge_umb02_hard_ood_rome_ttt.py",
    "scripts/run_fgl11c_sparsity_matched_sae.py",
    "scripts/run_stage21c_naturalistic_negation.py",
    "scripts/run_stage34_geo12_quantization_transfer.py",
)

VALID_CATEGORIES = frozenset({"run_script", "extra_eval", "pytest_suite"})
VALID_ACCESS_DEPTHS = frozenset(
    {"NONE", "TEXT_GEN_ONLY", "LOGITS_FSM", "WHITEBOX_HOOKS", "WHITEBOX_GRAD", "MORBLM_RUNTIME", "PYTEST_SUITE"}
)
VALID_EXECUTION_TIERS = frozenset(
    {
        "NO_LLM",
        "PYTEST_PORTABLE",
        "HF_DIRECT",
        "HF_UNIV_ADAPTER",
        "HF_ADAPTED_MULTI",
        "GUPPY_MORB_ONLY",
        "MORB_V1_RT_ONLY",
        "DATA_ONLY_STUB",
        "EXTRA_EVAL",
    }
)


def _unwrap_catalog_entries(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("entries", "items", "tests", "catalog"):
            if isinstance(payload.get(key), list):
                return payload[key]
    raise AssertionError(f"Unexpected /api/catalog payload shape: {type(payload).__name__} keys={list(payload) if isinstance(payload, dict) else 'n/a'}")


def _fetch_catalog(base_url: str, timeout: int) -> list[dict[str, Any]]:
    resp = helpers.http_request("GET", f"{base_url}/api/catalog", timeout=timeout)
    assert resp.status == 200, f"GET /api/catalog returned {resp.status}: {resp.text[:400]}"
    entries = _unwrap_catalog_entries(resp.json())
    assert entries, "Catalog returned empty list"
    return entries


# ---------------------------------------------------------------------------
# Group 1: CLI & Health (6 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_cli_help_lists_all_subcommands(
    require_cli: None,
    isolated_env: dict[str, str],
    repo_root: Path,
    e2e_timeout: int,
) -> None:
    proc = helpers.run_cli(["--help"], env=isolated_env, cwd=repo_root, timeout=e2e_timeout)
    assert proc.returncode == 0, f"CLI --help failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    combined = f"{proc.stdout}\n{proc.stderr}"
    missing = [cmd for cmd in EXPECTED_CLI_SUBCOMMANDS if not re.search(rf"\b{re.escape(cmd)}\b", combined)]
    assert not missing, f"CLI --help missing subcommands {missing}; output:\n{combined}"


@pytest.mark.tier1
def test_t1_cli_doctor_reports_env_and_repo(
    require_cli: None,
    isolated_env: dict[str, str],
    repo_root: Path,
    e2e_timeout: int,
) -> None:
    proc = helpers.run_cli(["doctor"], env=isolated_env, cwd=repo_root, timeout=e2e_timeout)
    assert proc.returncode == 0, f"CLI doctor failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    output = f"{proc.stdout}\n{proc.stderr}"
    assert "Traceback" not in output
    lower = output.lower()
    assert "v1.29.2" in output, f"Expected repo VERSION v1.29.2 in doctor output:\n{output}"
    assert "python" in lower, f"Expected Python info in doctor output:\n{output}"
    assert "cpu" in lower or "ram" in lower, f"Expected hardware summary in doctor output:\n{output}"
    assert str(repo_root.name).lower() in lower, f"Expected repo root reference in doctor output:\n{output}"


@pytest.mark.tier1
def test_t1_server_health_endpoint_ok(cge_server: Any, e2e_timeout: int) -> None:
    resp = helpers.http_request("GET", f"{cge_server.base_url}/api/health", timeout=e2e_timeout)
    assert resp.status == 200, f"Health check failed ({resp.status}): {resp.text[:300]}"
    data = resp.json()
    assert isinstance(data, dict)
    status_val = str(data.get("status", data.get("ok", ""))).lower()
    assert status_val in ("ok", "healthy", "true"), f"Unexpected health status payload: {data}"
    assert any(k in data for k in ("version", "app_version", "repo_version")), f"Missing version field in /api/health: {data}"


@pytest.mark.tier1
def test_t1_server_binds_loopback_by_default(
    require_server: None,
    require_cli: None,
    require_server_deps: None,
    isolated_env: dict[str, str],
    repo_root: Path,
    tmp_path: Path,
    e2e_timeout: int,
) -> None:
    port = helpers.free_port()
    log_path = tmp_path / "default_bind_server.log"
    cmd = [sys.executable, "-m", "cge_bench.cli", "serve", "--port", str(port), "--no-browser"]
    with log_path.open("wb") as log_fh:
        proc = subprocess.Popen(cmd, cwd=str(repo_root), env=isolated_env, stdout=log_fh, stderr=subprocess.STDOUT)
    try:
        resp = helpers.wait_for_http(f"http://127.0.0.1:{port}/api/health", timeout=min(30, e2e_timeout), process=proc)
        assert resp.status == 200
        assert helpers.is_localhost_url(resp.url)
        help_proc = helpers.run_cli(["serve", "--help"], env=isolated_env, cwd=repo_root, timeout=e2e_timeout)
        assert help_proc.returncode == 0
        assert "127.0.0.1" in f"{help_proc.stdout}\n{help_proc.stderr}", "serve --help should advertise 127.0.0.1 default host"
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)


@pytest.mark.tier1
def test_t1_cli_headless_serve_no_browser_ssh_env(start_cge_server: Any, e2e_timeout: int) -> None:
    handle = start_cge_server(
        env_overrides={
            "DISPLAY": None,
            "WAYLAND_DISPLAY": None,
            "XDG_SESSION_TYPE": "tty",
        }
    )
    health = helpers.http_request("GET", f"{handle.base_url}/api/health", timeout=e2e_timeout)
    assert health.status == 200
    root_page = helpers.http_request("GET", f"{handle.base_url}/", timeout=e2e_timeout)
    assert root_page.status == 200
    assert "text/html" in (root_page.header("content-type", "") or "").lower()
    assert len(root_page.text) > 100


@pytest.mark.tier1
def test_t1_server_serves_spa_index_without_external_cdn(cge_server: Any, e2e_timeout: int) -> None:
    resp = helpers.http_request("GET", f"{cge_server.base_url}/", timeout=e2e_timeout)
    assert resp.status == 200
    assert "text/html" in (resp.header("content-type", "") or "").lower()
    html = resp.text
    external_urls = helpers.find_external_urls_in_html(html)
    assert external_urls == [], f"SPA index references external CDN/resources: {external_urls}"
    assert "window-models" in html or "app-header" in html, "SPA HTML missing expected shell testids"

    asset_matches = re.findall(r'(?:src|href)=["\']((?:/|\./)[^"\']+\.(?:js|css))["\']', html, flags=re.IGNORECASE)
    assert asset_matches, "SPA HTML should reference local JS/CSS static assets"
    for rel_url in dict.fromkeys(asset_matches):
        full_url = f"{cge_server.base_url}/{rel_url.lstrip('./').lstrip('/')}"
        asset_resp = helpers.http_request("GET", full_url, timeout=e2e_timeout)
        assert asset_resp.status == 200, f"Static asset {full_url} failed with HTTP {asset_resp.status}"
        if rel_url.endswith(".css"):
            css_ext = re.findall(r"url\(\s*['\"]?(https?://[^'\"\)]+)", asset_resp.text, flags=re.IGNORECASE)
            assert not css_ext, f"CSS {rel_url} loads external URLs: {css_ext}"


# ---------------------------------------------------------------------------
# Group 2: Hardware Probe (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_environment_cpu_and_ram_fields(cge_server: Any, e2e_timeout: int) -> None:
    resp = helpers.http_request("GET", f"{cge_server.base_url}/api/environment", timeout=e2e_timeout)
    assert resp.status == 200, f"GET /api/environment returned {resp.status}: {resp.text[:300]}"
    env = resp.json()
    assert isinstance(env["os_name"], str) and env["os_name"]
    assert isinstance(env["kernel"], str) and env["kernel"]
    assert isinstance(env["cpu_model"], str) and env["cpu_model"]
    assert isinstance(env["cpu_cores"], int) and env["cpu_cores"] >= 1
    assert isinstance(env["simd_flags"], list) and all(isinstance(f, str) for f in env["simd_flags"])
    assert isinstance(env["ram_total_gb"], (int, float)) and env["ram_total_gb"] > 0
    assert isinstance(env["ram_available_gb"], (int, float)) and 0 < env["ram_available_gb"] <= env["ram_total_gb"] * 1.05
    assert isinstance(env["disk_free_gb"], (int, float)) and env["disk_free_gb"] > 0


@pytest.mark.tier1
def test_t1_environment_python_torch_and_transformers_versions(cge_server: Any, e2e_timeout: int) -> None:
    resp = helpers.http_request("GET", f"{cge_server.base_url}/api/environment", timeout=e2e_timeout)
    assert resp.status == 200
    env = resp.json()
    assert isinstance(env["python_version"], str) and env["python_version"].startswith("3.")
    assert isinstance(env["torch_version"], str) and len(env["torch_version"]) > 0
    assert isinstance(env["transformers_version"], str) and len(env["transformers_version"]) > 0
    assert isinstance(env["has_gpu"], bool)
    assert env["gpu_name"] is None or isinstance(env["gpu_name"], str)
    assert env["cuda_version"] is None or isinstance(env["cuda_version"], str)


@pytest.mark.tier1
def test_t1_environment_repo_identity_and_version(cge_server: Any, repo_root: Path, e2e_timeout: int) -> None:
    resp = helpers.http_request("GET", f"{cge_server.base_url}/api/environment", timeout=e2e_timeout)
    assert resp.status == 200
    env = resp.json()
    assert Path(env["repo_root"]).resolve() == repo_root.resolve()
    assert env["repo_version"] == "v1.29.2", f"Expected v1.29.2, got {env['repo_version']!r}"
    commit = str(env["repo_commit"])
    assert re.fullmatch(r"[0-9a-fA-F]{7,40}", commit), f"Invalid repo_commit format: {commit!r}"
    git_head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(repo_root), capture_output=True, text=True, check=True
    ).stdout.strip()
    assert git_head.startswith(commit.lower()), f"repo_commit {commit!r} does not match git HEAD {git_head!r}"


@pytest.mark.tier1
def test_t1_environment_local_asset_detection_flags(cge_server: Any, e2e_timeout: int) -> None:
    resp = helpers.http_request("GET", f"{cge_server.base_url}/api/environment", timeout=e2e_timeout)
    assert resp.status == 200
    env = resp.json()
    assert isinstance(env["has_cge_data"], bool)
    assert isinstance(env["has_guppylm"], bool)
    assert isinstance(env["has_morblm_bundle"], bool)
    assert isinstance(env["available_datasets"], list)
    assert all(isinstance(d, str) for d in env["available_datasets"])
    assert isinstance(env["has_gh_cli"], bool)
    assert env["guppylm_dir"] is None or isinstance(env["guppylm_dir"], str)


@pytest.mark.tier1
def test_t1_environment_respects_cge_data_dir_override(
    start_cge_server: Any,
    tmp_path: Path,
    e2e_timeout: int,
) -> None:
    # Avoid directory names matching .gitignore traps like CGE_DATA/ or data/
    custom_dir = tmp_path / "custom_cge_assets"
    custom_dir.mkdir(parents=True, exist_ok=True)
    handle = start_cge_server(env_overrides={"CGE_DATA_DIR": str(custom_dir)})
    resp = helpers.http_request("GET", f"{handle.base_url}/api/environment", timeout=e2e_timeout)
    assert resp.status == 200
    env = resp.json()
    reported_dir = env.get("cge_data_dir")
    assert reported_dir is not None, f"cge_data_dir missing when CGE_DATA_DIR={custom_dir}: {env}"
    assert Path(reported_dir).resolve() == custom_dir.resolve()


# ---------------------------------------------------------------------------
# Group 3: Exhaustive 192-Entry Catalog (6 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_catalog_total_192_and_exact_category_breakdown(cge_server: Any, e2e_timeout: int) -> None:
    entries_first = _fetch_catalog(cge_server.base_url, e2e_timeout)
    entries_second = _fetch_catalog(cge_server.base_url, e2e_timeout)

    assert len(entries_first) == 192, f"Expected 192 catalog entries, got {len(entries_first)}"
    ids_first = [e["id"] for e in entries_first]
    ids_second = [e["id"] for e in entries_second]
    assert len(set(ids_first)) == 192, "Catalog contains duplicate entry IDs"
    assert ids_first == ids_second, "Catalog ordering must be deterministic across requests"

    cats = Counter(e["category"] for e in entries_first)
    assert cats["run_script"] == 135, f"Expected 135 run_script entries, got {cats}"
    assert cats["extra_eval"] == 11, f"Expected 11 extra_eval entries, got {cats}"
    assert cats["pytest_suite"] == 46, f"Expected 46 pytest_suite entries, got {cats}"
    assert cats["run_script"] + cats["extra_eval"] + cats["pytest_suite"] == 192


@pytest.mark.tier1
def test_t1_catalog_pytest_function_count_97(cge_server: Any, e2e_timeout: int) -> None:
    entries = _fetch_catalog(cge_server.base_url, e2e_timeout)
    pytest_entries = [e for e in entries if e["category"] == "pytest_suite"]
    assert len(pytest_entries) == 46
    for entry in pytest_entries:
        assert entry["path"].startswith("tests/test_"), f"Unexpected pytest path: {entry['path']}"
        count = entry.get("test_fn_count")
        assert isinstance(count, int) and count >= 1, f"Invalid test_fn_count on {entry['id']}: {count!r}"
    total_fns = sum(e["test_fn_count"] for e in pytest_entries)
    assert total_fns == 97, f"Expected 97 pytest test functions across 46 suites, got {total_fns}"


@pytest.mark.tier1
def test_t1_catalog_entry_schema_and_bilingual_fields(
    cge_server: Any,
    repo_root: Path,
    e2e_timeout: int,
) -> None:
    entries = _fetch_catalog(cge_server.base_url, e2e_timeout)
    required_keys = (
        "id",
        "path",
        "title",
        "family",
        "category",
        "access_depth",
        "execution_tier",
        "verdict_schema",
        "caveat_codes",
        "description_uk",
        "description_en",
        "is_stub",
        "writes_repo_report",
        "default_timeout_sec",
        "min_ram_gb",
    )
    missing_files: list[str] = []
    for entry in entries:
        for key in required_keys:
            assert key in entry, f"Catalog entry {entry.get('id')} missing key {key!r}"
        assert entry["category"] in VALID_CATEGORIES, f"Bad category on {entry['id']}: {entry['category']}"
        assert entry["access_depth"] in VALID_ACCESS_DEPTHS, f"Bad access_depth on {entry['id']}: {entry['access_depth']}"
        assert entry["execution_tier"] in VALID_EXECUTION_TIERS, f"Bad execution_tier on {entry['id']}: {entry['execution_tier']}"
        assert isinstance(entry["caveat_codes"], list)
        assert isinstance(entry["is_stub"], bool)
        assert isinstance(entry["writes_repo_report"], bool)
        assert isinstance(entry["description_uk"], str) and entry["description_uk"].strip()
        assert isinstance(entry["description_en"], str) and entry["description_en"].strip()
        assert isinstance(entry["default_timeout_sec"], (int, float)) and entry["default_timeout_sec"] > 0
        assert isinstance(entry["min_ram_gb"], (int, float)) and entry["min_ram_gb"] >= 0
        if not (repo_root / entry["path"]).is_file():
            missing_files.append(entry["path"])
    assert not missing_files, f"Catalog references nonexistent repo files: {missing_files[:10]}"


@pytest.mark.tier1
def test_t1_catalog_stub_and_caveat_entries_tagged(cge_server: Any, e2e_timeout: int) -> None:
    entries = _fetch_catalog(cge_server.base_url, e2e_timeout)
    by_path = {e["path"]: e for e in entries}

    stub_path = "scripts/run_mem_reader_benchmark.py"
    assert stub_path in by_path, f"Missing stub entry {stub_path}"
    stub = by_path[stub_path]
    assert stub["is_stub"] is True, f"Expected is_stub=True for {stub_path}: {stub}"
    assert stub["execution_tier"] == "DATA_ONLY_STUB", f"Expected DATA_ONLY_STUB tier for {stub_path}: {stub['execution_tier']}"

    for caveat_path in EXPECTED_CAVEAT_SCRIPTS:
        assert caveat_path in by_path, f"Missing caveat script in catalog: {caveat_path}"
        entry = by_path[caveat_path]
        assert entry["caveat_codes"], f"Expected non-empty caveat_codes on {caveat_path}"
        assert str(entry.get("caveat_notes_uk", "")).strip(), f"Missing caveat_notes_uk on {caveat_path}"
        assert str(entry.get("caveat_notes_en", "")).strip(), f"Missing caveat_notes_en on {caveat_path}"

    for mem06_path in ("scripts/run_mem06_autonomous_loop.py", "scripts/run_mem06_split_benchmark.py"):
        assert mem06_path in by_path, f"Missing {mem06_path}"
        assert by_path[mem06_path]["writes_repo_report"] is True, f"Expected writes_repo_report=True on {mem06_path}"


@pytest.mark.tier1
def test_t1_catalog_all_12_verdict_schemas_present(cge_server: Any, e2e_timeout: int) -> None:
    entries = _fetch_catalog(cge_server.base_url, e2e_timeout)
    run_scripts = [e for e in entries if e["category"] == "run_script"]
    assert len(run_scripts) == 135
    schema_counts = Counter(e["verdict_schema"] for e in run_scripts)
    for schema_name, expected_count in EXPECTED_VERDICT_SCHEMA_COUNTS.items():
        actual = schema_counts.get(schema_name, 0)
        assert actual == expected_count, f"Verdict schema {schema_name}: expected {expected_count}, got {actual}; all={dict(schema_counts)}"

    by_path = {e["path"]: e for e in run_scripts}
    assert by_path["scripts/run_mem13_selective_reader.py"]["verdict_schema"] == "JSON_HARDCODED_3STATE"
    assert by_path["scripts/run_gor04_socket_control.py"]["verdict_schema"] == "JSON_DICT_VERDICT"
    assert by_path["scripts/run_v180_atg_reproduction.py"]["verdict_schema"] == "JSON_BOOL_GATE_PASS"


@pytest.mark.tier1
def test_t1_cli_catalog_command_outputs_192_entries(
    require_cli: None,
    isolated_env: dict[str, str],
    repo_root: Path,
    e2e_timeout: int,
) -> None:
    proc = helpers.run_cli(["catalog"], env=isolated_env, cwd=repo_root, timeout=e2e_timeout)
    assert proc.returncode == 0, f"CLI catalog failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    output = proc.stdout
    assert "Traceback" not in proc.stderr
    assert "192" in output, f"Expected total 192 in catalog output:\n{output[:1000]}"
    assert "135" in output, f"Expected 135 run scripts in catalog output:\n{output[:1000]}"
    assert "11" in output, f"Expected 11 extra eval scripts in catalog output:\n{output[:1000]}"
    assert "46" in output, f"Expected 46 pytest suites in catalog output:\n{output[:1000]}"
    for family_token in ("GEO", "MEM", "FGL"):
        assert family_token in output, f"Expected family {family_token} in CLI catalog output"
