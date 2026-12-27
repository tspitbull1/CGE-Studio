"""Tier 2 E2E tests: boundary, error, security, schema, GitHub gate, and CLI edges.

Covers 60 opaque-box tests across 7 classes (``@pytest.mark.tier2``):
- ``TestModelValidation`` (7)
- ``TestSecurityAndXSS`` (8)
- ``TestMissingAssetsAndCaps`` (7)
- ``TestRunnerLifecycle`` (7)
- ``TestVerdictSchemas`` (12 — all 12 repository verdict schemas)
- ``TestGitHubOwnerGateSecurity`` (12)
- ``TestCLIBoundaries`` (7)

Zero module-level imports of ``cge_bench`` or optional third-party packages.
All readiness checks run lazily through ``conftest.py`` fixtures so collection
and repo-wide CI always succeed cleanly.
"""

from __future__ import annotations

import importlib
import json
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import pytest

import helpers
import mock_servers
import ui_selectors

pytestmark = pytest.mark.tier2

# Synthetic mock-only bearer strings (never real credentials or ghp_ prefixes).
_TOK_OWNER = "e2e-mock-owner-tok-001"
_TOK_OWNER_CASE = "e2e-mock-owner-case-002"
_TOK_SPOOFED = "e2e-mock-spoofed-id-003"
_TOK_NO_PUSH = "e2e-mock-owner-nopush-004"
_TOK_MISSING_PUSH = "e2e-mock-owner-misskey-005"
_TOK_COLLAB_PUSH = "e2e-mock-collab-push-006"
_TOK_GUEST_RO = "e2e-mock-guest-ro-007"
_TOK_401 = "e2e-mock-bad-creds-008"
_TOK_403 = "e2e-mock-rate-limit-009"
_TOK_500 = "e2e-mock-upstream-500-010"

_XSS_PAYLOAD_SCRIPT = "<script>alert(1)</script>"
_XSS_PAYLOAD_IMG = "<img src=x onerror=alert(1)>"
_XSS_COMBINED = f"{_XSS_PAYLOAD_SCRIPT}{_XSS_PAYLOAD_IMG}"

_POSITIVE_VERDICTS = frozenset({"POSITIVE_SUPPORTED", "POSITIVE_PASS"})


def _catalog_items(base_url: str, *, timeout: float = 30.0) -> list[dict[str, Any]]:
    resp = helpers.http_request("GET", f"{base_url}/api/catalog", timeout=timeout)
    assert resp.status == 200, f"GET /api/catalog failed: {resp.status} {resp.text[:300]}"
    payload = resp.json()
    if isinstance(payload, list):
        return payload
    for key in ("entries", "items", "catalog", "tests"):
        if isinstance(payload.get(key), list):
            return payload[key]
    raise AssertionError(f"Unexpected /api/catalog response shape: {list(payload.keys())}")


def _find_entry_by_path(items: Sequence[Mapping[str, Any]], suffix: str) -> dict[str, Any]:
    norm_suffix = suffix.replace("\\", "/")
    for item in items:
        item_path = str(item.get("path", "")).replace("\\", "/")
        if item_path == norm_suffix or item_path.endswith("/" + norm_suffix) or item_path.endswith(norm_suffix):
            return dict(item)
    raise AssertionError(f"Catalog entry not found for path suffix {suffix!r}")


def _register_local(
    base_url: str,
    model_path: Path,
    display_name: str,
    *,
    timeout: float = 30.0,
) -> helpers.HttpResponse:
    return helpers.http_request(
        "POST",
        f"{base_url}/api/models/register-local",
        json_body={"path": str(model_path), "display_name": display_name},
        timeout=timeout,
    )


def _register_api(
    base_url: str,
    api_url: str,
    model_name: str,
    *,
    api_key: str | None = None,
    timeout: float = 30.0,
) -> helpers.HttpResponse:
    body: dict[str, Any] = {"base_url": api_url, "api_model_name": model_name}
    if api_key is not None:
        body["api_key"] = api_key
    return helpers.http_request("POST", f"{base_url}/api/models/register-api", json_body=body, timeout=timeout)


def _extract_model_id(payload: Mapping[str, Any]) -> str:
    if isinstance(payload.get("model_id"), str) and payload["model_id"]:
        return payload["model_id"]
    if isinstance(payload.get("model"), Mapping) and isinstance(payload["model"].get("model_id"), str):
        return payload["model"]["model_id"]
    raise AssertionError(f"Missing model_id in response: {payload}")


def _start_run(
    base_url: str,
    *,
    model_ids: Sequence[str] = (),
    test_ids: Sequence[str] = (),
    mode: str = "fast",
    device: str = "cpu",
    timeout_sec: int = 30,
    auto_upload: bool = False,
    extra: Mapping[str, Any] | None = None,
    timeout: float = 30.0,
) -> helpers.HttpResponse:
    body: dict[str, Any] = {
        "model_ids": list(model_ids),
        "test_ids": list(test_ids),
        "mode": mode,
        "device": device,
        "timeout_sec": timeout_sec,
        "auto_upload": auto_upload,
    }
    if extra:
        body.update(extra)
    return helpers.http_request("POST", f"{base_url}/api/runs", json_body=body, timeout=timeout)


def _wait_run_terminal(base_url: str, run_id: str, *, timeout: float = 60.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last_payload: dict[str, Any] = {}
    while time.monotonic() < deadline:
        resp = helpers.http_request("GET", f"{base_url}/api/runs/{run_id}", timeout=10.0)
        assert resp.status == 200, f"GET /api/runs/{run_id} failed: {resp.status} {resp.text[:200]}"
        last_payload = resp.json()
        if last_payload.get("status") in ("completed", "cancelled", "failed"):
            return last_payload
        time.sleep(0.25)
    raise AssertionError(f"Run {run_id} did not reach terminal state within {timeout}s; last={last_payload.get('status')}")


def _create_completed_minimal_run(base_url: str, *, model_ids: Sequence[str] = (), timeout: float = 60.0) -> dict[str, Any]:
    catalog = _catalog_items(base_url)
    target = _find_entry_by_path(catalog, "tests/test_experiment_registry_invariants.py")
    start_resp = _start_run(base_url, model_ids=model_ids, test_ids=[target["id"]], mode="fast", timeout_sec=30)
    assert start_resp.status in (200, 201, 202), f"Start run failed: {start_resp.status} {start_resp.text[:300]}"
    run_id = start_resp.json()["run_id"]
    return _wait_run_terminal(base_url, run_id, timeout=timeout)


def _set_token(base_url: str, token: str | None) -> helpers.HttpResponse:
    return helpers.http_request(
        "POST",
        f"{base_url}/api/github/token",
        json_body={"token": token if token is not None else ""},
        timeout=15.0,
    )


def _load_catalog_entry_by_path(repo_root: Path, suffix: str) -> Any:
    registry = importlib.import_module("cge_bench.catalog.registry_data")
    norm_suffix = suffix.replace("\\", "/")
    for entry in registry.load_catalog(repo_root):
        entry_path = str(entry.path).replace("\\", "/")
        if entry_path == norm_suffix or entry_path.endswith("/" + norm_suffix):
            return entry
    raise AssertionError(f"Catalog entry not found for {suffix!r}")


# ===========================================================================
# 1. Model Input & URL Validation (7 tests)
# ===========================================================================
class TestModelValidation:
    """Validate malformed HF IDs, API URLs, missing configs, and corrupt checkpoints."""

    def test_t2_hf_info_empty_repo_id_rejected(self, cge_server: Any) -> None:
        resp = helpers.http_request("POST", f"{cge_server.base_url}/api/models/hf-info", json_body={"repo_id": ""})
        assert resp.status in (400, 422), f"Expected 400/422 for empty repo_id, got {resp.status}: {resp.text[:200]}"
        health = helpers.http_request("GET", f"{cge_server.base_url}/api/health")
        assert health.status == 200

    def test_t2_hf_download_shell_metachars_rejected(self, cge_server: Any, tmp_path: Path) -> None:
        marker_file = tmp_path / "pwned_marker"
        payload = {"repo_id": f"foo;touch {marker_file}"}
        resp = helpers.http_request("POST", f"{cge_server.base_url}/api/models/download", json_body=payload)
        assert resp.status in (400, 422), f"Expected 400/422 for shell metachars, got {resp.status}: {resp.text[:200]}"
        assert not marker_file.exists(), "Shell injection executed unexpectedly"
        assert helpers.http_request("GET", f"{cge_server.base_url}/api/health").status == 200

    def test_t2_hf_info_nonexistent_repo_mock_404(
        self,
        start_cge_server: Callable[..., Any],
        mock_hf_hub: mock_servers.MockHFHubServer,
    ) -> None:
        srv = start_cge_server({"HF_ENDPOINT": mock_hf_hub.base_url})
        resp = helpers.http_request(
            "POST",
            f"{srv.base_url}/api/models/hf-info",
            json_body={"repo_id": "mock-org/does-not-exist-404"},
        )
        assert resp.status in (400, 404, 502), f"Expected clean error status for missing HF repo, got {resp.status}: {resp.text[:200]}"
        assert "Traceback" not in resp.text
        assert helpers.http_request("GET", f"{srv.base_url}/api/health").status == 200

    def test_t2_register_api_malformed_url_rejected(self, cge_server: Any) -> None:
        for bad_url in ("ftp://bad.example/v1", "", "not-a-url", "http://"):
            resp = _register_api(cge_server.base_url, bad_url, "mock-model")
            assert resp.status in (400, 422), f"Expected 400/422 for URL {bad_url!r}, got {resp.status}: {resp.text[:200]}"
        models = helpers.http_request("GET", f"{cge_server.base_url}/api/models").json()
        assert models == [] or (isinstance(models, dict) and not models.get("models"))

    def test_t2_register_api_unreachable_endpoint_fails_cleanly(self, cge_server: Any) -> None:
        closed_port = helpers.free_port()
        resp = _register_api(
            cge_server.base_url,
            f"http://127.0.0.1:{closed_port}",
            "unreachable-model",
            timeout=15.0,
        )
        assert resp.status >= 400, f"Expected failure for unreachable API endpoint, got {resp.status}"
        assert "Traceback" not in resp.text
        listing = helpers.http_request("GET", f"{cge_server.base_url}/api/models").json()
        items = listing if isinstance(listing, list) else listing.get("models", [])
        assert all(m.get("api_model_name") != "unreachable-model" for m in items)

    def test_t2_register_local_missing_and_corrupt_config_rejected(self, cge_server: Any, tmp_path: Path) -> None:
        missing_cfg = tmp_path / "no_config_dir"
        missing_cfg.mkdir()
        (missing_cfg / "README.md").write_text("empty dir", encoding="utf-8")

        corrupt_cfg = tmp_path / "corrupt_config_dir"
        corrupt_cfg.mkdir()
        (corrupt_cfg / "config.json").write_text("{not valid json", encoding="utf-8")

        r1 = _register_local(cge_server.base_url, missing_cfg, "missing-cfg")
        r2 = _register_local(cge_server.base_url, corrupt_cfg, "corrupt-cfg")
        assert r1.status in (400, 422), f"Expected 400/422 for missing config.json, got {r1.status}"
        assert r2.status in (400, 422), f"Expected 400/422 for corrupt config.json, got {r2.status}"

    def test_t2_register_local_empty_and_corrupt_pt_rejected(self, cge_server: Any, tmp_path: Path) -> None:
        empty_pt = helpers.create_dummy_pt_file(tmp_path / "empty_ckpt.pt", valid_torch_state=False)
        corrupt_pt = helpers.create_dummy_pt_file(tmp_path / "corrupt_ckpt.pt", corrupt=True)

        r1 = _register_local(cge_server.base_url, empty_pt, "empty-pt")
        r2 = _register_local(cge_server.base_url, corrupt_pt, "corrupt-pt")
        assert r1.status in (400, 422), f"Expected 400/422 for 0-byte .pt, got {r1.status}"
        assert r2.status in (400, 422), f"Expected 400/422 for corrupt .pt, got {r2.status}"


# ===========================================================================
# 2. Security: Traversal, Origin/Host, Token Permissions & XSS (8 tests)
# ===========================================================================
class TestSecurityAndXSS:
    """Verify path traversal defenses, localhost Origin/Host checks, 0600 tokens, and XSS escaping."""

    def test_t2_traversal_model_id_delete_rejected(self, cge_server: Any) -> None:
        for raw_id in ("..%2F..%2Fetc%2Fpasswd", "..%252F..%252Fetc%252Fpasswd", "../../etc/passwd"):
            resp = helpers.http_request("DELETE", f"{cge_server.base_url}/api/models/{raw_id}")
            assert resp.status in (400, 403, 404, 422), f"Traversal DELETE {raw_id!r} returned {resp.status}"
        assert Path("/etc/passwd").is_file()

    def test_t2_traversal_run_id_rejected(self, cge_server: Any) -> None:
        for raw_id in ("..%2F..%2Fetc%2Fpasswd", "..%2Fllm_registry.json"):
            r_get = helpers.http_request("GET", f"{cge_server.base_url}/api/runs/{raw_id}")
            r_exp = helpers.http_request("GET", f"{cge_server.base_url}/api/runs/{raw_id}/export/json")
            r_can = helpers.http_request("POST", f"{cge_server.base_url}/api/runs/{raw_id}/cancel")
            for resp in (r_get, r_exp, r_can):
                assert resp.status in (400, 403, 404, 422), f"Traversal run_id {raw_id!r} returned {resp.status}"
                assert "root:x:0:0" not in resp.text

    def test_t2_traversal_export_fmt_rejected(self, cge_server: Any) -> None:
        run = _create_completed_minimal_run(cge_server.base_url)
        run_id = run["run_id"]
        for bad_fmt in ("..%2Fsecrets", "../secrets", "xml", "sh"):
            resp = helpers.http_request("GET", f"{cge_server.base_url}/api/runs/{run_id}/export/{bad_fmt}")
            assert resp.status in (400, 403, 404, 422), f"Invalid export fmt {bad_fmt!r} returned {resp.status}"

    def test_t2_traversal_hf_download_target_rejected(self, cge_server: Any) -> None:
        before_entries = set(Path(cge_server.env["XDG_DATA_HOME"]).rglob("*"))
        resp = helpers.http_request(
            "POST",
            f"{cge_server.base_url}/api/models/download",
            json_body={"repo_id": "../../escape/model"},
        )
        assert resp.status in (400, 422), f"Expected 400/422 for traversal HF repo_id, got {resp.status}"
        after_entries = set(Path(cge_server.env["XDG_DATA_HOME"]).rglob("*"))
        assert before_entries == after_entries

    def test_t2_disallowed_origin_and_host_rejected(self, cge_server: Any) -> None:
        r_origin_tok = helpers.http_request(
            "POST",
            f"{cge_server.base_url}/api/github/token",
            headers={"Origin": "https://evil.example"},
            json_body={"token": _TOK_OWNER},
        )
        assert r_origin_tok.status in (400, 403), f"Disallowed Origin accepted on /github/token: {r_origin_tok.status}"

        r_origin_run = helpers.http_request(
            "POST",
            f"{cge_server.base_url}/api/runs",
            headers={"Origin": "https://evil.example"},
            json_body={"model_ids": [], "test_ids": []},
        )
        assert r_origin_run.status in (400, 403), f"Disallowed Origin accepted on /runs: {r_origin_run.status}"

        r_host = helpers.http_request(
            "POST",
            f"{cge_server.base_url}/api/github/token",
            headers={"Host": "evil.example"},
            json_body={"token": _TOK_OWNER},
        )
        assert r_host.status in (400, 403), f"Disallowed Host accepted on /github/token: {r_host.status}"

    def test_t2_github_token_file_mode_0600_and_clear(
        self,
        start_cge_server: Callable[..., Any],
        mock_github: mock_servers.MockGitHubServer,
    ) -> None:
        mock_github.register_token(_TOK_OWNER, "owner_app_token")
        srv = start_cge_server({"CGE_GITHUB_API_URL": mock_github.base_url})

        save_resp = _set_token(srv.base_url, _TOK_OWNER)
        assert save_resp.status == 200, f"Token save failed: {save_resp.status} {save_resp.text[:200]}"
        helpers.assert_no_secret_leak(_TOK_OWNER, save_resp.text, label="github_token_save")

        token_file = Path(srv.env["CGE_BENCH_HOME"]) / "config" / "github_token.json"
        if not token_file.exists():
            alt = Path(srv.env["XDG_CONFIG_HOME"]) / "cge-bench" / "github_token.json"
            token_file = alt
        assert token_file.is_file(), "Expected saved github_token.json under isolated config dir"
        mode = stat.S_IMODE(token_file.stat().st_mode)
        assert mode == 0o600, f"Expected token file permissions 0o600, got {oct(mode)}"

        status_resp = helpers.http_request("GET", f"{srv.base_url}/api/github/status")
        assert status_resp.status == 200
        helpers.assert_no_secret_leak(_TOK_OWNER, status_resp.text, label="github_status")
        assert status_resp.json()["is_owner"] is True

        clear_resp = _set_token(srv.base_url, "")
        assert clear_resp.status == 200
        assert not token_file.exists(), "Clearing token must remove github_token.json"
        after_status = helpers.http_request("GET", f"{srv.base_url}/api/github/status").json()
        assert after_status["authenticated"] is False
        assert after_status["is_owner"] is False

    def test_t2_xss_escaped_in_html_and_md_exports(
        self,
        cge_server: Any,
        synthetic_hf_model_dir: Callable[..., Path],
    ) -> None:
        model_dir = synthetic_hf_model_dir("xss_export_llama", arch="llama")
        reg = _register_local(cge_server.base_url, model_dir, _XSS_COMBINED)
        assert reg.status in (200, 201), f"Local model register failed: {reg.status} {reg.text[:200]}"
        model_id = _extract_model_id(reg.json())

        run = _create_completed_minimal_run(cge_server.base_url, model_ids=[model_id])
        run_id = run["run_id"]

        for lang in ("uk", "en"):
            html_resp = helpers.http_request("GET", f"{cge_server.base_url}/api/runs/{run_id}/export/html?lang={lang}")
            md_resp = helpers.http_request("GET", f"{cge_server.base_url}/api/runs/{run_id}/export/md?lang={lang}")
            assert html_resp.status == 200
            assert md_resp.status == 200
            helpers.assert_no_raw_xss(
                html_resp.text,
                payloads=(_XSS_PAYLOAD_SCRIPT, _XSS_PAYLOAD_IMG),
                allow_inline_script=True,
            )
            helpers.assert_no_raw_xss(
                md_resp.text,
                payloads=(_XSS_PAYLOAD_SCRIPT, _XSS_PAYLOAD_IMG),
                allow_inline_script=False,
            )
            assert helpers.find_external_urls_in_html(html_resp.text) == []

    @pytest.mark.playwright
    def test_t2_ui_xss_escaped_in_playwright_dom(
        self,
        cge_server: Any,
        browser_page: Any,
        synthetic_hf_model_dir: Callable[..., Path],
    ) -> None:
        model_dir = synthetic_hf_model_dir("xss_dom_llama", arch="llama")
        reg = _register_local(cge_server.base_url, model_dir, _XSS_COMBINED)
        assert reg.status in (200, 201)
        model_id = _extract_model_id(reg.json())

        page = browser_page.page
        page.goto(f"{cge_server.base_url}/#models", wait_until="networkidle")
        card = ui_selectors.by_testid(page, ui_selectors.model_card(model_id))
        card.wait_for(state="visible", timeout=15_000)
        assert _XSS_PAYLOAD_SCRIPT in card.inner_text() or "alert(1)" in card.inner_text()
        assert page.locator("img[onerror]").count() == 0
        assert browser_page.dialogs == []

        ui_selectors.by_testid(page, ui_selectors.NAV_WINDOW_ARENA).click()
        ui_selectors.by_testid(page, ui_selectors.WINDOW_ARENA).wait_for(state="visible", timeout=15_000)
        assert page.locator("img[onerror]").count() == 0
        assert browser_page.dialogs == []
        browser_page.assert_clean()


# ===========================================================================
# 3. Missing Assets, Capabilities & Fallbacks (7 tests)
# ===========================================================================
class TestMissingAssetsAndCaps:
    """Verify asset guards, black-box filtering, multi-arch probing, and offline fallbacks."""

    def test_t2_missing_cge_data_skips_asset_locked_scripts(
        self,
        start_cge_server: Callable[..., Any],
        tmp_path: Path,
    ) -> None:
        missing_data = tmp_path / "definitely_missing_cge_data"
        srv = start_cge_server({"CGE_DATA_DIR": str(missing_data)})
        env_info = helpers.http_request("GET", f"{srv.base_url}/api/environment").json()
        assert env_info["has_cge_data"] is False

        catalog = _catalog_items(srv.base_url)
        data_locked = [e for e in catalog if e.get("requires_cge_data")]
        assert len(data_locked) > 0, "Expected catalog entries with requires_cge_data=True"

        match_resp = helpers.http_request("POST", f"{srv.base_url}/api/match", json_body={"model_ids": []})
        assert match_resp.status == 200
        decisions = match_resp.json()
        dec_map = decisions if isinstance(decisions, dict) and "decisions" not in decisions else decisions.get("decisions", {})
        if isinstance(dec_map, list):
            dec_map = {d["test_id"]: d for d in dec_map}

        for entry in data_locked[:10]:
            dec = dec_map[entry["id"]]
            assert dec["compatible"] is False
            assert dec["reason_uk"] and dec["reason_en"]

    def test_t2_missing_guppylm_skips_guppy_morb_entries(
        self,
        start_cge_server: Callable[..., Any],
        tmp_path: Path,
    ) -> None:
        fake_home = tmp_path / "home_no_guppy"
        fake_home.mkdir()
        srv = start_cge_server({"HOME": str(fake_home), "GUPPYLM_DIR": str(tmp_path / "absent_guppylm")})
        env_info = helpers.http_request("GET", f"{srv.base_url}/api/environment").json()
        assert env_info["has_guppylm"] is False

        catalog = _catalog_items(srv.base_url)
        umb01 = _find_entry_by_path(catalog, "scripts/run_cge_umb01_universal_benchmark.py")
        fgl11c = _find_entry_by_path(catalog, "scripts/run_fgl11c_sparsity_matched_sae.py")

        match_resp = helpers.http_request("POST", f"{srv.base_url}/api/match", json_body={"model_ids": []})
        assert match_resp.status == 200
        raw_dec = match_resp.json().get("decisions", match_resp.json())
        dec_map = {d["test_id"]: d for d in raw_dec} if isinstance(raw_dec, list) else raw_dec

        for entry in (umb01, fgl11c):
            dec = dec_map[entry["id"]]
            assert dec["compatible"] is False
            assert dec["auto_selected"] is False
            assert dec["reason_uk"] and dec["reason_en"]

    def test_t2_blackbox_api_filters_all_whitebox_scripts(
        self,
        cge_server: Any,
        mock_openai: mock_servers.MockOpenAIAPIServer,
    ) -> None:
        reg = _register_api(cge_server.base_url, mock_openai.base_url, "mock-gpt-tiny")
        assert reg.status in (200, 201), f"Register API failed: {reg.status} {reg.text[:200]}"
        model_id = _extract_model_id(reg.json())

        catalog = _catalog_items(cge_server.base_url)
        whitebox_entries = [
            e for e in catalog if e.get("access_depth") in ("WHITEBOX_HOOKS", "WHITEBOX_GRAD", "LOGITS_FSM", "MORBLM_RUNTIME")
        ]
        assert len(whitebox_entries) >= 50

        match_resp = helpers.http_request("POST", f"{cge_server.base_url}/api/match", json_body={"model_ids": [model_id]})
        assert match_resp.status == 200
        raw_dec = match_resp.json().get("decisions", match_resp.json())
        dec_map = {d["test_id"]: d for d in raw_dec} if isinstance(raw_dec, list) else raw_dec

        for entry in whitebox_entries:
            dec = dec_map[entry["id"]]
            assert dec["compatible"] is False, f"White-box entry {entry['id']} must be excluded for black-box API"
            assert dec["execution_mode"] in ("black_box_skipped", "incompatible")

    def test_t2_multi_arch_block_accessors_probed(
        self,
        cge_server: Any,
        synthetic_hf_model_dir: Callable[..., Path],
    ) -> None:
        cases = (
            ("gpt2", "transformer.h"),
            ("gpt_neox", "gpt_neox.layers"),
            ("opt", "model.decoder.layers"),
            ("custom_blocks", "blocks"),
        )
        for arch, expected_accessor in cases:
            model_dir = synthetic_hf_model_dir(f"arch_{arch}", arch=arch, num_layers=2, hidden_size=32)
            resp = _register_local(cge_server.base_url, model_dir, f"probe-{arch}")
            assert resp.status in (200, 201), f"Register {arch} failed: {resp.status} {resp.text[:200]}"
            payload = resp.json()
            passport = payload.get("model", payload)
            assert passport["block_accessor"] == expected_accessor, (
                f"Arch {arch}: expected accessor {expected_accessor!r}, got {passport.get('block_accessor')!r}"
            )
            assert passport["num_layers"] == 2
            assert passport["hidden_size"] == 32

    def test_t2_empty_model_ids_matches_zero_llm_required_tests(self, cge_server: Any) -> None:
        catalog = _catalog_items(cge_server.base_url)
        llm_tiers = {"HF_DIRECT", "HF_UNIV_ADAPTER", "HF_ADAPTED_MULTI", "GUPPY_MORB_ONLY", "MORB_V1_RT_ONLY"}
        match_resp = helpers.http_request("POST", f"{cge_server.base_url}/api/match", json_body={"model_ids": []})
        assert match_resp.status == 200
        raw_dec = match_resp.json().get("decisions", match_resp.json())
        dec_map = {d["test_id"]: d for d in raw_dec} if isinstance(raw_dec, list) else raw_dec

        for entry in catalog:
            dec = dec_map[entry["id"]]
            if entry.get("execution_tier") in llm_tiers:
                assert dec["compatible"] is False, f"LLM entry {entry['id']} ({entry['execution_tier']}) matched with no model"
                assert dec["auto_selected"] is False

    def test_t2_oversized_ram_estimate_triggers_warning(
        self,
        start_cge_server: Callable[..., Any],
        mock_hf_hub: mock_servers.MockHFHubServer,
    ) -> None:
        huge_bytes = 256 * (1024**3)
        mock_hf_hub.add_model("mock-org/huge-256gb-e2e", total_size_bytes=huge_bytes)
        srv = start_cge_server({"HF_ENDPOINT": mock_hf_hub.base_url})
        env_info = helpers.http_request("GET", f"{srv.base_url}/api/environment").json()

        info_resp = helpers.http_request(
            "POST",
            f"{srv.base_url}/api/models/hf-info",
            json_body={"repo_id": "mock-org/huge-256gb-e2e"},
        )
        assert info_resp.status == 200, f"hf-info failed: {info_resp.status} {info_resp.text[:200]}"
        info = info_resp.json()
        assert info["est_ram_gb"] > env_info["ram_available_gb"]
        ram_warn = (
            info.get("ram_warning")
            or info.get("fits_in_ram") is False
            or any("ram" in str(w).lower() or "mem" in str(w).lower() for w in info.get("warnings", []))
        )
        assert ram_warn, f"Expected RAM warning metadata for 256 GiB model: {info}"

    def test_t2_mem08_offline_local_files_only_graceful_failure(
        self,
        start_cge_server: Callable[..., Any],
    ) -> None:
        srv = start_cge_server({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
        catalog = _catalog_items(srv.base_url)
        mem08 = _find_entry_by_path(catalog, "scripts/run_mem08_observer_v2_eval.py")

        start_resp = _start_run(srv.base_url, test_ids=[mem08["id"]], mode="fast", timeout_sec=20)
        assert start_resp.status in (200, 201, 202), f"MEM-08 start failed: {start_resp.status} {start_resp.text[:200]}"
        run = _wait_run_terminal(srv.base_url, start_resp.json()["run_id"], timeout=45.0)
        assert len(run["results"]) == 1
        res = run["results"][0]
        assert res["scientific_verdict"] not in _POSITIVE_VERDICTS
        assert res["execution_status"] in ("FAILED", "ERROR", "SKIPPED_MISSING_ASSET", "SKIPPED_INCOMPATIBLE", "TIMEOUT")
        combined = f"{res.get('reason') or ''} {res.get('stderr_tail') or ''} {res.get('stdout_tail') or ''}".strip()
        assert combined, "Expected descriptive reason/error output for offline MEM-08"
        assert helpers.http_request("GET", f"{srv.base_url}/api/health").status == 200


# ===========================================================================
# 4. Runner Lifecycle & Isolation (7 tests)
# ===========================================================================
class TestRunnerLifecycle:
    """Verify cancel/zombie cleanup, timeouts, 404s, duplicate IDs, MEM-06 isolation, and crash safety."""

    def test_t2_midrun_cancel_zero_zombies(self, cge_server: Any, require_server_deps: None) -> None:
        import psutil  # noqa: PLC0415

        catalog = _catalog_items(cge_server.base_url)
        batch_paths = (
            "tests/test_v180_atg.py",
            "tests/test_morblm_modular_runtime.py",
            "tests/test_repo_consistency.py",
            "tests/test_experiment_registry_invariants.py",
            "tests/test_evidence_graph_auditor.py",
            "scripts/run_mem14_memkernel_benchmark.py",
        )
        test_ids = [_find_entry_by_path(catalog, p)["id"] for p in batch_paths]
        start_resp = _start_run(cge_server.base_url, test_ids=test_ids, mode="standard", timeout_sec=60)
        assert start_resp.status in (200, 201, 202)
        run_id = start_resp.json()["run_id"]

        time.sleep(0.2)
        cancel_resp = helpers.http_request("POST", f"{cge_server.base_url}/api/runs/{run_id}/cancel")
        assert cancel_resp.status in (200, 202), f"Cancel failed: {cancel_resp.status} {cancel_resp.text[:200]}"
        run = _wait_run_terminal(cge_server.base_url, run_id, timeout=30.0)
        assert run["status"] in ("cancelled", "completed")

        # Give OS a brief beat to reap subprocesses, then verify zero live zombies/children.
        time.sleep(0.5)
        parent = psutil.Process(cge_server.process.pid)
        alive_children = [c for c in parent.children(recursive=True) if c.status() != psutil.STATUS_ZOMBIE]
        assert alive_children == [], f"Orphaned child processes remained after cancel: {alive_children}"

    def test_t2_tight_timeout_marks_timeout_and_server_stays_healthy(
        self,
        cge_server: Any,
        repo_lock_snapshot: Any,
    ) -> None:
        catalog = _catalog_items(cge_server.base_url)
        slow_entry = _find_entry_by_path(catalog, "tests/test_morblm_modular_runtime.py")
        start_resp = _start_run(cge_server.base_url, test_ids=[slow_entry["id"]], mode="standard", timeout_sec=1)
        assert start_resp.status in (200, 201, 202)
        run = _wait_run_terminal(cge_server.base_url, start_resp.json()["run_id"], timeout=30.0)
        res = run["results"][0]
        assert res["execution_status"] in ("TIMEOUT", "FAILED", "ERROR")
        assert res["scientific_verdict"] not in _POSITIVE_VERDICTS
        assert helpers.http_request("GET", f"{cge_server.base_url}/api/health").status == 200
        repo_lock_snapshot.verify()

    def test_t2_nonexistent_run_id_returns_404(self, cge_server: Any) -> None:
        missing = "run-does-not-exist-999"
        for method, suffix in (
            ("GET", f"/api/runs/{missing}"),
            ("POST", f"/api/runs/{missing}/cancel"),
            ("GET", f"/api/runs/{missing}/events"),
            ("GET", f"/api/runs/{missing}/export/json"),
        ):
            resp = helpers.http_request(method, f"{cge_server.base_url}{suffix}")
            assert resp.status == 404, f"{method} {suffix} expected 404, got {resp.status}"

    def test_t2_duplicate_run_id_conflict_or_unique(self, cge_server: Any) -> None:
        first = _create_completed_minimal_run(cge_server.base_url)
        first_id = first["run_id"]
        catalog = _catalog_items(cge_server.base_url)
        target = _find_entry_by_path(catalog, "tests/test_experiment_registry_invariants.py")

        dup_resp = _start_run(
            cge_server.base_url,
            test_ids=[target["id"]],
            extra={"run_id": first_id},
        )
        if dup_resp.status in (400, 409, 422):
            preserved = helpers.http_request("GET", f"{cge_server.base_url}/api/runs/{first_id}").json()
            assert preserved["created_at"] == first["created_at"]
            return
        assert dup_resp.status in (200, 201, 202), f"Unexpected status {dup_resp.status}: {dup_resp.text[:200]}"
        new_id = dup_resp.json()["run_id"]
        assert new_id != first_id, "Duplicate client run_id overwrote existing run"
        _wait_run_terminal(cge_server.base_url, new_id, timeout=30.0)

    def test_t2_unknown_test_ids_rejected(self, cge_server: Any) -> None:
        resp = _start_run(cge_server.base_url, test_ids=["unknown_test_id_xyz_999"])
        assert resp.status in (400, 422), f"Expected 400/422 for unknown test_ids, got {resp.status}: {resp.text[:200]}"

    def test_t2_mem06_concurrent_or_sequential_no_collision(
        self,
        cge_server: Any,
        repo_lock_snapshot: Any,
        synthetic_hf_model_dir: Callable[..., Path],
    ) -> None:
        model_dir = synthetic_hf_model_dir("mem06_iso_llama", arch="llama")
        reg = _register_local(cge_server.base_url, model_dir, "mem06-iso")
        assert reg.status in (200, 201)
        model_id = _extract_model_id(reg.json())

        catalog = _catalog_items(cge_server.base_url)
        a = _find_entry_by_path(catalog, "scripts/run_mem06_autonomous_loop.py")
        b = _find_entry_by_path(catalog, "scripts/run_mem06_split_benchmark.py")

        start_resp = _start_run(cge_server.base_url, model_ids=[model_id], test_ids=[a["id"], b["id"]], mode="fast", timeout_sec=30)
        assert start_resp.status in (200, 201, 202)
        run = _wait_run_terminal(cge_server.base_url, start_resp.json()["run_id"], timeout=60.0)
        assert len(run["results"]) == 2
        dirs = [r.get("artifact_dir") for r in run["results"] if r.get("artifact_dir")]
        assert len(set(dirs)) == len(dirs), f"MEM-06 scripts collided in artifact_dir: {dirs}"
        for d in dirs:
            assert str(d).startswith(cge_server.env["XDG_DATA_HOME"]) or str(d).startswith(cge_server.env["CGE_BENCH_HOME"])
        repo_lock_snapshot.verify()

    def test_t2_crashing_script_exit1_never_positive_reports_untouched(
        self,
        require_runner: None,
        require_catalog: None,
        repo_root: Path,
        tmp_path: Path,
        repo_lock_snapshot: Any,
    ) -> None:
        schemas = importlib.import_module("cge_bench.schemas")
        exec_mod = importlib.import_module("cge_bench.runner.executor")
        stor_mod = importlib.import_module("cge_bench.runner.storage")
        hw_mod = importlib.import_module("cge_bench.llm.hardware")

        crash_script = tmp_path / "crash_exit1.py"
        crash_script.write_text(
            "import json, sys\n"
            "print(json.dumps({'overall_verdict': 'SUPPORTED'}))\n"
            "print('simulated crash', file=sys.stderr)\n"
            "sys.exit(1)\n",
            encoding="utf-8",
        )
        entry = schemas.TestEntry(
            id="t2_crash_script",
            path=str(crash_script),
            title="Crashing Exit-1 Synthetic Probe",
            family="E2E",
            category="run_script",
            model_bucket="NO_LLM",
            access_depth=schemas.AccessDepth.NONE,
            execution_tier="NO_LLM",
            verdict_schema="JSON_3STATE",
            verdict_source="stdout",
        )
        storage = stor_mod.RunStorage(runs_dir=tmp_path / "runs")
        executor = exec_mod.BenchmarkExecutor(repo_root=repo_root, storage=storage)
        env_profile = hw_mod.probe_environment(repo_root=repo_root)
        run_id = executor.start_run(
            models=[],
            test_ids=[entry.id],
            mode="fast",
            device="cpu",
            timeout_sec=15,
            env=env_profile,
            entries=[entry],
        )
        deadline = time.monotonic() + 20.0
        state = None
        while time.monotonic() < deadline:
            state = executor.get_run_state(run_id)
            if state is not None and state.status in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.1)
        assert state is not None and len(state.results) == 1
        res = state.results[0]
        assert res.execution_status.value in ("FAILED", "ERROR")
        assert res.scientific_verdict.value not in _POSITIVE_VERDICTS
        repo_lock_snapshot.verify()


# ===========================================================================
# 5. Verdict Schema Edge Cases — All 12 Repo Schemas (12 tests)
# ===========================================================================
class TestVerdictSchemas:
    """Exercise two-axis extract_verdict across all 12 repository verdict schemas."""

    def test_t2_verdict_empty_json_object(self, require_catalog: None, repo_root: Path) -> None:
        verdicts = importlib.import_module("cge_bench.catalog.verdicts")
        entry = _load_catalog_entry_by_path(repo_root, "scripts/run_cge_umb01_universal_benchmark.py")
        exec_st, sci_v, _raw, _rule, _oracle = verdicts.extract_verdict(entry, 0, "", "", {}, None)
        assert sci_v.value not in _POSITIVE_VERDICTS, f"Empty JSON must never yield positive verdict, got {sci_v}"
        assert exec_st.value in ("PASSED", "ERROR")

    def test_t2_verdict_truncated_corrupt_json(self, require_catalog: None, repo_root: Path) -> None:
        verdicts = importlib.import_module("cge_bench.catalog.verdicts")
        entry = _load_catalog_entry_by_path(repo_root, "scripts/run_cge_umb01_universal_benchmark.py")
        _exec_st, sci_v, _raw, _rule, _oracle = verdicts.extract_verdict(entry, 0, '{"overall_verdict": "SUP', "", None, None)
        assert sci_v.value not in _POSITIVE_VERDICTS, f"Truncated JSON must never yield positive verdict, got {sci_v}"

    def test_t2_verdict_json_3state_falsified_exit0(self, require_catalog: None, repo_root: Path) -> None:
        verdicts = importlib.import_module("cge_bench.catalog.verdicts")
        entry = _load_catalog_entry_by_path(repo_root, "scripts/run_cge_umb02_hard_ood_rome_ttt.py")
        exec_st, sci_v, raw, _rule, _oracle = verdicts.extract_verdict(
            entry, 0, "", "", {"overall_verdict": "FALSIFIED"}, None
        )
        assert exec_st.value == "PASSED"
        assert sci_v.value == "NEGATIVE_FALSIFIED"
        assert raw is not None and "FALSIFIED" in raw

    def test_t2_verdict_oracle_ceiling_flag_prevents_positive(self, require_catalog: None, repo_root: Path) -> None:
        verdicts = importlib.import_module("cge_bench.catalog.verdicts")
        entry = _load_catalog_entry_by_path(repo_root, "scripts/run_stage29_mem_gold_leakage_audit.py")
        _exec_st, sci_v, _raw, _rule, oracle_flag = verdicts.extract_verdict(
            entry,
            0,
            "",
            "",
            {"overall_verdict": "SUPPORTED", "regime": "oracle_ceiling", "oracle_ceiling": True},
            None,
        )
        assert oracle_flag is True
        assert sci_v.value != "POSITIVE_SUPPORTED", "oracle_ceiling payload must never inflate to POSITIVE_SUPPORTED"

    def test_t2_verdict_no_explicit_verdict_recorded(self, require_catalog: None, repo_root: Path) -> None:
        registry = importlib.import_module("cge_bench.catalog.registry_data")
        verdicts = importlib.import_module("cge_bench.catalog.verdicts")
        no_threshold = [
            e for e in registry.load_catalog(repo_root)
            if e.category == "run_script" and e.verdict_schema == "NO_EXPLICIT_VERDICT"
        ]
        assert len(no_threshold) >= 50, f"Expected >=50 NO_EXPLICIT_VERDICT run_script entries, found {len(no_threshold)}"
        for entry in no_threshold:
            exec_st, sci_v, _raw, _rule, _oracle = verdicts.extract_verdict(
                entry, 0, "", "", {"accuracy": 0.99, "metrics": {"f1": 1.0}}, None
            )
            assert exec_st.value == "PASSED", f"{entry.id}: expected PASSED, got {exec_st}"
            assert sci_v.value == "RECORDED_NO_THRESHOLD", f"{entry.id}: got {sci_v}"

    def test_t2_verdict_json_hardcoded_3state_mem13(self, require_catalog: None, repo_root: Path) -> None:
        verdicts = importlib.import_module("cge_bench.catalog.verdicts")
        entry = _load_catalog_entry_by_path(repo_root, "scripts/run_mem13_selective_reader.py")
        report = json.loads((repo_root / "reports/mem/MEM13_Selective_Reader_Coverage_Risk.json").read_text(encoding="utf-8"))
        assert entry.verdict_schema == "JSON_HARDCODED_3STATE"
        assert entry.caveat_codes, "MEM-13 entry must carry caveat_codes"
        exec_st, sci_v, _raw, _rule, _oracle = verdicts.extract_verdict(entry, 0, "", "", report, None)
        assert exec_st.value == "PASSED"
        assert sci_v.value == "INCONCLUSIVE"

    def test_t2_verdict_json_dict_verdict_gor04(self, require_catalog: None, repo_root: Path) -> None:
        verdicts = importlib.import_module("cge_bench.catalog.verdicts")
        entry = _load_catalog_entry_by_path(repo_root, "scripts/run_gor04_socket_control.py")
        assert entry.verdict_schema == "JSON_DICT_VERDICT"
        exec_pos, sci_pos, _r1, _ru1, _o1 = verdicts.extract_verdict(
            entry,
            0,
            "",
            "",
            {"verdict": {"delta_donor_vs_socket_only": 0.57, "donor_geometry_advantage": True}},
            None,
        )
        exec_neg, sci_neg, _r2, _ru2, _o2 = verdicts.extract_verdict(
            entry,
            0,
            "",
            "",
            {"verdict": {"delta_donor_vs_socket_only": -0.02, "donor_geometry_advantage": False}},
            None,
        )
        assert exec_pos.value == "PASSED" and sci_pos.value in _POSITIVE_VERDICTS
        assert exec_neg.value == "PASSED" and sci_neg.value not in _POSITIVE_VERDICTS

    def test_t2_verdict_json_pass_fail_annotated_stage16_5(self, require_catalog: None, repo_root: Path) -> None:
        verdicts = importlib.import_module("cge_bench.catalog.verdicts")
        entry = _load_catalog_entry_by_path(repo_root, "scripts/run_stage16_5_adversarial_semantics.py")
        exec_st, sci_v, raw, _rule, _oracle = verdicts.extract_verdict(
            entry,
            0,
            "",
            "",
            {"overall_verdict": "FAIL (Template Overfit Detected)"},
            None,
        )
        assert exec_st.value == "PASSED"
        assert sci_v.value == "NEGATIVE_FAIL"
        assert raw is not None and "Template Overfit" in raw

    def test_t2_verdict_json_bool_gate_pass_v180_atg(self, require_catalog: None, repo_root: Path) -> None:
        verdicts = importlib.import_module("cge_bench.catalog.verdicts")
        entry = _load_catalog_entry_by_path(repo_root, "scripts/run_v180_atg_reproduction.py")
        assert entry.verdict_schema == "JSON_BOOL_GATE_PASS"
        e_ok, v_ok, _r1, _ru1, _o1 = verdicts.extract_verdict(entry, 0, "", "", {"overall_gate_pass": True}, None)
        e_no, v_no, _r2, _ru2, _o2 = verdicts.extract_verdict(entry, 0, "", "", {"overall_gate_pass": False}, None)
        assert e_ok.value == "PASSED" and v_ok.value == "POSITIVE_PASS"
        assert e_no.value == "PASSED" and v_no.value == "NEGATIVE_FAIL"

    def test_t2_verdict_md_pass_fail_assert_mem09(self, require_catalog: None, repo_root: Path) -> None:
        verdicts = importlib.import_module("cge_bench.catalog.verdicts")
        entry = _load_catalog_entry_by_path(repo_root, "scripts/run_mem09_audit_ui_test.py")
        assert entry.verdict_schema == "MD_PASS_FAIL_ASSERT"
        exec_st, sci_v, _raw, _rule, _oracle = verdicts.extract_verdict(
            entry, 1, "", "AssertionError: check failed", None, "| Check | FAIL |"
        )
        assert exec_st.value in ("FAILED", "ERROR")
        assert sci_v.value == "NEGATIVE_FAIL"

    def test_t2_verdict_md_ua_hypothesis_strings(self, require_catalog: None, repo_root: Path) -> None:
        verdicts = importlib.import_module("cge_bench.catalog.verdicts")
        entry = _load_catalog_entry_by_path(repo_root, "scripts/run_stage_b1_forensic_audit.py")
        assert entry.verdict_schema == "MD_UA_HYPOTHESIS"
        _, v_sup, *_ = verdicts.extract_verdict(entry, 0, "", "", None, "Статус: Підтверджена локально")
        _, v_fal, *_ = verdicts.extract_verdict(entry, 0, "", "", None, "Статус: Спростована")
        _, v_inc, *_ = verdicts.extract_verdict(entry, 0, "", "", None, "Статус: Невизначена")
        assert v_sup.value == "POSITIVE_SUPPORTED"
        assert v_fal.value == "NEGATIVE_FALSIFIED"
        assert v_inc.value == "INCONCLUSIVE"

    def test_t2_verdict_stub_excluded_mem_reader(self, require_catalog: None, repo_root: Path) -> None:
        verdicts = importlib.import_module("cge_bench.catalog.verdicts")
        entry = _load_catalog_entry_by_path(repo_root, "scripts/run_mem_reader_benchmark.py")
        assert entry.is_stub is True
        exec_st, sci_v, _raw, _rule, _oracle = verdicts.extract_verdict(
            entry, 0, "PASS", "", {"overall_verdict": "PASS"}, None
        )
        assert exec_st.value == "EXCLUDED_STUB"
        assert sci_v.value == "STUB_EXCLUDED"


# ===========================================================================
# 6. GitHub Owner-Gate Security & Fault Injection (12 tests)
# ===========================================================================
class TestGitHubOwnerGateSecurity:
    """Exercise tspitbull1 (id=353578039, push=true) owner gate & upstream fault handling."""

    def _setup_run_with_token(
        self,
        start_cge_server: Callable[..., Any],
        mock_github: mock_servers.MockGitHubServer,
        token: str,
        preset: str,
    ) -> tuple[Any, str]:
        mock_github.register_token(token, preset)
        srv = start_cge_server({"CGE_GITHUB_API_URL": mock_github.base_url})
        tok_resp = _set_token(srv.base_url, token)
        assert tok_resp.status == 200
        run = _create_completed_minimal_run(srv.base_url)
        return srv, run["run_id"]

    def test_t2_gh_spoofed_login_wrong_id_returns_403(
        self,
        start_cge_server: Callable[..., Any],
        mock_github: mock_servers.MockGitHubServer,
    ) -> None:
        srv, run_id = self._setup_run_with_token(start_cge_server, mock_github, _TOK_SPOOFED, "spoofed_login_wrong_id")
        status = helpers.http_request("GET", f"{srv.base_url}/api/github/status").json()
        assert status["is_owner"] is False
        up = helpers.http_request("POST", f"{srv.base_url}/api/runs/{run_id}/upload", json_body={"branch": "benchmark-results"})
        assert up.status == 403
        assert mock_github.put_files("benchmark-results") == {}
        mock_github.assert_no_token_leak(_TOK_SPOOFED, up.text)

    def test_t2_gh_owner_case_variant_allowed(
        self,
        start_cge_server: Callable[..., Any],
        mock_github: mock_servers.MockGitHubServer,
    ) -> None:
        srv, run_id = self._setup_run_with_token(start_cge_server, mock_github, _TOK_OWNER_CASE, "owner_case_variant")
        status = helpers.http_request("GET", f"{srv.base_url}/api/github/status").json()
        assert status["is_owner"] is True
        up = helpers.http_request("POST", f"{srv.base_url}/api/runs/{run_id}/upload", json_body={"branch": "benchmark-results"})
        assert up.status == 200, f"Case variant owner upload failed: {up.status} {up.text[:200]}"
        assert len(mock_github.put_files("benchmark-results")) >= 1
        mock_github.assert_no_main_writes()

    def test_t2_gh_owner_push_false_returns_403(
        self,
        start_cge_server: Callable[..., Any],
        mock_github: mock_servers.MockGitHubServer,
    ) -> None:
        srv, run_id = self._setup_run_with_token(start_cge_server, mock_github, _TOK_NO_PUSH, "owner_no_push")
        status = helpers.http_request("GET", f"{srv.base_url}/api/github/status").json()
        assert status["is_owner"] is False
        assert status["has_push_permission"] is False
        up = helpers.http_request("POST", f"{srv.base_url}/api/runs/{run_id}/upload", json_body={"branch": "benchmark-results"})
        assert up.status == 403
        assert mock_github.put_files("benchmark-results") == {}

    def test_t2_gh_empty_oauth_scopes_accepted(
        self,
        start_cge_server: Callable[..., Any],
        mock_github: mock_servers.MockGitHubServer,
    ) -> None:
        srv, run_id = self._setup_run_with_token(start_cge_server, mock_github, _TOK_OWNER, "owner_app_token")
        status = helpers.http_request("GET", f"{srv.base_url}/api/github/status").json()
        assert status["is_owner"] is True
        assert status["has_push_permission"] is True
        up = helpers.http_request("POST", f"{srv.base_url}/api/runs/{run_id}/upload", json_body={"branch": "benchmark-results"})
        assert up.status == 200
        mock_github.assert_no_main_writes()

    def test_t2_gh_missing_push_key_returns_403(
        self,
        start_cge_server: Callable[..., Any],
        mock_github: mock_servers.MockGitHubServer,
    ) -> None:
        srv, run_id = self._setup_run_with_token(
            start_cge_server, mock_github, _TOK_MISSING_PUSH, "owner_missing_push_key"
        )
        status = helpers.http_request("GET", f"{srv.base_url}/api/github/status").json()
        assert status["is_owner"] is False
        up = helpers.http_request("POST", f"{srv.base_url}/api/runs/{run_id}/upload", json_body={"branch": "benchmark-results"})
        assert up.status == 403
        assert mock_github.put_files("benchmark-results") == {}

    def test_t2_gh_mock_401_bad_credentials(
        self,
        start_cge_server: Callable[..., Any],
        mock_github: mock_servers.MockGitHubServer,
    ) -> None:
        mock_github.inject_error("/user", 401, {"message": "Bad credentials"})
        srv = start_cge_server({"CGE_GITHUB_API_URL": mock_github.base_url})
        _set_token(srv.base_url, _TOK_401)
        run = _create_completed_minimal_run(srv.base_url)

        status_resp = helpers.http_request("GET", f"{srv.base_url}/api/github/status")
        assert status_resp.status == 200
        st = status_resp.json()
        assert st["authenticated"] is False and st["is_owner"] is False
        up = helpers.http_request("POST", f"{srv.base_url}/api/runs/{run['run_id']}/upload", json_body={"branch": "benchmark-results"})
        assert up.status in (401, 403)
        mock_github.assert_no_token_leak(_TOK_401, status_resp.text, up.text)

    def test_t2_gh_mock_403_upstream_forbidden(
        self,
        start_cge_server: Callable[..., Any],
        mock_github: mock_servers.MockGitHubServer,
    ) -> None:
        mock_github.register_token(_TOK_403, "owner_app_token")
        mock_github.inject_error("/repos/tspitbull1/CGE-Studio", 403, {"message": "API rate limit exceeded"})
        srv = start_cge_server({"CGE_GITHUB_API_URL": mock_github.base_url})
        _set_token(srv.base_url, _TOK_403)
        run = _create_completed_minimal_run(srv.base_url)

        st = helpers.http_request("GET", f"{srv.base_url}/api/github/status").json()
        assert st["is_owner"] is False
        up = helpers.http_request("POST", f"{srv.base_url}/api/runs/{run['run_id']}/upload", json_body={"branch": "benchmark-results"})
        assert up.status == 403
        assert mock_github.put_files("benchmark-results") == {}
        mock_github.assert_no_token_leak(_TOK_403, up.text)

    def test_t2_gh_mock_500_upstream_error_no_leak(
        self,
        start_cge_server: Callable[..., Any],
        mock_github: mock_servers.MockGitHubServer,
    ) -> None:
        srv, run_id = self._setup_run_with_token(start_cge_server, mock_github, _TOK_500, "owner_app_token")
        mock_github.inject_error(
            "/repos/tspitbull1/CGE-Studio/contents/",
            500,
            {"message": "Internal Server Error"},
            methods={"PUT"},
        )
        up = helpers.http_request("POST", f"{srv.base_url}/api/runs/{run_id}/upload", json_body={"branch": "benchmark-results"})
        assert up.status >= 400, f"Expected failure on upstream 500 PUT, got {up.status}"
        assert "Traceback" not in up.text
        mock_github.assert_no_token_leak(_TOK_500, up.text)

    def test_t2_gh_refuses_main_and_master_client_side(
        self,
        start_cge_server: Callable[..., Any],
        mock_github: mock_servers.MockGitHubServer,
    ) -> None:
        srv, run_id = self._setup_run_with_token(start_cge_server, mock_github, _TOK_OWNER, "owner_app_token")
        for bad_branch in ("main", "refs/heads/main", "master"):
            up = helpers.http_request(
                "POST",
                f"{srv.base_url}/api/runs/{run_id}/upload",
                json_body={"branch": bad_branch},
            )
            assert up.status in (400, 403, 422), f"Branch {bad_branch!r} must be refused client-side, got {up.status}"
        mutating = [r for r in mock_github.requests if r.method in ("PUT", "PATCH", "POST")]
        assert mutating == [], f"Forbidden branch reached mock API with mutating calls: {[r.path for r in mutating]}"

    def test_t2_gh_never_sends_force_true_on_git_refs(
        self,
        start_cge_server: Callable[..., Any],
        mock_github: mock_servers.MockGitHubServer,
    ) -> None:
        srv, run_id = self._setup_run_with_token(start_cge_server, mock_github, _TOK_OWNER, "owner_app_token")
        u1 = helpers.http_request("POST", f"{srv.base_url}/api/runs/{run_id}/upload", json_body={"branch": "benchmark-results"})
        u2 = helpers.http_request("POST", f"{srv.base_url}/api/runs/{run_id}/upload", json_body={"branch": "benchmark-results"})
        assert u1.status == 200 and u2.status == 200
        for req in mock_github.requests:
            if "/git/ref" in req.path and isinstance(req.json_body, dict):
                assert not bool(req.json_body.get("force")), f"force=true sent on {req.method} {req.path}"
        mock_github.assert_no_main_writes()

    def test_t2_gh_non_owner_collaborator_with_push_returns_403(
        self,
        start_cge_server: Callable[..., Any],
        mock_github: mock_servers.MockGitHubServer,
    ) -> None:
        srv, run_id = self._setup_run_with_token(
            start_cge_server, mock_github, _TOK_COLLAB_PUSH, "non_owner_with_push"
        )
        st = helpers.http_request("GET", f"{srv.base_url}/api/github/status").json()
        assert st["login"] == "collaborator"
        assert st["has_push_permission"] is True
        assert st["is_owner"] is False
        up = helpers.http_request("POST", f"{srv.base_url}/api/runs/{run_id}/upload", json_body={"branch": "benchmark-results"})
        assert up.status == 403
        assert mock_github.put_files("benchmark-results") == {}

    def test_t2_gh_update_existing_file_fetches_blob_sha_no_409(
        self,
        start_cge_server: Callable[..., Any],
        mock_github: mock_servers.MockGitHubServer,
    ) -> None:
        srv, run_id = self._setup_run_with_token(start_cge_server, mock_github, _TOK_OWNER, "owner_app_token")
        u1 = helpers.http_request("POST", f"{srv.base_url}/api/runs/{run_id}/upload", json_body={"branch": "benchmark-results"})
        assert u1.status == 200
        first_records = mock_github.file_records("benchmark-results")
        assert first_records, "Initial upload wrote zero files"

        req_count_before = len(mock_github.requests)
        u2 = helpers.http_request("POST", f"{srv.base_url}/api/runs/{run_id}/upload", json_body={"branch": "benchmark-results"})
        assert u2.status == 200, f"Second upload hit conflict/error instead of fetching blob sha: {u2.status} {u2.text[:300]}"

        second_reqs = mock_github.requests[req_count_before:]
        gets = [r for r in second_reqs if r.method == "GET" and "/contents/" in r.path]
        puts = [r for r in second_reqs if r.method == "PUT" and "/contents/" in r.path]
        assert gets and puts, "Expected GET /contents/ to fetch existing blob sha before PUT /contents/"
        for put in puts:
            assert put.status in (200, 201), f"PUT returned {put.status} (expected no 409)"
            assert isinstance(put.json_body, dict) and put.json_body.get("sha"), f"Missing sha on update PUT {put.path}"


# ===========================================================================
# 7. CLI Boundary & Offline/No-Browser Mode (7 tests)
# ===========================================================================
class TestCLIBoundaries:
    """Exercise CLI error handling, offline HF_ENDPOINT, and headless DISPLAY-unset operation."""

    def test_t2_cli_unknown_subcommand_exits_nonzero(
        self,
        require_cli: None,
        isolated_env: dict[str, str],
    ) -> None:
        proc = helpers.run_cli(["bogus-subcommand-xyz"], env=isolated_env, timeout=20.0)
        assert proc.returncode != 0
        assert (proc.stdout + proc.stderr).strip() != ""

    def test_t2_cli_invalid_flags_mode_lang_fmt(
        self,
        require_cli: None,
        isolated_env: dict[str, str],
    ) -> None:
        p_mode = helpers.run_cli(["run", "--mode", "invalid_mode"], env=isolated_env, timeout=20.0)
        p_lang = helpers.run_cli(["report", "nonexistent", "--lang", "xx"], env=isolated_env, timeout=20.0)
        p_fmt = helpers.run_cli(["report", "nonexistent", "--fmt", "xml"], env=isolated_env, timeout=20.0)
        assert p_mode.returncode != 0
        assert p_lang.returncode != 0
        assert p_fmt.returncode != 0

    def test_t2_cli_upload_non_owner_exits_nonzero(
        self,
        start_cge_server: Callable[..., Any],
        mock_github: mock_servers.MockGitHubServer,
    ) -> None:
        mock_github.register_token(_TOK_GUEST_RO, "non_owner_readonly")
        srv = start_cge_server({"CGE_GITHUB_API_URL": mock_github.base_url})
        run = _create_completed_minimal_run(srv.base_url)

        cli_env = dict(srv.env)
        cli_env["CGE_GITHUB_API_URL"] = mock_github.base_url
        cli_env["GITHUB_TOKEN"] = _TOK_GUEST_RO
        proc = helpers.run_cli(["upload", run["run_id"]], env=cli_env, timeout=30.0)
        assert proc.returncode != 0, f"Expected non-zero exit for non-owner CLI upload, stdout={proc.stdout!r}"
        assert mock_github.put_files("benchmark-results") == {}

    def test_t2_cli_run_unknown_test_ids_exits_nonzero(
        self,
        require_cli: None,
        isolated_env: dict[str, str],
    ) -> None:
        proc = helpers.run_cli(["run", "--tests", "unknown_test_id_xyz_999"], env=isolated_env, timeout=30.0)
        assert proc.returncode != 0
        assert (proc.stdout + proc.stderr).strip() != ""

    def test_t2_cli_serve_no_browser_serves_http(
        self,
        require_server: None,
        require_cli: None,
        require_server_deps: None,
        isolated_env: dict[str, str],
        repo_root: Path,
    ) -> None:
        port = helpers.free_port()
        env = dict(isolated_env)
        env.pop("DISPLAY", None)
        env["BROWSER"] = "/bin/false"
        proc = subprocess.Popen(
            [sys.executable, "-m", "cge_bench.cli", "serve", "--host", "127.0.0.1", "--port", str(port), "--no-browser"],
            cwd=str(repo_root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            resp = helpers.wait_for_http(f"http://127.0.0.1:{port}/api/health", timeout=20.0, process=proc)
            assert resp.status == 200
            assert proc.poll() is None
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)

    def test_t2_cli_unreachable_hf_endpoint_clean_error(
        self,
        start_cge_server: Callable[..., Any],
    ) -> None:
        closed_port = helpers.free_port()
        srv = start_cge_server({"HF_ENDPOINT": f"http://127.0.0.1:{closed_port}"})
        resp = helpers.http_request(
            "POST",
            f"{srv.base_url}/api/models/search",
            json_body={"query": "tiny-llama", "limit": 5},
            timeout=20.0,
        )
        assert resp.status >= 400, f"Expected error for unreachable HF_ENDPOINT, got {resp.status}"
        assert "Traceback" not in resp.text
        assert helpers.http_request("GET", f"{srv.base_url}/api/health").status == 200

    def test_t2_cli_display_unset_runs_cleanly(
        self,
        require_cli: None,
        isolated_env: dict[str, str],
    ) -> None:
        env = dict(isolated_env)
        env.pop("DISPLAY", None)
        doc_proc = helpers.run_cli(["doctor"], env=env, timeout=30.0)
        cat_proc = helpers.run_cli(["catalog"], env=env, timeout=30.0)
        assert doc_proc.returncode == 0, f"doctor failed without DISPLAY: {doc_proc.stderr}"
        assert cat_proc.returncode == 0, f"catalog failed without DISPLAY: {cat_proc.stderr}"
        assert "192" in cat_proc.stdout
