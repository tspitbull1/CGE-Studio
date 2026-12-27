"""Tier 1 E2E tests: Models/Probe (6), Multi-Model/Match (6), and Runner/Two-Axis (7).

Strictly opaque-box against ``PROJECT.md`` public contracts. Zero module-level imports
of optional or unbuilt packages so repo-wide CI collection remains green.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import pytest

import helpers

VALID_EXECUTION_STATUSES = frozenset(
    {
        "PASSED",
        "FAILED",
        "ERROR",
        "TIMEOUT",
        "SKIPPED_INCOMPATIBLE",
        "SKIPPED_MISSING_ASSET",
        "EXCLUDED_STUB",
        "CANCELLED",
    }
)
VALID_SCIENTIFIC_VERDICTS = frozenset(
    {
        "POSITIVE_SUPPORTED",
        "POSITIVE_PASS",
        "INCONCLUSIVE",
        "PARTIAL",
        "NEGATIVE_FALSIFIED",
        "NEGATIVE_FAIL",
        "ORACLE_CEILING_ONLY",
        "RECORDED_NO_THRESHOLD",
        "CONTRACT_VERIFIED",
        "STUB_EXCLUDED",
        "NOT_APPLICABLE",
    }
)
POSITIVE_VERDICTS = frozenset({"POSITIVE_SUPPORTED", "POSITIVE_PASS"})
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _unwrap_list(payload: Any, keys: tuple[str, ...]) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in keys:
            if isinstance(payload.get(key), list):
                return payload[key]
    raise AssertionError(f"Expected list or dict with one of {keys}, got {type(payload).__name__}: {str(payload)[:250]}")


def _unwrap_model(payload: Any) -> dict[str, Any]:
    if isinstance(payload, dict) and "model_id" in payload:
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("model"), dict) and "model_id" in payload["model"]:
        return payload["model"]
    raise AssertionError(f"Unexpected model payload: {str(payload)[:300]}")


def _unwrap_match_map(payload: Any) -> dict[str, dict[str, Any]]:
    if isinstance(payload, dict):
        decisions = payload.get("decisions", payload.get("match_decisions"))
        if isinstance(decisions, list):
            return {d["test_id"]: d for d in decisions}
        if isinstance(decisions, dict):
            return decisions
        if payload and all(isinstance(v, dict) and "compatible" in v for v in payload.values()):
            return payload
    if isinstance(payload, list):
        return {d["test_id"]: d for d in payload}
    raise AssertionError(f"Unexpected /api/match payload shape: {str(payload)[:300]}")


def _catalog_by_path(base_url: str, timeout: int) -> dict[str, dict[str, Any]]:
    resp = helpers.http_request("GET", f"{base_url}/api/catalog", timeout=timeout)
    assert resp.status == 200, f"GET /api/catalog failed ({resp.status}): {resp.text[:300]}"
    entries = _unwrap_list(resp.json(), ("entries", "items", "tests", "catalog"))
    return {e["path"]: e for e in entries}


def _register_local_model(base_url: str, path: Path, display_name: str, timeout: int) -> dict[str, Any]:
    resp = helpers.http_request(
        "POST",
        f"{base_url}/api/models/register-local",
        json_body={"path": str(path), "display_name": display_name},
        timeout=timeout,
    )
    assert resp.status in (200, 201), f"register-local failed ({resp.status}): {resp.text[:400]}"
    return _unwrap_model(resp.json())


def _register_api_model(base_url: str, api_url: str, model_name: str, timeout: int) -> dict[str, Any]:
    resp = helpers.http_request(
        "POST",
        f"{base_url}/api/models/register-api",
        json_body={"base_url": api_url, "api_model_name": model_name},
        timeout=timeout,
    )
    assert resp.status in (200, 201), f"register-api failed ({resp.status}): {resp.text[:400]}"
    return _unwrap_model(resp.json())


def _start_run(
    base_url: str,
    test_ids: list[str],
    *,
    model_ids: list[str] | None = None,
    mode: str = "fast",
    timeout: int = 60,
    auto_upload: bool = False,
) -> str:
    payload: dict[str, Any] = {
        "test_ids": test_ids,
        "model_ids": model_ids or [],
        "mode": mode,
        "auto_upload": auto_upload,
    }
    resp = helpers.http_request("POST", f"{base_url}/api/runs", json_body=payload, timeout=timeout)
    assert resp.status in (200, 201, 202), f"POST /api/runs failed ({resp.status}): {resp.text[:400]}"
    data = resp.json()
    run_id = data.get("run_id") or data.get("id")
    assert run_id and isinstance(run_id, str), f"POST /api/runs missing run_id: {data}"
    return run_id


def _wait_for_run(base_url: str, run_id: str, timeout: int = 60) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last_state: dict[str, Any] = {}
    while time.monotonic() < deadline:
        resp = helpers.http_request("GET", f"{base_url}/api/runs/{run_id}", timeout=min(10.0, timeout))
        assert resp.status == 200, f"GET /api/runs/{run_id} failed ({resp.status}): {resp.text[:300]}"
        last_state = resp.json()
        if last_state.get("status") in ("completed", "failed", "cancelled"):
            return last_state
        time.sleep(0.25)
    raise TimeoutError(f"Run {run_id} did not reach terminal state within {timeout}s; last status={last_state.get('status')}")


def _discover_run_test_selector(help_text: str) -> str | None:
    for candidate in ("--test-ids", "--tests", "--test-id", "--test", "--ids"):
        if candidate in help_text:
            return candidate
    return None


# ---------------------------------------------------------------------------
# Group 1: Models, Download & Capability Probe (6 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_presets_endpoint_lists_cpu_friendly_models(cge_server: Any, e2e_timeout: int) -> None:
    resp = helpers.http_request("GET", f"{cge_server.base_url}/api/presets", timeout=e2e_timeout)
    assert resp.status == 200, f"GET /api/presets returned {resp.status}: {resp.text[:300]}"
    presets = _unwrap_list(resp.json(), ("presets", "items", "models"))
    assert len(presets) >= 1, "Expected at least one curated CPU-friendly preset"
    for preset in presets:
        repo_id = preset.get("repo_id") or preset.get("id") or preset.get("source_uri")
        assert isinstance(repo_id, str) and repo_id.strip(), f"Preset missing repo identifier: {preset}"
        has_size_meta = any(k in preset for k in ("est_ram_gb", "size_mb", "approx_size_mb", "ram_gb", "size_label"))
        assert has_size_meta, f"Preset missing size/RAM metadata: {preset}"


@pytest.mark.tier1
def test_t1_hf_search_and_info_via_mock_hub(
    start_cge_server: Any,
    mock_hf_hub: Any,
    require_hf_deps: None,
    e2e_timeout: int,
) -> None:
    handle = start_cge_server(
        env_overrides={
            "HF_ENDPOINT": mock_hf_hub.base_url,
            "HF_HUB_OFFLINE": None,
        }
    )
    search_resp = helpers.http_request(
        "POST",
        f"{handle.base_url}/api/models/search",
        json_body={"query": "tiny", "limit": 10},
        timeout=e2e_timeout,
    )
    assert search_resp.status == 200, f"HF search failed ({search_resp.status}): {search_resp.text[:400]}"
    results = _unwrap_list(search_resp.json(), ("results", "models", "items"))
    found_ids = {str(r.get("repo_id") or r.get("id") or r.get("modelId")) for r in results}
    assert "mock-org/tiny-llama-e2e" in found_ids or "mock-org/tiny-gpt2-e2e" in found_ids, f"Mock HF results missing: {found_ids}"

    info_resp = helpers.http_request(
        "POST",
        f"{handle.base_url}/api/models/hf-info",
        json_body={"repo_id": "mock-org/tiny-llama-e2e"},
        timeout=e2e_timeout,
    )
    assert info_resp.status == 200, f"HF info failed ({info_resp.status}): {info_resp.text[:400]}"
    info = info_resp.json()
    assert str(info.get("repo_id") or info.get("id") or info.get("modelId")) == "mock-org/tiny-llama-e2e"
    assert len(mock_hf_hub.requests) >= 1, "Expected requests hitting local MockHFHubServer"


@pytest.mark.tier1
def test_t1_hf_download_sse_progress_and_register(
    start_cge_server: Any,
    mock_hf_hub: Any,
    synthetic_hf_model_dir: Any,
    require_hf_deps: None,
    e2e_timeout: int,
) -> None:
    src_dir = synthetic_hf_model_dir("hub_payload_llama", arch="llama")
    files = {p.name: p.read_bytes() for p in src_dir.iterdir() if p.is_file()}
    total_size = sum(len(v) for v in files.values())
    mock_hf_hub.add_model("mock-org/tiny-dl-e2e", files=files, total_size_bytes=total_size)

    handle = start_cge_server(
        env_overrides={
            "HF_ENDPOINT": mock_hf_hub.base_url,
            "HF_HUB_OFFLINE": None,
        }
    )
    dl_resp = helpers.http_request(
        "POST",
        f"{handle.base_url}/api/models/download",
        json_body={"repo_id": "mock-org/tiny-dl-e2e"},
        timeout=e2e_timeout,
    )
    assert dl_resp.status in (200, 201, 202), f"HF download failed ({dl_resp.status}): {dl_resp.text[:400]}"
    job_id = dl_resp.json().get("job_id") or dl_resp.json().get("id")
    assert job_id and isinstance(job_id, str), f"Missing job_id in download response: {dl_resp.text}"

    events = helpers.read_sse_events(
        f"{handle.base_url}/api/models/downloads/{job_id}/events",
        timeout=min(45, e2e_timeout),
        stop_events={"completed", "complete", "done", "error", "failed", "cancelled"},
        stop_predicate=lambda ev: any(
            token in ev.data.lower() for token in ('"status": "completed"', '"status":"completed"', '"status": "done"', '"status":"done"')
        ),
    )
    assert events, "Expected at least one SSE progress/completion event from HF download"

    deadline = time.monotonic() + min(30, e2e_timeout)
    matched: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        list_resp = helpers.http_request("GET", f"{handle.base_url}/api/models", timeout=e2e_timeout)
        assert list_resp.status == 200
        models = _unwrap_list(list_resp.json(), ("models", "items"))
        for m in models:
            if "tiny-dl-e2e" in str(m.get("source_uri", "")) or "tiny-dl-e2e" in str(m.get("display_name", "")):
                matched = m
                break
        if matched is not None:
            break
        time.sleep(0.25)

    assert matched is not None, "Downloaded HF model mock-org/tiny-dl-e2e was not registered in /api/models"
    assert matched["kind"] in ("HF_HUB", "HF_LOCAL")
    assert matched["block_accessor"] == "model.layers"
    assert matched["supports_hooks"] is True
    assert matched["black_box_only"] is False


@pytest.mark.tier1
def test_t1_register_local_hf_llama_and_gpt2_capabilities(
    cge_server: Any,
    synthetic_hf_model_dir: Any,
    e2e_timeout: int,
) -> None:
    llama_dir = synthetic_hf_model_dir("t1_llama", arch="llama", num_layers=2, hidden_size=32, num_heads=2)
    gpt2_dir = synthetic_hf_model_dir("t1_gpt2", arch="gpt2", num_layers=2, hidden_size=32, num_heads=2)

    llama = _register_local_model(cge_server.base_url, llama_dir, "Tiny Llama T1", e2e_timeout)
    assert llama["kind"] == "HF_LOCAL"
    assert llama["block_accessor"] == "model.layers"
    assert llama["num_layers"] == 2
    assert llama["hidden_size"] == 32
    assert llama["supports_hooks"] is True
    assert llama["supports_hidden_states"] is True
    assert llama["supports_logits"] is True
    assert llama["supports_gradients"] is True
    assert llama["supports_generation"] is True
    assert llama["black_box_only"] is False
    assert HEX64_RE.match(str(llama["config_sha256"])), f"Expected 64-char config_sha256: {llama['config_sha256']}"

    gpt2 = _register_local_model(cge_server.base_url, gpt2_dir, "Tiny GPT2 T1", e2e_timeout)
    assert gpt2["kind"] == "HF_LOCAL"
    assert gpt2["block_accessor"] == "transformer.h"
    assert gpt2["num_layers"] == 2
    assert gpt2["hidden_size"] == 32
    assert gpt2["supports_hooks"] is True
    assert gpt2["black_box_only"] is False


@pytest.mark.tier1
def test_t1_register_openai_api_black_box_model(
    cge_server: Any,
    mock_openai: Any,
    e2e_timeout: int,
) -> None:
    model = _register_api_model(cge_server.base_url, mock_openai.base_url, "mock-gpt-tiny", e2e_timeout)
    assert model["kind"] == "BLACK_BOX_API"
    assert model["black_box_only"] is True
    assert model["supports_hooks"] is False
    assert model["supports_hidden_states"] is False
    assert model["supports_gradients"] is False
    assert model["supports_generation"] is True
    assert mock_openai.requests, "Expected capability probe to hit MockOpenAIAPIServer"


@pytest.mark.tier1
def test_t1_model_library_persistence_and_delete(
    cge_server: Any,
    synthetic_hf_model_dir: Any,
    e2e_timeout: int,
) -> None:
    llama_dir = synthetic_hf_model_dir("t1_delete_llama", arch="llama")
    registered = _register_local_model(cge_server.base_url, llama_dir, "Delete Me Llama", e2e_timeout)
    model_id = registered["model_id"]

    list_before = helpers.http_request("GET", f"{cge_server.base_url}/api/models", timeout=e2e_timeout)
    assert list_before.status == 200
    ids_before = {m["model_id"] for m in _unwrap_list(list_before.json(), ("models", "items"))}
    assert model_id in ids_before

    del_resp = helpers.http_request("DELETE", f"{cge_server.base_url}/api/models/{model_id}", timeout=e2e_timeout)
    assert del_resp.status in (200, 204), f"DELETE failed ({del_resp.status}): {del_resp.text[:300]}"

    list_after = helpers.http_request("GET", f"{cge_server.base_url}/api/models", timeout=e2e_timeout)
    assert list_after.status == 200
    ids_after = {m["model_id"] for m in _unwrap_list(list_after.json(), ("models", "items"))}
    assert model_id not in ids_after
    assert llama_dir.is_dir() and (llama_dir / "config.json").is_file(), "Default delete must not erase local user model dir"


# ---------------------------------------------------------------------------
# Group 2: Multi-Model & Auto Compatibility Matching (6 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_match_no_model_selects_portable_and_no_llm(cge_server: Any, e2e_timeout: int) -> None:
    by_path = _catalog_by_path(cge_server.base_url, e2e_timeout)
    resp = helpers.http_request(
        "POST",
        f"{cge_server.base_url}/api/match",
        json_body={"model_ids": []},
        timeout=e2e_timeout,
    )
    assert resp.status == 200, f"POST /api/match failed ({resp.status}): {resp.text[:400]}"
    decisions = _unwrap_match_map(resp.json())
    assert len(decisions) == 192, f"Expected 192 match decisions, got {len(decisions)}"

    portable_ids = [
        e["id"]
        for e in by_path.values()
        if e["execution_tier"] in ("NO_LLM", "PYTEST_PORTABLE") and not e["is_stub"]
    ]
    assert portable_ids, "Expected portable/NO_LLM entries in catalog"
    compatible_portable = [tid for tid in portable_ids if decisions[tid]["compatible"] and decisions[tid]["auto_selected"]]
    assert len(compatible_portable) >= 10, f"Expected portable/NO_LLM tests auto-selected without model, got {len(compatible_portable)}"

    stub_id = by_path["scripts/run_mem_reader_benchmark.py"]["id"]
    assert decisions[stub_id]["auto_selected"] is False


@pytest.mark.tier1
def test_t1_match_local_hf_selects_whitebox_and_skips_guppy_only(
    cge_server: Any,
    synthetic_hf_model_dir: Any,
    e2e_timeout: int,
) -> None:
    env = helpers.http_request("GET", f"{cge_server.base_url}/api/environment", timeout=e2e_timeout).json()
    by_path = _catalog_by_path(cge_server.base_url, e2e_timeout)
    llama_dir = synthetic_hf_model_dir("t1_match_llama", arch="llama")
    llama = _register_local_model(cge_server.base_url, llama_dir, "Match Llama", e2e_timeout)

    empty_match = _unwrap_match_map(
        helpers.http_request("POST", f"{cge_server.base_url}/api/match", json_body={"model_ids": []}, timeout=e2e_timeout).json()
    )
    hf_match = _unwrap_match_map(
        helpers.http_request(
            "POST", f"{cge_server.base_url}/api/match", json_body={"model_ids": [llama["model_id"]]}, timeout=e2e_timeout
        ).json()
    )
    assert len(hf_match) == 192
    empty_compat = sum(1 for d in empty_match.values() if d["compatible"])
    hf_compat = sum(1 for d in hf_match.values() if d["compatible"])
    assert hf_compat > empty_compat, f"Expected HF model to unlock more compatible tests ({hf_compat} vs {empty_compat})"

    whitebox_selected = [
        e["id"]
        for e in by_path.values()
        if e["execution_tier"] in ("HF_DIRECT", "HF_UNIV_ADAPTER") and hf_match[e["id"]]["compatible"]
    ]
    assert whitebox_selected, "Expected HF_DIRECT / HF_UNIV_ADAPTER tests compatible with local HF Llama"

    if not env["has_guppylm"]:
        guppy_only = [e["id"] for e in by_path.values() if e["execution_tier"] == "GUPPY_MORB_ONLY"]
        assert guppy_only
        for tid in guppy_only:
            assert hf_match[tid]["compatible"] is False, f"Guppy-only entry {tid} should not match without GuppyLM"
            assert str(hf_match[tid].get("reason_code", "")).strip()


@pytest.mark.tier1
def test_t1_match_black_box_api_skips_whitebox_hook_tests(
    cge_server: Any,
    synthetic_hf_model_dir: Any,
    mock_openai: Any,
    e2e_timeout: int,
) -> None:
    by_path = _catalog_by_path(cge_server.base_url, e2e_timeout)
    llama = _register_local_model(cge_server.base_url, synthetic_hf_model_dir("t1_cmp_llama", arch="llama"), "Cmp Llama", e2e_timeout)
    api = _register_api_model(cge_server.base_url, mock_openai.base_url, "mock-gpt-tiny", e2e_timeout)

    hf_match = _unwrap_match_map(
        helpers.http_request(
            "POST", f"{cge_server.base_url}/api/match", json_body={"model_ids": [llama["model_id"]]}, timeout=e2e_timeout
        ).json()
    )
    api_match = _unwrap_match_map(
        helpers.http_request(
            "POST", f"{cge_server.base_url}/api/match", json_body={"model_ids": [api["model_id"]]}, timeout=e2e_timeout
        ).json()
    )

    whitebox_entries = [e for e in by_path.values() if e["access_depth"] in ("WHITEBOX_HOOKS", "WHITEBOX_GRAD")]
    assert whitebox_entries
    for entry in whitebox_entries:
        dec = api_match[entry["id"]]
        assert dec["auto_selected"] is False, f"Whitebox entry {entry['id']} must not be auto-selected for black-box API"
        assert dec["execution_mode"] in ("black_box_skipped", "incompatible"), f"Unexpected mode for black-box skip: {dec}"

    hf_compat = sum(1 for d in hf_match.values() if d["compatible"])
    api_compat = sum(1 for d in api_match.values() if d["compatible"])
    assert api_compat < hf_compat, f"Black-box API compatible count ({api_compat}) should be < HF whitebox ({hf_compat})"


@pytest.mark.tier1
def test_t1_match_multi_model_pair_enables_comparison_mode(
    cge_server: Any,
    synthetic_hf_model_dir: Any,
    e2e_timeout: int,
) -> None:
    llama = _register_local_model(cge_server.base_url, synthetic_hf_model_dir("t1_pair_llama", arch="llama"), "Pair Llama", e2e_timeout)
    gpt2 = _register_local_model(cge_server.base_url, synthetic_hf_model_dir("t1_pair_gpt2", arch="gpt2"), "Pair GPT2", e2e_timeout)
    pair_ids = [llama["model_id"], gpt2["model_id"]]

    match_resp = helpers.http_request(
        "POST",
        f"{cge_server.base_url}/api/match",
        json_body={"model_ids": pair_ids},
        timeout=e2e_timeout,
    )
    assert match_resp.status == 200
    decisions = _unwrap_match_map(match_resp.json())
    assert len(decisions) == 192

    by_path = _catalog_by_path(cge_server.base_url, e2e_timeout)
    multi_entries = [e for e in by_path.values() if e.get("supports_multi_model") and e["execution_tier"] == "HF_ADAPTED_MULTI"]
    assert multi_entries, "Expected HF_ADAPTED_MULTI entries in catalog"
    assert any(decisions[e["id"]]["compatible"] for e in multi_entries), "Expected at least one multi-model entry compatible for Llama+GPT2 pair"

    cat_resp = helpers.http_request(
        "GET",
        f"{cge_server.base_url}/api/catalog?model_ids={','.join(pair_ids)}",
        timeout=e2e_timeout,
    )
    assert cat_resp.status == 200
    cat_entries = _unwrap_list(cat_resp.json(), ("entries", "items", "tests", "catalog"))
    assert len(cat_entries) == 192


@pytest.mark.tier1
def test_t1_match_stub_never_auto_selected_even_with_models(
    cge_server: Any,
    synthetic_hf_model_dir: Any,
    e2e_timeout: int,
) -> None:
    by_path = _catalog_by_path(cge_server.base_url, e2e_timeout)
    stub_id = by_path["scripts/run_mem_reader_benchmark.py"]["id"]
    llama = _register_local_model(cge_server.base_url, synthetic_hf_model_dir("t1_stub_llama", arch="llama"), "Stub Check Llama", e2e_timeout)

    for model_ids in ([], [llama["model_id"]]):
        resp = helpers.http_request(
            "POST", f"{cge_server.base_url}/api/match", json_body={"model_ids": model_ids}, timeout=e2e_timeout
        )
        assert resp.status == 200
        dec = _unwrap_match_map(resp.json())[stub_id]
        assert dec["auto_selected"] is False, f"Stub must never be auto-selected (model_ids={model_ids}): {dec}"
        assert "stub" in str(dec.get("reason_code", "")).lower() or "stub" in str(dec.get("reason_en", "")).lower()


@pytest.mark.tier1
def test_t1_match_every_incompatible_entry_has_bilingual_reason(
    cge_server: Any,
    mock_openai: Any,
    e2e_timeout: int,
) -> None:
    api = _register_api_model(cge_server.base_url, mock_openai.base_url, "mock-gpt-tiny", e2e_timeout)
    resp = helpers.http_request(
        "POST",
        f"{cge_server.base_url}/api/match",
        json_body={"model_ids": [api["model_id"]]},
        timeout=e2e_timeout,
    )
    assert resp.status == 200
    decisions = _unwrap_match_map(resp.json())
    assert len(decisions) == 192
    incompatible = [d for d in decisions.values() if not d["compatible"]]
    assert incompatible, "Expected incompatible entries for black-box API model"
    for dec in incompatible:
        assert str(dec.get("reason_code", "")).strip(), f"Missing reason_code: {dec}"
        assert str(dec.get("reason_uk", "")).strip(), f"Missing reason_uk: {dec}"
        assert str(dec.get("reason_en", "")).strip(), f"Missing reason_en: {dec}"


# ---------------------------------------------------------------------------
# Group 3: Non-Mutating Runner Engine & Two-Axis Verdicts (7 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_runner_executes_portable_pytest_and_preserves_locks(
    cge_server: Any,
    repo_lock_snapshot: Any,
    e2e_timeout: int,
) -> None:
    by_path = _catalog_by_path(cge_server.base_url, e2e_timeout)
    target_ids = [
        by_path["tests/test_evidence_graph_auditor.py"]["id"],
        by_path["tests/test_repo_consistency.py"]["id"],
    ]
    run_id = _start_run(cge_server.base_url, target_ids, mode="fast", timeout=e2e_timeout)
    run = _wait_for_run(cge_server.base_url, run_id, timeout=max(60, e2e_timeout))
    assert run["status"] == "completed", f"Expected completed run, got {run['status']}: {run.get('summary')}"
    results_by_id = {r["test_id"]: r for r in run["results"]}
    for tid in target_ids:
        res = results_by_id[tid]
        assert res["execution_status"] == "PASSED", f"{tid} failed: {res}"
        assert res["exit_code"] == 0
        assert res["scientific_verdict"] in ("CONTRACT_VERIFIED", "POSITIVE_PASS", "POSITIVE_SUPPORTED")
        assert isinstance(res["latency_sec"], (int, float)) and res["latency_sec"] >= 0
    repo_lock_snapshot.verify()


@pytest.mark.tier1
def test_t1_runner_isolates_test_v180_atg_without_repo_mutation(
    cge_server: Any,
    repo_lock_snapshot: Any,
    repo_root: Path,
    e2e_timeout: int,
) -> None:
    report_path = repo_root / "reports" / "atg" / "Stage18_ATG180_Reproduction.json"
    expected_sha = helpers.DEFAULT_LOCKED_FILES["reports/atg/Stage18_ATG180_Reproduction.json"]
    assert helpers.compute_sha256(report_path) == expected_sha

    by_path = _catalog_by_path(cge_server.base_url, e2e_timeout)
    atg_id = by_path["tests/test_v180_atg.py"]["id"]
    run_id = _start_run(cge_server.base_url, [atg_id], mode="fast", timeout=e2e_timeout)
    run = _wait_for_run(cge_server.base_url, run_id, timeout=max(60, e2e_timeout))
    assert run["status"] == "completed"
    res = run["results"][0]
    assert res["execution_status"] == "PASSED", f"Isolated test_v180_atg.py failed: {res}"
    assert helpers.compute_sha256(report_path) == expected_sha, "test_v180_atg.py mutated Stage18_ATG180_Reproduction.json!"
    repo_lock_snapshot.verify()


@pytest.mark.tier1
def test_t1_runner_sse_streams_events_and_persists_run_history(cge_server: Any, e2e_timeout: int) -> None:
    by_path = _catalog_by_path(cge_server.base_url, e2e_timeout)
    tid = by_path["tests/test_repo_consistency.py"]["id"]
    run_id = _start_run(cge_server.base_url, [tid], mode="fast", timeout=e2e_timeout)

    events = helpers.read_sse_events(
        f"{cge_server.base_url}/api/runs/{run_id}/events",
        timeout=max(45, e2e_timeout),
        stop_events={"run_completed", "completed", "run_failed", "failed", "run_cancelled", "cancelled", "done"},
        stop_predicate=lambda ev: any(
            tok in ev.data.lower() for tok in ('"status": "completed"', '"status":"completed"', '"status": "failed"', '"status":"failed"')
        ),
    )
    assert events, "Expected at least one SSE event from /api/runs/{run_id}/events"

    run = _wait_for_run(cge_server.base_url, run_id, timeout=max(60, e2e_timeout))
    assert run["status"] == "completed"
    assert HEX64_RE.match(str(run.get("manifest_sha256", ""))), f"Expected 64-char manifest_sha256: {run.get('manifest_sha256')}"
    assert isinstance(run.get("summary"), dict) and run["summary"]

    hist_resp = helpers.http_request("GET", f"{cge_server.base_url}/api/runs", timeout=e2e_timeout)
    assert hist_resp.status == 200
    history = _unwrap_list(hist_resp.json(), ("runs", "items"))
    assert any((r.get("run_id") or r.get("id")) == run_id for r in history), f"Run {run_id} missing from GET /api/runs"


@pytest.mark.tier1
def test_t1_runner_stub_entry_yields_excluded_stub_verdict(cge_server: Any, e2e_timeout: int) -> None:
    by_path = _catalog_by_path(cge_server.base_url, e2e_timeout)
    stub_id = by_path["scripts/run_mem_reader_benchmark.py"]["id"]
    run_id = _start_run(cge_server.base_url, [stub_id], mode="fast", timeout=e2e_timeout)
    run = _wait_for_run(cge_server.base_url, run_id, timeout=e2e_timeout)
    assert run["status"] == "completed"
    assert len(run["results"]) == 1
    res = run["results"][0]
    assert res["execution_status"] == "EXCLUDED_STUB", f"Stub must have EXCLUDED_STUB, got {res['execution_status']}"
    assert res["scientific_verdict"] == "STUB_EXCLUDED", f"Stub must have STUB_EXCLUDED, got {res['scientific_verdict']}"
    assert res["scientific_verdict"] not in POSITIVE_VERDICTS


@pytest.mark.tier1
def test_t1_runner_two_axis_no_inflation_and_verdict_fields(cge_server: Any, e2e_timeout: int) -> None:
    by_path = _catalog_by_path(cge_server.base_url, e2e_timeout)
    target_ids = [
        by_path["tests/test_experiment_registry_invariants.py"]["id"],
        by_path["scripts/run_mem_reader_benchmark.py"]["id"],
        by_path["scripts/run_mem13_selective_reader.py"]["id"],
    ]
    run_id = _start_run(cge_server.base_url, target_ids, mode="fast", timeout=e2e_timeout)
    run = _wait_for_run(cge_server.base_url, run_id, timeout=max(60, e2e_timeout))
    assert run["status"] == "completed"
    results = {r["test_id"]: r for r in run["results"]}
    assert len(results) == 3

    for tid, res in results.items():
        assert res["execution_status"] in VALID_EXECUTION_STATUSES, f"Invalid execution_status on {tid}: {res['execution_status']}"
        assert res["scientific_verdict"] in VALID_SCIENTIFIC_VERDICTS, f"Invalid scientific_verdict on {tid}: {res['scientific_verdict']}"
        assert isinstance(res["verdict_rule"], str) and res["verdict_rule"].strip()
        assert isinstance(res["oracle_ceiling_flag"], bool)
        assert isinstance(res["caveat_codes"], list)

    stub_res = results[by_path["scripts/run_mem_reader_benchmark.py"]["id"]]
    assert stub_res["execution_status"] == "EXCLUDED_STUB"
    assert stub_res["scientific_verdict"] == "STUB_EXCLUDED"

    mem13_res = results[by_path["scripts/run_mem13_selective_reader.py"]["id"]]
    assert mem13_res["caveat_codes"], "MEM-13 result must carry caveat_codes"
    assert mem13_res["scientific_verdict"] not in POSITIVE_VERDICTS, "MEM-13 must never be inflated to POSITIVE"

    summary = run["summary"]
    assert isinstance(summary, dict)
    assert any("pass" in k.lower() for k in summary), f"Summary missing execution pass count: {summary}"
    assert any("positive" in k.lower() for k in summary), f"Summary missing scientific positive count: {summary}"


@pytest.mark.tier1
def test_t1_runner_mem06_and_run_artifacts_isolated_under_xdg(
    cge_server: Any,
    isolated_env: dict[str, str],
    repo_lock_snapshot: Any,
    repo_root: Path,
    e2e_timeout: int,
) -> None:
    mem06_report = repo_root / "reports" / "mem" / "Stage6_MEM06_AutonomousLoop_Report.md"
    mem06_pre_sha = helpers.compute_sha256(mem06_report) if mem06_report.is_file() else None

    by_path = _catalog_by_path(cge_server.base_url, e2e_timeout)
    portable_id = by_path["tests/test_repo_consistency.py"]["id"]
    mem06_a_id = by_path["scripts/run_mem06_autonomous_loop.py"]["id"]
    mem06_b_id = by_path["scripts/run_mem06_split_benchmark.py"]["id"]

    run1_id = _start_run(cge_server.base_url, [portable_id], mode="fast", timeout=e2e_timeout)
    run1 = _wait_for_run(cge_server.base_url, run1_id, timeout=max(60, e2e_timeout))
    run2_id = _start_run(cge_server.base_url, [portable_id], mode="fast", timeout=e2e_timeout)
    run2 = _wait_for_run(cge_server.base_url, run2_id, timeout=max(60, e2e_timeout))

    assert run1_id != run2_id
    allowed_roots = (
        Path(isolated_env["XDG_DATA_HOME"]).resolve(),
        Path(isolated_env["CGE_BENCH_HOME"]).resolve(),
    )
    art1 = run1["results"][0].get("artifact_dir")
    art2 = run2["results"][0].get("artifact_dir")
    assert art1 and art2, f"Expected non-null artifact_dir on run results: {art1!r}, {art2!r}"
    assert Path(art1).resolve() != Path(art2).resolve(), "Distinct runs must have isolated artifact directories"
    for art in (art1, art2):
        resolved = Path(art).resolve()
        assert any(resolved.is_relative_to(root) for root in allowed_roots), f"Artifact dir {resolved} escapes XDG roots {allowed_roots}"

    mem06_run_id = _start_run(cge_server.base_url, [mem06_a_id, mem06_b_id], mode="fast", timeout=e2e_timeout)
    mem06_run = _wait_for_run(cge_server.base_url, mem06_run_id, timeout=max(60, e2e_timeout))
    mem06_results = {r["test_id"]: r for r in mem06_run["results"]}
    assert {mem06_a_id, mem06_b_id}.issubset(mem06_results.keys())
    if mem06_results[mem06_a_id].get("artifact_dir") and mem06_results[mem06_b_id].get("artifact_dir"):
        assert Path(mem06_results[mem06_a_id]["artifact_dir"]).resolve() != Path(
            mem06_results[mem06_b_id]["artifact_dir"]
        ).resolve(), "MEM-06 scripts must never collide in artifact_dir"

    if mem06_pre_sha is None:
        assert not mem06_report.exists(), "MEM-06 run unexpectedly created repo report!"
    else:
        assert helpers.compute_sha256(mem06_report) == mem06_pre_sha, "MEM-06 run mutated repo report!"
    repo_lock_snapshot.verify()


@pytest.mark.tier1
def test_t1_runner_cli_fast_run_writes_under_xdg(
    require_cli: None,
    cge_server: Any,
    isolated_env: dict[str, str],
    repo_lock_snapshot: Any,
    repo_root: Path,
    e2e_timeout: int,
) -> None:
    by_path = _catalog_by_path(cge_server.base_url, e2e_timeout)
    tid = by_path["tests/test_repo_consistency.py"]["id"]

    help_proc = helpers.run_cli(["run", "--help"], env=isolated_env, cwd=repo_root, timeout=e2e_timeout)
    assert help_proc.returncode == 0
    help_text = f"{help_proc.stdout}\n{help_proc.stderr}"
    assert "--mode" in help_text, f"cge-bench run --help missing --mode:\n{help_text}"

    selector_flag = _discover_run_test_selector(help_text)
    cli_args = ["run", "--mode", "fast"]
    if selector_flag is not None:
        cli_args.extend([selector_flag, tid])
    else:
        cli_args.append(tid)

    proc = helpers.run_cli(cli_args, env=isolated_env, cwd=repo_root, timeout=max(60, e2e_timeout))
    assert proc.returncode == 0, f"CLI run failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    xdg_candidates = list(Path(isolated_env["XDG_DATA_HOME"]).rglob("*.json")) + list(
        Path(isolated_env["CGE_BENCH_HOME"]).rglob("*.json")
    )
    run_artifacts = []
    for candidate in xdg_candidates:
        try:
            loaded = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(loaded, dict) and "run_id" in loaded and "results" in loaded:
            run_artifacts.append(candidate)
    assert run_artifacts, "CLI fast run did not persist any run JSON artifact under XDG_DATA_HOME/CGE_BENCH_HOME"
    repo_lock_snapshot.verify()
