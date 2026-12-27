"""Stdlib + pytest-only self-checks for the cge-bench E2E test harness.

These tests validate mock servers, HTTP/SSE helpers, host ``gh`` credential
isolation, SHA-256 lock verification, XSS/CDN scanners, UI selectors,
``run_e2e.sh``, and repository hygiene — without requiring ``cge_bench`` or
any optional third-party package.
"""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import os
import subprocess
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import helpers
import mock_servers
import ui_selectors

E2E_DIR = Path(__file__).resolve().parent
REPO_ROOT = helpers.REPO_ROOT

FORBIDDEN_TOP_LEVEL_IMPORTS = frozenset(
    {
        "cge_bench",
        "fastapi",
        "uvicorn",
        "httpx",
        "playwright",
        "pydantic",
        "psutil",
        "huggingface_hub",
        "scipy",
        "torch",
        "transformers",
        "safetensors",
        "requests",
    }
)


def _auth_hdr(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_mock_github_all_identity_presets(mock_github: mock_servers.MockGitHubServer) -> None:
    expected = {
        "owner_app_token": ("tspitbull1", 353578039, True, ""),
        "owner_case_variant": ("TSPItbull1", 353578039, True, ""),
        "spoofed_login_wrong_id": ("tspitbull1", 99999, True, "repo"),
        "owner_no_push": ("tspitbull1", 353578039, False, ""),
        "owner_missing_push_key": ("tspitbull1", 353578039, None, ""),
        "non_owner_with_push": ("collaborator", 123456, True, "repo"),
        "non_owner_readonly": ("guest-user", 789012, False, ""),
    }
    assert set(mock_servers.GITHUB_IDENTITY_PRESETS) == set(expected)

    for preset_name, (exp_login, exp_id, exp_push, exp_scopes) in expected.items():
        tok = f"tok-{preset_name}"
        mock_github.register_token(tok, preset_name)

        user_resp = helpers.http_request("GET", f"{mock_github.base_url}/user", headers=_auth_hdr(tok))
        assert user_resp.status == 200
        assert user_resp.header("X-Oauth-Scopes") == exp_scopes
        user = user_resp.json()
        assert user["login"] == exp_login
        assert user["id"] == exp_id

        repo_resp = helpers.http_request(
            "GET",
            f"{mock_github.base_url}/repos/{mock_servers.TARGET_REPO}",
            headers=_auth_hdr(tok),
        )
        assert repo_resp.status == 200
        perms = repo_resp.json()["permissions"]
        if exp_push is None:
            assert "push" not in perms
            assert perms["pull"] is True
        else:
            assert perms["push"] is exp_push


def test_mock_github_auth_missing_and_invalid_token(mock_github: mock_servers.MockGitHubServer) -> None:
    mock_github.register_token("valid-tok", "owner_app_token")

    no_hdr = helpers.http_request("GET", f"{mock_github.base_url}/user")
    assert no_hdr.status == 401
    assert no_hdr.header("X-Oauth-Scopes") == ""

    bad_tok = helpers.http_request("GET", f"{mock_github.base_url}/user", headers=_auth_hdr("wrong-tok"))
    assert bad_tok.status == 401
    assert bad_tok.header("X-Oauth-Scopes") == ""


def test_mock_github_rejects_main_writes_and_force_push(mock_github: mock_servers.MockGitHubServer) -> None:
    tok = "owner-tok"
    mock_github.register_token(tok, "owner_app_token")
    hdrs = _auth_hdr(tok)

    # Create refs/heads/main -> 403
    r_create_main = helpers.http_request(
        "POST",
        f"{mock_github.base_url}/repos/{mock_servers.TARGET_REPO}/git/refs",
        headers=hdrs,
        json_body={"ref": "refs/heads/main", "sha": "b" * 40},
    )
    assert r_create_main.status == 403

    # Patch main -> 403
    r_patch_main = helpers.http_request(
        "PATCH",
        f"{mock_github.base_url}/repos/{mock_servers.TARGET_REPO}/git/refs/heads/main",
        headers=hdrs,
        json_body={"sha": "b" * 40, "force": False},
    )
    assert r_patch_main.status == 403

    # Create valid results branch, then attempt force=true -> 403
    r_branch = helpers.http_request(
        "POST",
        f"{mock_github.base_url}/repos/{mock_servers.TARGET_REPO}/git/refs",
        headers=hdrs,
        json_body={"ref": "refs/heads/benchmark-results", "sha": mock_servers.MAIN_SEED_SHA},
    )
    assert r_branch.status == 201

    r_force = helpers.http_request(
        "PATCH",
        f"{mock_github.base_url}/repos/{mock_servers.TARGET_REPO}/git/refs/heads/benchmark-results",
        headers=hdrs,
        json_body={"sha": "c" * 40, "force": True},
    )
    assert r_force.status == 403

    # PUT contents onto main (explicit & default omitted branch) -> 403
    b64 = base64.b64encode(b"forbidden").decode("ascii")
    r_put_main = helpers.http_request(
        "PUT",
        f"{mock_github.base_url}/repos/{mock_servers.TARGET_REPO}/contents/evil.txt",
        headers=hdrs,
        json_body={"message": "nope", "content": b64, "branch": "main"},
    )
    assert r_put_main.status == 403

    r_put_default = helpers.http_request(
        "PUT",
        f"{mock_github.base_url}/repos/{mock_servers.TARGET_REPO}/contents/evil2.txt",
        headers=hdrs,
        json_body={"message": "nope", "content": b64},
    )
    assert r_put_default.status == 403

    assert len(mock_github.violations) == 5
    with pytest.raises(AssertionError, match="violations"):
        mock_github.assert_no_main_writes()


def test_mock_github_branch_and_contents_lifecycle(mock_github: mock_servers.MockGitHubServer) -> None:
    tok = "owner-tok"
    mock_github.register_token(tok, "owner_app_token")
    hdrs = _auth_hdr(tok)

    # Seeded main readable on both ref and refs aliases
    r_ref = helpers.http_request(
        "GET",
        f"{mock_github.base_url}/repos/{mock_servers.TARGET_REPO}/git/ref/heads/main",
        headers=hdrs,
    )
    assert r_ref.status == 200
    assert r_ref.json()["object"]["sha"] == mock_servers.MAIN_SEED_SHA

    r_refs = helpers.http_request(
        "GET",
        f"{mock_github.base_url}/repos/{mock_servers.TARGET_REPO}/git/refs/heads/main",
        headers=hdrs,
    )
    assert r_refs.status == 200
    assert r_refs.json()["object"]["sha"] == mock_servers.MAIN_SEED_SHA

    # Create branch & reject duplicate
    r_new = helpers.http_request(
        "POST",
        f"{mock_github.base_url}/repos/{mock_servers.TARGET_REPO}/git/refs",
        headers=hdrs,
        json_body={"ref": "refs/heads/benchmark-results", "sha": mock_servers.MAIN_SEED_SHA},
    )
    assert r_new.status == 201
    r_dup = helpers.http_request(
        "POST",
        f"{mock_github.base_url}/repos/{mock_servers.TARGET_REPO}/git/refs",
        headers=hdrs,
        json_body={"ref": "refs/heads/benchmark-results", "sha": mock_servers.MAIN_SEED_SHA},
    )
    assert r_dup.status == 422

    # Invalid base64 -> 422
    r_bad_b64 = helpers.http_request(
        "PUT",
        f"{mock_github.base_url}/repos/{mock_servers.TARGET_REPO}/contents/runs/r1/report.json",
        headers=hdrs,
        json_body={"message": "bad", "content": "!!!not-base64!!!", "branch": "benchmark-results"},
    )
    assert r_bad_b64.status == 422

    # Valid create -> 201 with git blob SHA-1
    body_v1 = json.dumps({"ok": True, "count": 1}).encode("utf-8")
    expected_sha1 = hashlib.sha1(f"blob {len(body_v1)}\x00".encode("ascii") + body_v1).hexdigest()
    r_create = helpers.http_request(
        "PUT",
        f"{mock_github.base_url}/repos/{mock_servers.TARGET_REPO}/contents/runs/r1/report.json",
        headers=hdrs,
        json_body={
            "message": "upload v1",
            "content": base64.b64encode(body_v1).decode("ascii"),
            "branch": "benchmark-results",
        },
    )
    assert r_create.status == 201
    assert r_create.json()["content"]["sha"] == expected_sha1

    # Update missing or stale sha -> 409
    body_v2 = json.dumps({"ok": True, "count": 2}).encode("utf-8")
    b64_v2 = base64.b64encode(body_v2).decode("ascii")
    assert helpers.http_request(
        "PUT",
        f"{mock_github.base_url}/repos/{mock_servers.TARGET_REPO}/contents/runs/r1/report.json",
        headers=hdrs,
        json_body={"message": "no sha", "content": b64_v2, "branch": "benchmark-results"},
    ).status == 409
    assert helpers.http_request(
        "PUT",
        f"{mock_github.base_url}/repos/{mock_servers.TARGET_REPO}/contents/runs/r1/report.json",
        headers=hdrs,
        json_body={"message": "stale sha", "content": b64_v2, "branch": "benchmark-results", "sha": "0" * 40},
    ).status == 409

    # GET existing sha then update -> 200
    r_get = helpers.http_request(
        "GET",
        f"{mock_github.base_url}/repos/{mock_servers.TARGET_REPO}/contents/runs/r1/report.json?ref=benchmark-results",
        headers=hdrs,
    )
    assert r_get.status == 200
    cur_sha = r_get.json()["sha"]
    assert cur_sha == expected_sha1

    r_upd = helpers.http_request(
        "PUT",
        f"{mock_github.base_url}/repos/{mock_servers.TARGET_REPO}/contents/runs/r1/report.json",
        headers=hdrs,
        json_body={"message": "upload v2", "content": b64_v2, "branch": "benchmark-results", "sha": cur_sha},
    )
    assert r_upd.status == 200
    assert mock_github.decoded_json("runs/r1/report.json") == {"ok": True, "count": 2}
    assert set(mock_github.put_files("benchmark-results")) == {"runs/r1/report.json"}
    mock_github.assert_no_main_writes()


def test_mock_github_path_traversal_and_fault_injection(mock_github: mock_servers.MockGitHubServer) -> None:
    tok = "owner-tok"
    mock_github.register_token(tok, "owner_app_token")
    hdrs = _auth_hdr(tok)

    r_trav = helpers.http_request(
        "GET",
        f"{mock_github.base_url}/repos/{mock_servers.TARGET_REPO}/contents/%2e%2e/%2e%2e/etc/passwd",
        headers=hdrs,
    )
    assert r_trav.status == 400

    mock_github.inject_error("/user", 500, {"message": "upstream boom"}, once=True)
    assert helpers.http_request("GET", f"{mock_github.base_url}/user", headers=hdrs).status == 500
    assert helpers.http_request("GET", f"{mock_github.base_url}/user", headers=hdrs).status == 200

    mock_github.inject_error("/user", 403, {"message": "rate limited"})
    assert helpers.http_request("GET", f"{mock_github.base_url}/user", headers=hdrs).status == 403

    mock_github.reset()
    assert mock_github.requests == []
    assert mock_github.violations == []
    assert helpers.http_request("GET", f"{mock_github.base_url}/user", headers=hdrs).status == 200


def test_mock_github_token_leak_detector(mock_github: mock_servers.MockGitHubServer) -> None:
    secret = "e2e-synthetic-secret-value-98765"
    mock_github.assert_no_token_leak(secret, "clean report", '{"status":"ok"}')
    helpers.assert_no_secret_leak(secret, "clean report")

    with pytest.raises(AssertionError) as exc_info:
        mock_github.assert_no_token_leak(secret, "clean", f"oops {secret} leaked")
    assert secret not in str(exc_info.value)

    with pytest.raises(AssertionError) as exc_info2:
        helpers.assert_no_secret_leak(secret, f"bearer {secret}", label="api_key")
    assert secret not in str(exc_info2.value)


def test_mock_openai_endpoints_and_fault_injection(mock_openai: mock_servers.MockOpenAIAPIServer) -> None:
    r_models = helpers.http_request("GET", f"{mock_openai.base_url}/v1/models")
    assert r_models.status == 200
    assert r_models.json()["data"][0]["id"] == "mock-gpt-tiny"

    r_tags = helpers.http_request("GET", f"{mock_openai.base_url}/api/tags")
    assert r_tags.status == 200
    assert r_tags.json()["models"][0]["name"] == "mock-gpt-tiny"

    r_chat = helpers.http_request(
        "POST",
        f"{mock_openai.base_url}/v1/chat/completions",
        json_body={"model": "mock-gpt-tiny", "messages": [{"role": "user", "content": "ping"}]},
    )
    assert r_chat.status == 200
    assert r_chat.json()["choices"][0]["message"]["content"] == mock_openai.canned_reply

    mock_openai.required_api_key = "local-test-key"
    assert helpers.http_request("GET", f"{mock_openai.base_url}/v1/models").status == 401
    assert helpers.http_request("GET", f"{mock_openai.base_url}/v1/models", headers=_auth_hdr("local-test-key")).status == 200

    mock_openai.required_api_key = None
    mock_openai.inject_error("/v1/chat/completions", 500, raw_body=b"{not-json")
    r_err = helpers.http_request(
        "POST",
        f"{mock_openai.base_url}/v1/chat/completions",
        json_body={"messages": [{"role": "user", "content": "hi"}]},
    )
    assert r_err.status == 500
    assert r_err.text == "{not-json"


def test_mock_hf_hub_search_info_resolve_and_404(mock_hf_hub: mock_servers.MockHFHubServer) -> None:
    r_search = helpers.http_request("GET", f"{mock_hf_hub.base_url}/api/models?search=gpt2&limit=5")
    assert r_search.status == 200
    items = r_search.json()
    assert len(items) == 1
    assert items[0]["id"] == "mock-org/tiny-gpt2-e2e"

    encoded_id = urllib.parse.quote("mock-org/tiny-llama-e2e", safe="")
    r_info = helpers.http_request("GET", f"{mock_hf_hub.base_url}/api/models/{encoded_id}")
    assert r_info.status == 200
    info = r_info.json()
    assert info["safetensors"]["total"] == 524288
    assert any(s["rfilename"] == "config.json" for s in info["siblings"])

    r_missing = helpers.http_request("GET", f"{mock_hf_hub.base_url}/api/models/no-such-org/missing-model")
    assert r_missing.status == 404

    r_head = helpers.http_request("HEAD", f"{mock_hf_hub.base_url}/mock-org/tiny-llama-e2e/resolve/main/config.json")
    assert r_head.status == 200
    assert r_head.header("X-Repo-Commit")
    assert r_head.header("ETag")

    r_cfg = helpers.http_request("GET", f"{mock_hf_hub.base_url}/mock-org/tiny-llama-e2e/resolve/main/config.json")
    assert r_cfg.status == 200
    assert r_cfg.json()["model_type"] == "llama"

    assert helpers.http_request("GET", f"{mock_hf_hub.base_url}/mock-org/tiny-llama-e2e/resolve/main/missing.json").status == 404
    assert helpers.http_request("GET", f"{mock_hf_hub.base_url}/mock-org/tiny-llama-e2e/resolve/main/%2e%2e/secret").status == 400


def test_helpers_read_sse_events_parsing() -> None:
    sample_lines = [
        ": keep-alive comment\n",
        "id: 1\n",
        "retry: 1000\n",
        "event: start\n",
        'data: {"run_id": "r1"}\n',
        "\n",
        "event: log\n",
        "data: line one\n",
        "data: line two\n",
        "\n",
        "event: complete\n",
        'data: {"status": "completed"}\n',
        "\n",
    ]
    parsed = helpers.parse_sse_stream(sample_lines)
    assert len(parsed) == 3
    assert parsed[0].event == "start"
    assert parsed[0].id == "1"
    assert parsed[0].retry == 1000
    assert parsed[0].json() == {"run_id": "r1"}
    assert parsed[1].data == "line one\nline two"
    assert parsed[2].event == "complete"

    payload = "".join(sample_lines).encode("utf-8")

    class _SSEHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _SSEHandler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        events = helpers.read_sse_events(
            f"http://127.0.0.1:{port}/events",
            timeout=5.0,
            stop_events={"complete"},
        )
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3.0)

    assert [e.event for e in events] == ["start", "log", "complete"]
    assert events[1].data == "line one\nline two"


def test_helpers_http_request_error_status_and_no_redirect() -> None:
    class _RedirectHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/redir":
                self.send_response(302)
                self.send_header("Location", "https://example.invalid/should-not-follow")
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                self.send_response(404)
                self.send_header("Content-Length", "9")
                self.end_headers()
                self.wfile.write(b"not found")

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _RedirectHandler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        r_404 = helpers.http_request("GET", f"http://127.0.0.1:{port}/nope")
        assert r_404.status == 404
        assert r_404.text == "not found"

        r_302 = helpers.http_request("GET", f"http://127.0.0.1:{port}/redir", allow_loopback_redirects=True)
        assert r_302.status == 302
        assert r_302.header("Location") == "https://example.invalid/should-not-follow"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3.0)


def test_isolated_env_blocks_host_gh_and_clears_tokens(isolated_env: dict[str, str]) -> None:
    for var in helpers.CLEARED_GITHUB_ENV_VARS:
        assert var not in isolated_env

    # Ensure even if caller starts with tokens set, build_isolated_env strips them
    dirty = dict(os.environ)
    dirty["GH_TOKEN"] = "dirty-token"
    dirty["GITHUB_TOKEN"] = "dirty-token"
    dirty["GITHUB_TOKEN_FILE"] = "/tmp/fake"
    cleaned = helpers.build_isolated_env(Path(isolated_env["XDG_DATA_HOME"]).parent / "recheck", base_env=dirty)
    for var in helpers.CLEARED_GITHUB_ENV_VARS:
        assert var not in cleaned

    assert cleaned["NO_PROXY"] == "127.0.0.1,localhost"
    assert cleaned["no_proxy"] == "127.0.0.1,localhost"
    assert Path(cleaned["GH_CONFIG_DIR"]).is_dir()
    assert list(Path(cleaned["GH_CONFIG_DIR"]).iterdir()) == []

    proc = subprocess.run(
        ["gh", "auth", "status"],
        env=isolated_env,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert proc.returncode == 1
    assert "gh disabled by e2e isolation" in proc.stderr


def test_repo_locks_snapshot_and_evidence_graph_pairs(repo_lock_snapshot: object, tmp_path: Path) -> None:
    snap = repo_lock_snapshot.snapshot  # type: ignore[attr-defined]
    for rel, expected_sha in helpers.DEFAULT_LOCKED_FILES.items():
        assert snap[rel] == expected_sha, f"Canonical SHA mismatch for {rel}"

    assert helpers.verify_repo_locks(snap, repo_root=REPO_ROOT) == []

    # Verify drift detection works on a disposable temp directory
    fake_repo = tmp_path / "fake_repo"
    fake_repo.mkdir()
    target = fake_repo / "sample.txt"
    target.write_text("v1", encoding="utf-8")
    fake_snap = {"sample.txt": helpers.compute_sha256(target)}
    assert helpers.verify_repo_locks(fake_snap, repo_root=fake_repo) == []
    target.write_text("v2", encoding="utf-8")
    drifts = helpers.verify_repo_locks(fake_snap, repo_root=fake_repo)
    assert len(drifts) == 1 and "DRIFT: sample.txt" in drifts[0]

    graph_check = helpers.verify_evidence_graph_pairs(REPO_ROOT)
    assert graph_check["ok"] is True, graph_check["mismatches"]
    assert graph_check["total_pairs"] == 20
    assert graph_check["mismatches"] == []
    assert graph_check["verdict_counts"] == {"SUPPORTED": 12, "INCONCLUSIVE": 5, "FALSIFIED": 3}


def test_find_external_urls_in_html() -> None:
    html = """
    <html>
      <head>
        <link rel="stylesheet" href="https://cdn.example.com/app.css">
        <script src="//evil-cdn.example.org/lib.js"></script>
        <style>@import url("https://fonts.example.net/inter.css"); .bg { background: url('http://127.0.0.1:8000/local.png'); }</style>
      </head>
      <body>
        <a href="https://github.com/tspitbull1/CGE-Studio">Repo link</a>
        <img src="https://tracker.example.com/pixel.png">
        <img src="data:image/png;base64,AAAA">
        <script src="http://localhost:9999/ok.js"></script>
        <svg><rect width="10" height="10"/></svg>
      </body>
    </html>
    """
    ext = helpers.find_external_urls_in_html(html)
    assert "https://cdn.example.com/app.css" in ext
    assert "//evil-cdn.example.org/lib.js" in ext
    assert "https://fonts.example.net/inter.css" in ext
    assert "https://tracker.example.com/pixel.png" in ext
    assert all("github.com" not in u for u in ext)
    assert all("127.0.0.1" not in u for u in ext)
    assert all("localhost" not in u for u in ext)


def test_assert_no_raw_xss() -> None:
    safe_html = "<p>&lt;script&gt;alert(1)&lt;/script&gt; and &lt;img src=x onerror=alert(1)&gt;</p>"
    with pytest.raises(AssertionError):
        helpers.assert_no_raw_xss("<p><script>alert(1)</script></p>")
    with pytest.raises(AssertionError):
        helpers.assert_no_raw_xss('<img src=x onerror=alert(1)>')
    with pytest.raises(AssertionError):
        helpers.assert_no_raw_xss('<a href="javascript:alert(1)">click</a>')
    with pytest.raises(AssertionError):
        helpers.assert_no_raw_xss("[click](javascript:alert(1))")
    with pytest.raises(AssertionError):
        helpers.assert_no_raw_xss("custom bad", payloads=["custom bad"])

    helpers.assert_no_raw_xss(safe_html, payloads=["<script>alert(1)</script>", "<img src=x onerror=alert(1)>"])
    helpers.assert_no_raw_xss("<script>console.log('ok')</script>", allow_inline_script=True)


def test_ui_selectors_normalization_and_contracts() -> None:
    assert ui_selectors.sanitize_testid("Qwen/Qwen2.5-0.5B-Instruct:v1") == "Qwen__Qwen2.5-0.5B-Instruct__v1"
    assert ui_selectors.hf_result("mock-org/tiny-llama-e2e") == "hf-result-mock-org__tiny-llama-e2e"
    assert ui_selectors.model_card("m_1.0-alpha") == "model-card-m_1.0-alpha"
    assert ui_selectors.match_row("scripts/run_mem13_selective_reader.py") == "match-row-scripts__run_mem13_selective_reader.py"
    assert ui_selectors.result_verdict_badge("test_01") == "result-verdict-badge-test_01"
    assert ui_selectors.testid_css(ui_selectors.WINDOW_MODELS) == '[data-testid="window-models"]'
    assert ui_selectors.ARIA_ROLES[ui_selectors.APP_HEADER] == "banner"
    assert ui_selectors.ARIA_ROLES[ui_selectors.GITHUB_TOKEN_MODAL] == "dialog"
    assert len(set(ui_selectors.STATIC_TESTIDS)) == len(ui_selectors.STATIC_TESTIDS)


@pytest.mark.parametrize("arch", ["llama", "gpt2", "gpt_neox", "opt", "custom_blocks"])
def test_synthetic_hf_dir_config_only_all_arches(tmp_path: Path, arch: str) -> None:
    out = helpers.create_synthetic_hf_dir(tmp_path / f"cfg_{arch}", arch=arch, include_weights=False)
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    tok = json.loads((out / "tokenizer.json").read_text(encoding="utf-8"))
    assert cfg["model_type"] == arch
    assert cfg["vocab_size"] == 64
    assert len(tok["model"]["vocab"]) == 64
    assert (out / "tokenizer_config.json").is_file()


def test_run_e2e_sh_syntax_help_and_unknown_flag() -> None:
    runner = E2E_DIR / "run_e2e.sh"
    assert runner.is_file()
    assert os.access(runner, os.X_OK), "run_e2e.sh must be executable"

    syn = subprocess.run(["bash", "-n", str(runner)], capture_output=True, text=True, check=False)
    assert syn.returncode == 0, syn.stderr

    help_proc = subprocess.run(["bash", str(runner), "--help"], capture_output=True, text=True, check=False)
    assert help_proc.returncode == 0
    for expected_flag in ("--tier", "--include-live", "--include-installer", "--collect-only", "--self-check", "--junit", "--timeout"):
        assert expected_flag in help_proc.stdout

    bad_flag = subprocess.run(["bash", str(runner), "--not-a-real-flag"], capture_output=True, text=True, check=False)
    assert bad_flag.returncode != 0

    bad_tier = subprocess.run(["bash", str(runner), "--tier", "99"], capture_output=True, text=True, check=False)
    assert bad_tier.returncode != 0

    missing_arg = subprocess.run(["bash", str(runner), "--timeout"], capture_output=True, text=True, check=False)
    assert missing_arg.returncode != 0


def test_e2e_directory_hygiene_and_repo_consistency() -> None:
    assert not (E2E_DIR / "__init__.py").exists(), "cge_bench/e2e/ must not contain __init__.py"

    banned_dirs = {"data", "models", "checkpoints", "cache", "CGE_DATA", "node_modules", ".venv", ".spannercg"}
    banned_suffixes = {".pt", ".pth", ".safetensors", ".gguf", ".bin", ".db", ".sqlite"}
    banned_names = {"package.json", "package-lock.json", "pnpm-lock.yaml", "bootstrap_cge.py", "spannercg.json", ".env"}

    for item in E2E_DIR.rglob("*"):
        if "__pycache__" in item.parts:
            continue
        if item.is_dir():
            assert item.name not in banned_dirs, f".gitignore-trapped directory: {item}"
            continue
        assert item.suffix not in banned_suffixes, f".gitignore-trapped file suffix: {item}"
        assert item.name not in banned_names and not item.name.startswith(".env."), f".gitignore-trapped file: {item}"
        if "manifest" in item.name.lower():
            assert "v1.13.2" not in item.read_text(encoding="utf-8"), f"Stale v1.13.2 in {item}"

    for py_file in sorted(E2E_DIR.glob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                assert "test_morblm_v1_missing_bundle_compare_views_safe" not in node.name
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".", 1)[0]
                    assert root_mod not in FORBIDDEN_TOP_LEVEL_IMPORTS, (
                        f"Forbidden module-level import {alias.name!r} in {py_file.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".", 1)[0]
                assert root_mod not in FORBIDDEN_TOP_LEVEL_IMPORTS, (
                    f"Forbidden module-level from-import {node.module!r} in {py_file.name}"
                )
