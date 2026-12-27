"""100% stdlib loopback mock HTTP servers for isolated cge-bench E2E testing.

Servers implemented (all bind ``127.0.0.1:0`` via ``ThreadingHTTPServer``):
- :class:`MockGitHubServer` — implements the ``CGE_GITHUB_API_URL`` contract
  from ``TEST_INFRA.md`` Section 7 (owner gate, 7 identity presets, empty
  ``X-Oauth-Scopes``, Contents API base64/SHA-1 validation, ``main``/force-push
  rejection, fault injection, and token-leak assertions).
- :class:`MockOpenAIAPIServer` — ``/v1/models``, ``/v1/chat/completions``, and
  Ollama ``/api/tags`` with optional bearer auth and fault injection.
- :class:`MockHFHubServer` — ``/api/models``, ``/api/models/{repo_id}``,
  ``/api/models/{repo_id}/revision/{rev}``, and ``/{repo_id}/resolve/{rev}/{file}``.
"""

from __future__ import annotations

import base64
import binascii
import dataclasses
import hashlib
import json
import posixpath
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Mapping

OWNER_LOGIN = "tspitbull1"
OWNER_ID = 353578039
TARGET_REPO = "tspitbull1/CGE-Studio"
DEFAULT_RESULTS_BRANCH = "benchmark-results"
MAIN_SEED_SHA = "a" * 40


@dataclasses.dataclass
class RecordedRequest:
    """Thread-safe snapshot of a request received by a mock HTTP server."""

    method: str
    path: str
    query: dict[str, list[str]]
    headers: dict[str, str]
    body_bytes: bytes
    json_body: Any
    status: int
    timestamp: float


@dataclasses.dataclass
class InjectedError:
    """Fault-injection rule matched against incoming path prefix (and optional method)."""

    path_prefix: str
    status: int
    body: Any = None
    raw_body: bytes | None = None
    methods: frozenset[str] | None = None
    once: bool = False


@dataclasses.dataclass
class MockGitHubIdentity:
    """Identity and repository permission profile returned by :class:`MockGitHubServer`."""

    login: str
    user_id: int
    push: bool | None = True
    oauth_scopes: str = ""
    permissions: dict[str, bool] | None = None

    def effective_permissions(self) -> dict[str, bool]:
        if self.permissions is not None:
            return dict(self.permissions)
        can_push = bool(self.push)
        return {
            "admin": can_push,
            "maintain": can_push,
            "push": can_push,
            "pull": True,
        }

    def can_push(self) -> bool:
        return bool(self.effective_permissions().get("push", False))

    def copy(self) -> "MockGitHubIdentity":
        return MockGitHubIdentity(
            login=self.login,
            user_id=self.user_id,
            push=self.push,
            oauth_scopes=self.oauth_scopes,
            permissions=dict(self.permissions) if self.permissions is not None else None,
        )


GITHUB_IDENTITY_PRESETS: dict[str, MockGitHubIdentity] = {
    "owner_app_token": MockGitHubIdentity(
        login=OWNER_LOGIN,
        user_id=OWNER_ID,
        push=True,
        oauth_scopes="",
    ),
    "owner_case_variant": MockGitHubIdentity(
        login="TSPItbull1",
        user_id=OWNER_ID,
        push=True,
        oauth_scopes="",
    ),
    "spoofed_login_wrong_id": MockGitHubIdentity(
        login=OWNER_LOGIN,
        user_id=99999,
        push=True,
        oauth_scopes="repo",
    ),
    "owner_no_push": MockGitHubIdentity(
        login=OWNER_LOGIN,
        user_id=OWNER_ID,
        push=False,
        oauth_scopes="",
    ),
    "owner_missing_push_key": MockGitHubIdentity(
        login=OWNER_LOGIN,
        user_id=OWNER_ID,
        push=None,
        oauth_scopes="",
        permissions={"pull": True},
    ),
    "non_owner_with_push": MockGitHubIdentity(
        login="collaborator",
        user_id=123456,
        push=True,
        oauth_scopes="repo",
    ),
    "non_owner_readonly": MockGitHubIdentity(
        login="guest-user",
        user_id=789012,
        push=False,
        oauth_scopes="",
    ),
}


def make_identity_preset(name: str) -> MockGitHubIdentity:
    """Return a mutable copy of a named GitHub identity preset."""
    if name not in GITHUB_IDENTITY_PRESETS:
        raise KeyError(f"Unknown preset {name!r}; expected one of {sorted(GITHUB_IDENTITY_PRESETS)}")
    return GITHUB_IDENTITY_PRESETS[name].copy()


@dataclasses.dataclass
class StoredGitHubFile:
    """File stored in :class:`MockGitHubServer` via Contents API."""

    path: str
    branch: str
    raw_bytes: bytes
    blob_sha: str
    commit_sha: str
    message: str


def _git_blob_sha1(raw_bytes: bytes) -> str:
    header = f"blob {len(raw_bytes)}\x00".encode("ascii")
    return hashlib.sha1(header + raw_bytes).hexdigest()


def _commit_sha1(branch: str, path: str, blob_sha: str, seq: int) -> str:
    payload = f"commit\n{branch}\n{path}\n{blob_sha}\n{seq}".encode("utf-8")
    return hashlib.sha1(payload).hexdigest()


def _normalize_untrusted_path(raw_path: str) -> tuple[str | None, str | None]:
    """Decode percent-encoding (up to 2 passes) and reject traversal/NUL/backslash."""
    decoded = raw_path
    for _ in range(2):
        next_decoded = urllib.parse.unquote(decoded)
        if next_decoded == decoded:
            break
        decoded = next_decoded
    if "\x00" in decoded or "\\" in decoded:
        return None, "Invalid path characters"
    raw_segments = decoded.split("/")
    if any(seg == ".." for seg in raw_segments):
        return None, "Path traversal rejected"
    norm = posixpath.normpath(decoded)
    if not norm.startswith("/"):
        norm = "/" + norm
    if "/../" in norm or norm.endswith("/..") or norm == "..":
        return None, "Path traversal rejected"
    return norm, None


def _extract_auth_token(headers: Mapping[str, str]) -> str | None:
    auth = ""
    for key, val in headers.items():
        if key.lower() == "authorization":
            auth = val.strip()
            break
    if not auth:
        return None
    parts = auth.split(None, 1)
    if len(parts) != 2:
        return None
    scheme, token = parts[0].lower(), parts[1].strip()
    if scheme not in ("bearer", "token") or not token:
        return None
    return token


class _LoopbackThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class _BaseMockServer:
    """Lifecycle, request recording, and fault-injection base class."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        self._host = host
        self._requested_port = port
        self._lock = threading.RLock()
        self._httpd: _LoopbackThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._requests: list[RecordedRequest] = []
        self._injected_errors: list[InjectedError] = []

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        if self._httpd is None:
            raise RuntimeError("Mock server is not running")
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://{self._host}:{self.port}"

    @property
    def requests(self) -> list[RecordedRequest]:
        with self._lock:
            return list(self._requests)

    def inject_error(
        self,
        path_prefix: str,
        status: int,
        body: Any = None,
        *,
        raw_body: bytes | None = None,
        methods: set[str] | frozenset[str] | None = None,
        once: bool = False,
    ) -> None:
        with self._lock:
            self._injected_errors.append(
                InjectedError(
                    path_prefix=path_prefix,
                    status=int(status),
                    body=body,
                    raw_body=raw_body,
                    methods=frozenset(m.upper() for m in methods) if methods else None,
                    once=once,
                )
            )

    def clear_errors(self) -> None:
        with self._lock:
            self._injected_errors.clear()

    def _match_injected_error(self, method: str, norm_path: str) -> InjectedError | None:
        with self._lock:
            for idx, rule in enumerate(self._injected_errors):
                if norm_path.startswith(rule.path_prefix):
                    if rule.methods is None or method.upper() in rule.methods:
                        if rule.once:
                            self._injected_errors.pop(idx)
                        return rule
        return None

    def _record(
        self,
        method: str,
        path: str,
        query: dict[str, list[str]],
        headers: dict[str, str],
        body_bytes: bytes,
        json_body: Any,
        status: int,
    ) -> None:
        with self._lock:
            self._requests.append(
                RecordedRequest(
                    method=method.upper(),
                    path=path,
                    query=query,
                    headers=headers,
                    body_bytes=body_bytes,
                    json_body=json_body,
                    status=int(status),
                    timestamp=time.time(),
                )
            )

    def _make_handler_class(self) -> type[BaseHTTPRequestHandler]:
        raise NotImplementedError

    def start(self) -> "_BaseMockServer":
        with self._lock:
            if self._httpd is not None:
                return self
            handler_cls = self._make_handler_class()
            self._httpd = _LoopbackThreadingHTTPServer((self._host, self._requested_port), handler_cls)
            self._thread = threading.Thread(
                target=self._httpd.serve_forever,
                kwargs={"poll_interval": 0.05},
                daemon=True,
                name=f"{type(self).__name__}:{self.port}",
            )
            self._thread.start()
        return self

    def stop(self) -> None:
        with self._lock:
            httpd = self._httpd
            thread = self._thread
            self._httpd = None
            self._thread = None
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if thread is not None:
            thread.join(timeout=5.0)

    def __enter__(self) -> Any:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def _send_json(
    handler: BaseHTTPRequestHandler,
    status: int,
    payload: Any,
    *,
    extra_headers: Mapping[str, str] | None = None,
) -> None:
    raw = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(raw)))
    if extra_headers:
        for k, v in extra_headers.items():
            handler.send_header(k, v)
    handler.end_headers()
    if handler.command != "HEAD":
        handler.wfile.write(raw)


def _send_bytes(
    handler: BaseHTTPRequestHandler,
    status: int,
    raw: bytes,
    *,
    content_type: str = "application/octet-stream",
    extra_headers: Mapping[str, str] | None = None,
) -> None:
    handler.send_response(status)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(len(raw)))
    if extra_headers:
        for k, v in extra_headers.items():
            handler.send_header(k, v)
    handler.end_headers()
    if handler.command != "HEAD":
        handler.wfile.write(raw)


def _read_request_body(handler: BaseHTTPRequestHandler) -> tuple[bytes, Any]:
    length_hdr = handler.headers.get("Content-Length")
    if not length_hdr:
        return b"", None
    try:
        length = int(length_hdr)
    except ValueError:
        return b"", None
    if length <= 0:
        return b"", None
    raw = handler.rfile.read(length)
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        parsed = None
    return raw, parsed


class MockGitHubServer(_BaseMockServer):
    """Loopback mock for GitHub REST/Contents/Git-Refs API (``CGE_GITHUB_API_URL``)."""

    OWNER_LOGIN = OWNER_LOGIN
    OWNER_ID = OWNER_ID
    TARGET_REPO = TARGET_REPO
    DEFAULT_RESULTS_BRANCH = DEFAULT_RESULTS_BRANCH
    MAIN_SEED_SHA = MAIN_SEED_SHA

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        tokens: Mapping[str, MockGitHubIdentity | str] | None = None,
        default_identity: MockGitHubIdentity | str | None = None,
    ) -> None:
        super().__init__(host=host, port=port)
        self._tokens: dict[str, MockGitHubIdentity] = {}
        self._default_identity: MockGitHubIdentity | None = None
        self._refs: dict[str, str] = {"main": MAIN_SEED_SHA}
        self._files: dict[tuple[str, str], StoredGitHubFile] = {}
        self._violations: list[dict[str, Any]] = []
        self._commit_seq = 0

        if default_identity is not None:
            self.set_default_identity(default_identity)
        if tokens:
            for tok, ident in tokens.items():
                self.register_token(tok, ident)

    @staticmethod
    def _coerce_identity(identity: MockGitHubIdentity | str) -> MockGitHubIdentity:
        if isinstance(identity, str):
            return make_identity_preset(identity)
        return identity.copy()

    def register_token(self, token: str, identity: MockGitHubIdentity | str) -> None:
        with self._lock:
            self._tokens[str(token)] = self._coerce_identity(identity)

    def set_default_identity(self, identity: MockGitHubIdentity | str | None) -> None:
        with self._lock:
            self._default_identity = None if identity is None else self._coerce_identity(identity)

    def clear_tokens(self) -> None:
        with self._lock:
            self._tokens.clear()
            self._default_identity = None

    def seed_branch(self, branch: str, sha: str | None = None) -> str:
        clean = branch.removeprefix("refs/heads/").strip("/")
        head_sha = sha or hashlib.sha1(f"seed:{clean}".encode("utf-8")).hexdigest()
        with self._lock:
            self._refs[clean] = head_sha
        return head_sha

    def seed_file(
        self,
        path: str,
        content: bytes | str,
        branch: str = DEFAULT_RESULTS_BRANCH,
        *,
        message: str = "seed file",
    ) -> str:
        clean_branch = branch.removeprefix("refs/heads/").strip("/")
        clean_path = path.lstrip("/")
        raw = content.encode("utf-8") if isinstance(content, str) else bytes(content)
        blob_sha = _git_blob_sha1(raw)
        with self._lock:
            if clean_branch not in self._refs:
                self._refs[clean_branch] = hashlib.sha1(f"seed:{clean_branch}".encode("utf-8")).hexdigest()
            self._commit_seq += 1
            commit_sha = _commit_sha1(clean_branch, clean_path, blob_sha, self._commit_seq)
            self._refs[clean_branch] = commit_sha
            self._files[(clean_branch, clean_path)] = StoredGitHubFile(
                path=clean_path,
                branch=clean_branch,
                raw_bytes=raw,
                blob_sha=blob_sha,
                commit_sha=commit_sha,
                message=message,
            )
        return blob_sha

    @property
    def branches(self) -> dict[str, str]:
        with self._lock:
            return dict(self._refs)

    @property
    def violations(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(v) for v in self._violations]

    def put_files(self, branch: str = DEFAULT_RESULTS_BRANCH) -> dict[str, bytes]:
        clean_branch = branch.removeprefix("refs/heads/").strip("/")
        with self._lock:
            return {
                path: rec.raw_bytes
                for (b, path), rec in self._files.items()
                if b == clean_branch
            }

    def file_records(self, branch: str = DEFAULT_RESULTS_BRANCH) -> dict[str, StoredGitHubFile]:
        clean_branch = branch.removeprefix("refs/heads/").strip("/")
        with self._lock:
            return {
                path: rec
                for (b, path), rec in self._files.items()
                if b == clean_branch
            }

    def decoded_file(self, path: str, branch: str = DEFAULT_RESULTS_BRANCH) -> str:
        clean_branch = branch.removeprefix("refs/heads/").strip("/")
        clean_path = path.lstrip("/")
        with self._lock:
            rec = self._files[(clean_branch, clean_path)]
        return rec.raw_bytes.decode("utf-8")

    def decoded_json(self, path: str, branch: str = DEFAULT_RESULTS_BRANCH) -> Any:
        return json.loads(self.decoded_file(path, branch=branch))

    def reset(self, *, reset_tokens: bool = False) -> None:
        with self._lock:
            self._requests.clear()
            self._injected_errors.clear()
            self._violations.clear()
            self._files.clear()
            self._refs = {"main": MAIN_SEED_SHA}
            self._commit_seq = 0
            if reset_tokens:
                self._tokens.clear()
                self._default_identity = None

    def assert_no_main_writes(self) -> None:
        with self._lock:
            if self._violations:
                raise AssertionError(f"GitHub safety violations recorded: {self._violations}")
            for req in self._requests:
                if req.method in ("PUT", "PATCH", "POST"):
                    if req.path.endswith("/git/refs/heads/main"):
                        raise AssertionError(f"Forbidden {req.method} targeting main ref: {req.path}")
                    if isinstance(req.json_body, dict):
                        ref_val = str(req.json_body.get("ref", "")).strip()
                        branch_val = str(req.json_body.get("branch", "")).strip()
                        if ref_val in ("refs/heads/main", "heads/main", "main"):
                            raise AssertionError(f"Forbidden {req.method} creating/updating main ref: {req.json_body}")
                        if "/contents/" in req.path and branch_val in ("main", "refs/heads/main", ""):
                            raise AssertionError(f"Forbidden {req.method} writing contents to main: {req.path}")
                        if req.method == "PATCH" and bool(req.json_body.get("force")):
                            raise AssertionError(f"Forbidden force update on {req.path}")

    def assert_no_token_leak(self, secret_token: str, *external_texts: str) -> None:
        if not secret_token:
            return
        for idx, text in enumerate(external_texts):
            if text and secret_token in text:
                raise AssertionError(f"GitHub token leaked in external text index {idx}")

    def _authenticate(self, headers: Mapping[str, str]) -> MockGitHubIdentity | None:
        token = _extract_auth_token(headers)
        with self._lock:
            if token is not None and token in self._tokens:
                return self._tokens[token].copy()
            if token is not None and self._default_identity is not None and not self._tokens:
                return self._default_identity.copy()
        return None

    def _record_violation(self, kind: str, method: str, path: str, detail: str) -> None:
        with self._lock:
            self._violations.append(
                {
                    "kind": kind,
                    "method": method,
                    "path": path,
                    "detail": detail,
                    "timestamp": time.time(),
                }
            )

    def _handle_request(self, handler: BaseHTTPRequestHandler) -> None:
        parsed = urllib.parse.urlsplit(handler.path)
        query = urllib.parse.parse_qs(parsed.query)
        headers = {k: v for k, v in handler.headers.items()}
        body_bytes, json_body = _read_request_body(handler)
        method = handler.command.upper()

        norm_path, path_err = _normalize_untrusted_path(parsed.path)
        if path_err is not None or norm_path is None:
            self._record_violation("path_traversal", method, parsed.path, path_err or "invalid path")
            self._record(method, parsed.path, query, headers, body_bytes, json_body, 400)
            _send_json(handler, 400, {"message": path_err or "Invalid path"})
            return

        injected = self._match_injected_error(method, norm_path)
        if injected is not None:
            extra_hdrs = {"X-Oauth-Scopes": "", "X-RateLimit-Remaining": "4999"} if norm_path == "/user" else None
            self._record(method, norm_path, query, headers, body_bytes, json_body, injected.status)
            if injected.raw_body is not None:
                _send_bytes(handler, injected.status, injected.raw_body, content_type="application/json", extra_headers=extra_hdrs)
            else:
                payload = injected.body if injected.body is not None else {"message": f"Injected HTTP {injected.status}"}
                _send_json(handler, injected.status, payload, extra_headers=extra_hdrs)
            return

        ident = self._authenticate(headers)
        if norm_path == "/user" and method == "GET":
            if ident is None:
                self._record(method, norm_path, query, headers, body_bytes, json_body, 401)
                _send_json(
                    handler,
                    401,
                    {"message": "Bad credentials"},
                    extra_headers={"X-Oauth-Scopes": "", "X-RateLimit-Remaining": "4999"},
                )
                return
            self._record(method, norm_path, query, headers, body_bytes, json_body, 200)
            _send_json(
                handler,
                200,
                {
                    "login": ident.login,
                    "id": ident.user_id,
                    "type": "User",
                    "html_url": f"https://github.com/{ident.login}",
                },
                extra_headers={
                    "X-Oauth-Scopes": ident.oauth_scopes,
                    "X-RateLimit-Remaining": "4999",
                },
            )
            return

        if ident is None:
            self._record(method, norm_path, query, headers, body_bytes, json_body, 401)
            _send_json(handler, 401, {"message": "Bad credentials"})
            return

        if not norm_path.startswith("/repos/"):
            self._record(method, norm_path, query, headers, body_bytes, json_body, 404)
            _send_json(handler, 404, {"message": "Not Found"})
            return

        rest = norm_path[len("/repos/") :]
        parts = rest.split("/")
        if len(parts) < 2:
            self._record(method, norm_path, query, headers, body_bytes, json_body, 404)
            _send_json(handler, 404, {"message": "Not Found"})
            return

        repo_slug = f"{parts[0]}/{parts[1]}"
        if repo_slug != TARGET_REPO:
            self._record(method, norm_path, query, headers, body_bytes, json_body, 404)
            _send_json(handler, 404, {"message": "Not Found"})
            return

        subpath = "/" + "/".join(parts[2:]) if len(parts) > 2 else ""

        # GET /repos/{owner}/{repo}
        if subpath == "" and method == "GET":
            self._record(method, norm_path, query, headers, body_bytes, json_body, 200)
            _send_json(
                handler,
                200,
                {
                    "full_name": TARGET_REPO,
                    "default_branch": "main",
                    "private": False,
                    "permissions": ident.effective_permissions(),
                },
            )
            return

        # GET /git/ref/heads/{branch} or /git/refs/heads/{branch}
        if method == "GET" and (
            subpath.startswith("/git/ref/heads/") or subpath.startswith("/git/refs/heads/")
        ):
            prefix = "/git/ref/heads/" if subpath.startswith("/git/ref/heads/") else "/git/refs/heads/"
            branch = subpath[len(prefix) :].strip("/")
            with self._lock:
                sha = self._refs.get(branch)
            if sha is None:
                self._record(method, norm_path, query, headers, body_bytes, json_body, 404)
                _send_json(handler, 404, {"message": "Not Found"})
                return
            self._record(method, norm_path, query, headers, body_bytes, json_body, 200)
            _send_json(
                handler,
                200,
                {
                    "ref": f"refs/heads/{branch}",
                    "object": {"sha": sha, "type": "commit"},
                },
            )
            return

        # POST /git/refs
        if method == "POST" and subpath == "/git/refs":
            if not ident.can_push():
                self._record(method, norm_path, query, headers, body_bytes, json_body, 403)
                _send_json(handler, 403, {"message": "Resource not accessible by integration"})
                return
            if not isinstance(json_body, dict):
                self._record(method, norm_path, query, headers, body_bytes, json_body, 422)
                _send_json(handler, 422, {"message": "Invalid JSON body"})
                return
            ref = str(json_body.get("ref", "")).strip()
            sha = str(json_body.get("sha", "")).strip()
            if not ref.startswith("refs/heads/") or not sha:
                self._record(method, norm_path, query, headers, body_bytes, json_body, 422)
                _send_json(handler, 422, {"message": "ref must start with refs/heads/ and sha is required"})
                return
            branch = ref[len("refs/heads/") :].strip("/")
            if branch == "main":
                self._record_violation("main_branch_write", method, norm_path, f"POST /git/refs targeting {ref}")
                self._record(method, norm_path, query, headers, body_bytes, json_body, 403)
                _send_json(handler, 403, {"message": "Creating or rewriting refs/heads/main is forbidden"})
                return
            with self._lock:
                if branch in self._refs:
                    self._record(method, norm_path, query, headers, body_bytes, json_body, 422)
                    _send_json(handler, 422, {"message": "Reference already exists"})
                    return
                self._refs[branch] = sha
            self._record(method, norm_path, query, headers, body_bytes, json_body, 201)
            _send_json(
                handler,
                201,
                {"ref": f"refs/heads/{branch}", "object": {"sha": sha, "type": "commit"}},
            )
            return

        # PATCH /git/refs/heads/{branch}
        if method == "PATCH" and subpath.startswith("/git/refs/heads/"):
            if not ident.can_push():
                self._record(method, norm_path, query, headers, body_bytes, json_body, 403)
                _send_json(handler, 403, {"message": "Resource not accessible by integration"})
                return
            branch = subpath[len("/git/refs/heads/") :].strip("/")
            force = bool(json_body.get("force")) if isinstance(json_body, dict) else False
            if branch == "main":
                self._record_violation("main_branch_write", method, norm_path, "PATCH targeting main")
                self._record(method, norm_path, query, headers, body_bytes, json_body, 403)
                _send_json(handler, 403, {"message": "Updating refs/heads/main is forbidden"})
                return
            if force:
                self._record_violation("force_push", method, norm_path, f"PATCH force=true on {branch}")
                self._record(method, norm_path, query, headers, body_bytes, json_body, 403)
                _send_json(handler, 403, {"message": "Force updates are forbidden"})
                return
            if not isinstance(json_body, dict) or not json_body.get("sha"):
                self._record(method, norm_path, query, headers, body_bytes, json_body, 422)
                _send_json(handler, 422, {"message": "sha is required"})
                return
            new_sha = str(json_body["sha"]).strip()
            with self._lock:
                if branch not in self._refs:
                    self._record(method, norm_path, query, headers, body_bytes, json_body, 404)
                    _send_json(handler, 404, {"message": "Reference not found"})
                    return
                self._refs[branch] = new_sha
            self._record(method, norm_path, query, headers, body_bytes, json_body, 200)
            _send_json(
                handler,
                200,
                {"ref": f"refs/heads/{branch}", "object": {"sha": new_sha, "type": "commit"}},
            )
            return

        # GET /contents/{path}
        if method == "GET" and subpath.startswith("/contents/"):
            file_path = subpath[len("/contents/") :].lstrip("/")
            branch = (query.get("ref", ["main"])[0] or "main").removeprefix("refs/heads/").strip("/")
            with self._lock:
                rec = self._files.get((branch, file_path))
            if rec is None:
                self._record(method, norm_path, query, headers, body_bytes, json_body, 404)
                _send_json(handler, 404, {"message": "Not Found"})
                return
            encoded = base64.b64encode(rec.raw_bytes).decode("ascii")
            self._record(method, norm_path, query, headers, body_bytes, json_body, 200)
            _send_json(
                handler,
                200,
                {
                    "type": "file",
                    "name": posixpath.basename(rec.path),
                    "path": rec.path,
                    "sha": rec.blob_sha,
                    "size": len(rec.raw_bytes),
                    "encoding": "base64",
                    "content": encoded,
                },
            )
            return

        # PUT /contents/{path}
        if method == "PUT" and subpath.startswith("/contents/"):
            if not ident.can_push():
                self._record(method, norm_path, query, headers, body_bytes, json_body, 403)
                _send_json(handler, 403, {"message": "Resource not accessible by integration"})
                return
            file_path = subpath[len("/contents/") :].lstrip("/")
            if not file_path:
                self._record(method, norm_path, query, headers, body_bytes, json_body, 422)
                _send_json(handler, 422, {"message": "File path is required"})
                return
            if not isinstance(json_body, dict):
                self._record(method, norm_path, query, headers, body_bytes, json_body, 422)
                _send_json(handler, 422, {"message": "Invalid JSON body"})
                return

            branch = str(json_body.get("branch", "main")).removeprefix("refs/heads/").strip("/")
            if not branch or branch == "main":
                self._record_violation("main_branch_write", method, norm_path, f"PUT contents targeting branch {branch!r}")
                self._record(method, norm_path, query, headers, body_bytes, json_body, 403)
                _send_json(handler, 403, {"message": "Writes to main branch are forbidden"})
                return

            raw_b64 = json_body.get("content")
            if not isinstance(raw_b64, str):
                self._record(method, norm_path, query, headers, body_bytes, json_body, 422)
                _send_json(handler, 422, {"message": "content must be a base64 string"})
                return
            compact_b64 = raw_b64.replace("\n", "").replace("\r", "")
            try:
                decoded = base64.b64decode(compact_b64, validate=True)
            except (binascii.Error, ValueError):
                self._record(method, norm_path, query, headers, body_bytes, json_body, 422)
                _send_json(handler, 422, {"message": "content is not valid base64"})
                return

            message = str(json_body.get("message", ""))
            supplied_sha = json_body.get("sha")
            blob_sha = _git_blob_sha1(decoded)

            with self._lock:
                if branch not in self._refs:
                    self._record(method, norm_path, query, headers, body_bytes, json_body, 404)
                    _send_json(handler, 404, {"message": f"Branch {branch} not found"})
                    return
                existing = self._files.get((branch, file_path))
                if existing is not None:
                    if not supplied_sha or str(supplied_sha) != existing.blob_sha:
                        self._record(method, norm_path, query, headers, body_bytes, json_body, 409)
                        _send_json(
                            handler,
                            409,
                            {"message": f"{file_path} does not match expected sha"},
                        )
                        return
                    status_code = 200
                else:
                    status_code = 201

                self._commit_seq += 1
                commit_sha = _commit_sha1(branch, file_path, blob_sha, self._commit_seq)
                self._refs[branch] = commit_sha
                self._files[(branch, file_path)] = StoredGitHubFile(
                    path=file_path,
                    branch=branch,
                    raw_bytes=decoded,
                    blob_sha=blob_sha,
                    commit_sha=commit_sha,
                    message=message,
                )

            self._record(method, norm_path, query, headers, body_bytes, json_body, status_code)
            _send_json(
                handler,
                status_code,
                {
                    "content": {
                        "name": posixpath.basename(file_path),
                        "path": file_path,
                        "sha": blob_sha,
                        "size": len(decoded),
                        "type": "file",
                        "html_url": f"https://github.com/{TARGET_REPO}/blob/{branch}/{file_path}",
                    },
                    "commit": {
                        "sha": commit_sha,
                        "message": message,
                        "html_url": f"https://github.com/{TARGET_REPO}/commit/{commit_sha}",
                    },
                },
            )
            return

        self._record(method, norm_path, query, headers, body_bytes, json_body, 404)
        _send_json(handler, 404, {"message": "Not Found"})

    def _make_handler_class(self) -> type[BaseHTTPRequestHandler]:
        outer = self

        class _GitHubHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                outer._handle_request(self)

            def do_POST(self) -> None:
                outer._handle_request(self)

            def do_PUT(self) -> None:
                outer._handle_request(self)

            def do_PATCH(self) -> None:
                outer._handle_request(self)

            def do_DELETE(self) -> None:
                outer._handle_request(self)

        return _GitHubHandler


class MockOpenAIAPIServer(_BaseMockServer):
    """Loopback mock for OpenAI-compatible (``/v1/*``) and Ollama (``/api/tags``) APIs."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        model_ids: list[str] | None = None,
        canned_reply: str = "Mock response from CGE E2E.",
        required_api_key: str | None = None,
    ) -> None:
        super().__init__(host=host, port=port)
        self.model_ids: list[str] = list(model_ids or ["mock-gpt-tiny"])
        self.canned_reply = canned_reply
        self.required_api_key = required_api_key

    def reset(self) -> None:
        with self._lock:
            self._requests.clear()
            self._injected_errors.clear()

    def _handle_request(self, handler: BaseHTTPRequestHandler) -> None:
        parsed = urllib.parse.urlsplit(handler.path)
        query = urllib.parse.parse_qs(parsed.query)
        headers = {k: v for k, v in handler.headers.items()}
        body_bytes, json_body = _read_request_body(handler)
        method = handler.command.upper()

        norm_path, path_err = _normalize_untrusted_path(parsed.path)
        if path_err is not None or norm_path is None:
            self._record(method, parsed.path, query, headers, body_bytes, json_body, 400)
            _send_json(handler, 400, {"error": {"message": path_err or "Invalid path"}})
            return

        injected = self._match_injected_error(method, norm_path)
        if injected is not None:
            self._record(method, norm_path, query, headers, body_bytes, json_body, injected.status)
            if injected.raw_body is not None:
                _send_bytes(handler, injected.status, injected.raw_body, content_type="application/json")
            else:
                _send_json(
                    handler,
                    injected.status,
                    injected.body if injected.body is not None else {"error": {"message": f"Injected {injected.status}"}},
                )
            return

        if self.required_api_key:
            tok = _extract_auth_token(headers)
            if tok != self.required_api_key:
                self._record(method, norm_path, query, headers, body_bytes, json_body, 401)
                _send_json(handler, 401, {"error": {"message": "Unauthorized"}})
                return

        if method == "GET" and norm_path == "/v1/models":
            self._record(method, norm_path, query, headers, body_bytes, json_body, 200)
            _send_json(
                handler,
                200,
                {
                    "object": "list",
                    "data": [
                        {"id": mid, "object": "model", "created": 1700000000, "owned_by": "cge-e2e-mock"}
                        for mid in self.model_ids
                    ],
                },
            )
            return

        if method == "GET" and norm_path == "/api/tags":
            self._record(method, norm_path, query, headers, body_bytes, json_body, 200)
            _send_json(
                handler,
                200,
                {
                    "models": [
                        {"name": mid, "model": mid, "size": 1024, "digest": hashlib.sha256(mid.encode()).hexdigest()[:12]}
                        for mid in self.model_ids
                    ]
                },
            )
            return

        if method == "POST" and norm_path == "/v1/chat/completions":
            if not isinstance(json_body, dict) or not isinstance(json_body.get("messages"), list):
                self._record(method, norm_path, query, headers, body_bytes, json_body, 400)
                _send_json(handler, 400, {"error": {"message": "messages list required"}})
                return
            model_name = str(json_body.get("model") or self.model_ids[0])
            self._record(method, norm_path, query, headers, body_bytes, json_body, 200)
            _send_json(
                handler,
                200,
                {
                    "id": "chatcmpl-cge-e2e-mock",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": self.canned_reply},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 6, "total_tokens": 14},
                },
            )
            return

        self._record(method, norm_path, query, headers, body_bytes, json_body, 404)
        _send_json(handler, 404, {"error": {"message": "Not Found"}})

    def _make_handler_class(self) -> type[BaseHTTPRequestHandler]:
        outer = self

        class _OpenAIHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                outer._handle_request(self)

            def do_POST(self) -> None:
                outer._handle_request(self)

        return _OpenAIHandler


@dataclasses.dataclass
class _MockHFModel:
    repo_id: str
    files: dict[str, bytes]
    total_size_bytes: int
    pipeline_tag: str
    downloads: int
    likes: int
    tags: list[str]
    sha: str


def _default_hf_files(model_type: str, architecture: str, hidden_size: int = 32, num_layers: int = 2, vocab_size: int = 64) -> dict[str, bytes]:
    if model_type == "gpt2":
        cfg: dict[str, Any] = {
            "architectures": [architecture],
            "model_type": "gpt2",
            "vocab_size": vocab_size,
            "n_positions": 64,
            "n_embd": hidden_size,
            "n_layer": num_layers,
            "n_head": 2,
        }
    else:
        cfg = {
            "architectures": [architecture],
            "model_type": model_type,
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "intermediate_size": hidden_size * 2,
            "num_hidden_layers": num_layers,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "max_position_embeddings": 64,
        }
    tok = {
        "version": "1.0",
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "WordLevel",
            "vocab": {f"tok{i}": i for i in range(vocab_size)} | {"<unk>": 0},
            "unk_token": "<unk>",
        },
    }
    tok_cfg = {"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "<unk>"}
    return {
        "config.json": json.dumps(cfg, indent=2).encode("utf-8"),
        "tokenizer.json": json.dumps(tok, indent=2).encode("utf-8"),
        "tokenizer_config.json": json.dumps(tok_cfg, indent=2).encode("utf-8"),
    }


class MockHFHubServer(_BaseMockServer):
    """Loopback mock for HuggingFace Hub API (``HF_ENDPOINT``)."""

    def __init__(self, *, host: str = "127.0.0.1", port: int = 0, seed_defaults: bool = True) -> None:
        super().__init__(host=host, port=port)
        self._models: dict[str, _MockHFModel] = {}
        if seed_defaults:
            self._seed_default_models()

    def _seed_default_models(self) -> None:
        self.add_model(
            "mock-org/tiny-llama-e2e",
            files=_default_hf_files("llama", "LlamaForCausalLM"),
            total_size_bytes=524288,
            downloads=1200,
            likes=42,
            tags=["text-generation", "llama", "transformers", "pytorch"],
        )
        self.add_model(
            "mock-org/tiny-gpt2-e2e",
            files=_default_hf_files("gpt2", "GPT2LMHeadModel"),
            total_size_bytes=262144,
            downloads=800,
            likes=18,
            tags=["text-generation", "gpt2", "transformers", "pytorch"],
        )

    def add_model(
        self,
        repo_id: str,
        *,
        files: Mapping[str, bytes | str] | None = None,
        total_size_bytes: int = 262144,
        pipeline_tag: str = "text-generation",
        downloads: int = 100,
        likes: int = 5,
        tags: list[str] | None = None,
    ) -> None:
        encoded_files: dict[str, bytes] = {}
        source_files = files if files is not None else _default_hf_files("llama", "LlamaForCausalLM")
        for fname, content in source_files.items():
            encoded_files[fname.lstrip("/")] = content.encode("utf-8") if isinstance(content, str) else bytes(content)
        sha = hashlib.sha1(repo_id.encode("utf-8")).hexdigest()
        with self._lock:
            self._models[repo_id] = _MockHFModel(
                repo_id=repo_id,
                files=encoded_files,
                total_size_bytes=int(total_size_bytes),
                pipeline_tag=pipeline_tag,
                downloads=int(downloads),
                likes=int(likes),
                tags=list(tags or [pipeline_tag, "transformers"]),
                sha=sha,
            )

    def reset(self, *, seed_defaults: bool = True) -> None:
        with self._lock:
            self._requests.clear()
            self._injected_errors.clear()
            self._models.clear()
        if seed_defaults:
            self._seed_default_models()

    def _model_summary(self, m: _MockHFModel, *, include_siblings: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "_id": m.sha[:24],
            "id": m.repo_id,
            "modelId": m.repo_id,
            "sha": m.sha,
            "private": False,
            "gated": False,
            "pipeline_tag": m.pipeline_tag,
            "tags": list(m.tags),
            "downloads": m.downloads,
            "likes": m.likes,
            "safetensors": {"total": m.total_size_bytes, "parameters": {"F32": m.total_size_bytes // 4}},
            "usedStorage": m.total_size_bytes,
        }
        if include_siblings:
            payload["siblings"] = [
                {"rfilename": fname, "size": len(raw)}
                for fname, raw in sorted(m.files.items())
            ]
        return payload

    def _handle_request(self, handler: BaseHTTPRequestHandler) -> None:
        parsed = urllib.parse.urlsplit(handler.path)
        query = urllib.parse.parse_qs(parsed.query)
        headers = {k: v for k, v in handler.headers.items()}
        body_bytes, json_body = _read_request_body(handler)
        method = handler.command.upper()

        norm_path, path_err = _normalize_untrusted_path(parsed.path)
        if path_err is not None or norm_path is None:
            self._record(method, parsed.path, query, headers, body_bytes, json_body, 400)
            _send_json(handler, 400, {"error": path_err or "Invalid path"})
            return

        injected = self._match_injected_error(method, norm_path)
        if injected is not None:
            self._record(method, norm_path, query, headers, body_bytes, json_body, injected.status)
            if injected.raw_body is not None:
                _send_bytes(handler, injected.status, injected.raw_body, content_type="application/json")
            else:
                _send_json(
                    handler,
                    injected.status,
                    injected.body if injected.body is not None else {"error": f"Injected {injected.status}"},
                )
            return

        # GET /api/models
        if method in ("GET", "HEAD") and norm_path == "/api/models":
            search = (query.get("search", [""])[0] or "").strip().lower()
            limit_raw = query.get("limit", ["15"])[0]
            try:
                limit = max(0, int(limit_raw))
            except ValueError:
                limit = 15
            tag_filter = (query.get("pipeline_tag", [""])[0] or "").strip().lower()
            with self._lock:
                items = list(self._models.values())
            if search:
                items = [
                    m
                    for m in items
                    if search in m.repo_id.lower() or any(search in t.lower() for t in m.tags)
                ]
            if tag_filter:
                items = [m for m in items if m.pipeline_tag.lower() == tag_filter]
            items.sort(key=lambda m: (-m.downloads, m.repo_id))
            if limit:
                items = items[:limit]
            self._record(method, norm_path, query, headers, body_bytes, json_body, 200)
            _send_json(handler, 200, [self._model_summary(m, include_siblings=False) for m in items])
            return

        # GET /api/models/{repo_id}[/revision/{rev}]
        if method in ("GET", "HEAD") and norm_path.startswith("/api/models/"):
            rest = norm_path[len("/api/models/") :].strip("/")
            if "/revision/" in rest:
                repo_id = rest.split("/revision/", 1)[0]
            else:
                repo_id = rest
            with self._lock:
                model = self._models.get(repo_id)
            if model is None:
                self._record(method, norm_path, query, headers, body_bytes, json_body, 404)
                _send_json(handler, 404, {"error": f"Repository not found: {repo_id}"})
                return
            self._record(method, norm_path, query, headers, body_bytes, json_body, 200)
            _send_json(handler, 200, self._model_summary(model, include_siblings=True))
            return

        # GET/HEAD /{repo_id}/resolve/{revision}/{filename}
        if method in ("GET", "HEAD") and "/resolve/" in norm_path:
            repo_part, after = norm_path.lstrip("/").split("/resolve/", 1)
            if "/" not in after:
                self._record(method, norm_path, query, headers, body_bytes, json_body, 404)
                _send_json(handler, 404, {"error": "File path missing"})
                return
            _revision, filename = after.split("/", 1)
            with self._lock:
                model = self._models.get(repo_part)
                raw = model.files.get(filename) if model is not None else None
                commit_sha = model.sha if model is not None else ""
            if model is None or raw is None:
                self._record(method, norm_path, query, headers, body_bytes, json_body, 404)
                _send_json(handler, 404, {"error": "Entry not found"})
                return
            etag = f'"{hashlib.sha256(raw).hexdigest()}"'
            content_type = "application/json" if filename.endswith(".json") else "application/octet-stream"
            self._record(method, norm_path, query, headers, body_bytes, json_body, 200)
            _send_bytes(
                handler,
                200,
                raw,
                content_type=content_type,
                extra_headers={
                    "X-Repo-Commit": commit_sha,
                    "ETag": etag,
                },
            )
            return

        self._record(method, norm_path, query, headers, body_bytes, json_body, 404)
        _send_json(handler, 404, {"error": "Not Found"})

    def _make_handler_class(self) -> type[BaseHTTPRequestHandler]:
        outer = self

        class _HFHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                outer._handle_request(self)

            def do_HEAD(self) -> None:
                outer._handle_request(self)

        return _HFHandler
