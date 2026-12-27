"""Owner-only GitHub Contents API uploader locked strictly to tspitbull1 (id=353578039, push=true)."""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from cge_bench.config import (
    DEFAULT_RESULTS_BRANCH,
    OWNER_ID,
    OWNER_LOGIN,
    TARGET_REPO,
    get_github_api_url,
    get_token_config_path,
)
from cge_bench.reporting.exporter import export_html, export_json, export_markdown
from cge_bench.schemas import AuthSource, BenchmarkRun, GitHubAuthStatus

_BRANCH_SAFE_RE = re.compile(r"^[A-Za-z0-9._/-]{1,120}$")
_FORBIDDEN_BRANCHES = frozenset({"main", "master"})


def _sanitize_secret(msg: str, token: str | None) -> str:
    out = str(msg)
    if token and len(token) >= 4:
        out = out.replace(token, "[REDACTED]")
    out = re.sub(r"(Bearer|token)\s+[A-Za-z0-9._-]+", r"\1 [REDACTED]", out, flags=re.IGNORECASE)
    return out


def _read_stored_token() -> str | None:
    p = get_token_config_path(ensure_parent=False)
    if not p.is_file():
        return None
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        tok = raw.get("token") if isinstance(raw, dict) else None
        return tok.strip() if isinstance(tok, str) and tok.strip() else None
    except Exception:
        return None


def save_github_token(token: str) -> Path | None:
    """Persist token with strict 0o600 permissions, or delete the file if empty."""
    cleaned = str(token or "").strip()
    path = get_token_config_path(ensure_parent=True)
    if not cleaned:
        clear_github_token()
        return None

    payload = (json.dumps({"token": cleaned}, indent=2) + "\n").encode("utf-8")
    tmp = path.with_suffix(".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, payload)
    finally:
        os.close(fd)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    os.chmod(path, 0o600)
    return path


def clear_github_token() -> None:
    """Delete saved GitHub token file if present."""
    path = get_token_config_path(ensure_parent=False)
    if path.exists():
        path.unlink(missing_ok=True)


def _resolve_token(explicit_token: str | None, api_base: str) -> tuple[str | None, AuthSource]:
    if explicit_token is not None and explicit_token.strip():
        return explicit_token.strip(), "token_env"
    for env_name in ("GITHUB_TOKEN", "GH_TOKEN"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val, "token_env"
    stored = _read_stored_token()
    if stored:
        return stored, "token_config"

    # Skip container gh CLI when targeting a custom mock API URL so tests remain deterministic
    if api_base.rstrip("/") == "https://api.github.com":
        try:
            proc = subprocess.run(
                ["gh", "auth", "token"],
                capture_output=True,
                text=True,
                timeout=4,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip(), "gh_cli"
        except Exception:
            pass
    return None, "none"


def _gh_request(
    method: str,
    url: str,
    token: str,
    *,
    json_body: dict[str, Any] | None = None,
    timeout: float = 15.0,
) -> tuple[int, Any]:
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "User-Agent": "cge-bench/0.1",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    data = None
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as exc:
        raw = ""
        try:
            raw = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        try:
            parsed = json.loads(raw) if raw.strip() else {"message": exc.reason}
        except Exception:
            parsed = {"message": _sanitize_secret(raw[:200] or str(exc.reason), token)}
        return exc.code, parsed


def _validate_target_branch(branch: str) -> str:
    cleaned = str(branch or "").strip()
    if cleaned.startswith("refs/heads/"):
        cleaned = cleaned[len("refs/heads/"):]
    if not cleaned or ".." in cleaned or "\\" in cleaned or cleaned.startswith("/") or cleaned.endswith("/"):
        raise ValueError(f"Invalid target branch name: {branch!r}")
    if not _BRANCH_SAFE_RE.fullmatch(cleaned):
        raise ValueError(f"Unsafe target branch name: {branch!r}")
    if cleaned.lower() in _FORBIDDEN_BRANCHES:
        raise ValueError(f"Direct upload to protected branch '{cleaned}' is forbidden.")
    return cleaned


def check_github_owner(
    *,
    api_base_url: str | None = None,
    token: str | None = None,
) -> GitHubAuthStatus:
    """Verify triple owner gate: login.lower()=='tspitbull1', id==353578039, and permissions.push==True.

    Intentionally does NOT inspect X-OAuth-Scopes so GitHub App tokens with empty scopes succeed.
    """
    api_base = (api_base_url or get_github_api_url()).rstrip("/")
    tok, source = _resolve_token(token, api_base)
    if not tok:
        return GitHubAuthStatus(
            authenticated=False,
            is_owner=False,
            has_push_permission=False,
            auth_source="none",
            reason="No GitHub token configured (local exports remain fully enabled).",
        )

    try:
        u_status, u_data = _gh_request("GET", f"{api_base}/user", tok)
    except Exception as exc:
        return GitHubAuthStatus(
            authenticated=False,
            is_owner=False,
            has_push_permission=False,
            auth_source=source,
            reason=f"GitHub API unreachable: {_sanitize_secret(type(exc).__name__, tok)}",
        )

    if u_status != 200 or not isinstance(u_data, dict):
        return GitHubAuthStatus(
            authenticated=False,
            is_owner=False,
            has_push_permission=False,
            auth_source=source,
            reason=f"GitHub authentication failed (HTTP {u_status}).",
        )

    login = u_data.get("login")
    user_id = u_data.get("id")
    login_str = str(login) if isinstance(login, str) else None
    id_int = user_id if isinstance(user_id, int) and not isinstance(user_id, bool) else None

    try:
        r_status, r_data = _gh_request("GET", f"{api_base}/repos/{TARGET_REPO}", tok)
    except Exception as exc:
        return GitHubAuthStatus(
            authenticated=True,
            login=login_str,
            user_id=id_int,
            has_push_permission=False,
            is_owner=False,
            auth_source=source,
            reason=f"Repo permission check failed: {_sanitize_secret(type(exc).__name__, tok)}",
        )

    if r_status != 200 or not isinstance(r_data, dict):
        return GitHubAuthStatus(
            authenticated=True,
            login=login_str,
            user_id=id_int,
            has_push_permission=False,
            is_owner=False,
            auth_source=source,
            reason=f"Repository access denied (HTTP {r_status}).",
        )

    perms = r_data.get("permissions")
    has_push = isinstance(perms, dict) and (perms.get("push") is True)
    login_ok = login_str is not None and login_str.lower() == OWNER_LOGIN.lower()
    id_ok = id_int == OWNER_ID
    is_owner = bool(login_ok and id_ok and has_push)

    if is_owner:
        reason = "Verified repository owner tspitbull1 with push permission."
    elif not login_ok or not id_ok:
        reason = "Upload locked: GitHub account does not match owner tspitbull1 (id=353578039)."
    else:
        reason = "Upload locked: token lacks permissions.push=true on tspitbull1/CGE-Studio."

    return GitHubAuthStatus(
        authenticated=True,
        login=login_str,
        user_id=id_int,
        has_push_permission=has_push,
        is_owner=is_owner,
        auth_source=source,
        reason=reason,
    )


def upload_run_to_github(
    run: BenchmarkRun,
    *,
    branch: str = DEFAULT_RESULTS_BRANCH,
    dry_run: bool = False,
    api_base_url: str | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    """Upload run bundle via GitHub Contents API to a non-main branch (owner-locked)."""
    # Refuse protected branches client-side before making any network calls
    branch_clean = _validate_target_branch(branch)

    api_base = (api_base_url or get_github_api_url()).rstrip("/")
    tok, _source = _resolve_token(token, api_base)
    status = check_github_owner(api_base_url=api_base, token=tok)
    if not status.is_owner or not tok:
        raise PermissionError(status.reason)

    prefix = f"benchmarks/{run.run_id}"
    files: dict[str, bytes] = {
        f"{prefix}/run.json": export_json(run).encode("utf-8"),
        f"{prefix}/report_uk.md": export_markdown(run, lang="uk").encode("utf-8"),
        f"{prefix}/report_en.md": export_markdown(run, lang="en").encode("utf-8"),
        f"{prefix}/report_uk.html": export_html(run, lang="uk").encode("utf-8"),
        f"{prefix}/report_en.html": export_html(run, lang="en").encode("utf-8"),
        f"{prefix}/manifest.json": (
            json.dumps(
                {
                    "run_id": run.run_id,
                    "repo_version": run.repo_version,
                    "repo_commit": run.repo_commit,
                    "manifest_sha256": run.manifest_sha256,
                    "summary": run.summary,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        ).encode("utf-8"),
    }

    if dry_run:
        return {
            "status": "dry_run",
            "uploaded": False,
            "dry_run": True,
            "repo": TARGET_REPO,
            "branch": branch_clean,
            "owner_login": status.login,
            "files": sorted(files.keys()),
        }

    # Ensure target branch exists without ever force-updating refs
    ref_url = f"{api_base}/repos/{TARGET_REPO}/git/ref/heads/{urllib.parse.quote(branch_clean, safe='/')}"
    ref_status, _ref_data = _gh_request("GET", ref_url, tok)
    if ref_status == 404:
        main_status, main_data = _gh_request("GET", f"{api_base}/repos/{TARGET_REPO}/git/ref/heads/main", tok)
        if main_status != 200 or not isinstance(main_data, dict):
            raise RuntimeError(f"Failed to read base branch ref (HTTP {main_status}).")
        base_sha = (main_data.get("object") or {}).get("sha")
        if not base_sha:
            raise RuntimeError("Missing base commit SHA for main branch.")
        create_status, _create_data = _gh_request(
            "POST",
            f"{api_base}/repos/{TARGET_REPO}/git/refs",
            tok,
            json_body={"ref": f"refs/heads/{branch_clean}", "sha": base_sha},
        )
        if create_status not in (200, 201, 422):
            raise RuntimeError(f"Failed to create branch '{branch_clean}' (HTTP {create_status}).")
    elif ref_status != 200:
        raise RuntimeError(f"Failed to inspect branch '{branch_clean}' (HTTP {ref_status}).")

    uploaded_files: list[str] = []
    commit_shas: list[str] = []
    for path, content_bytes in files.items():
        quoted_path = urllib.parse.quote(path, safe="/")
        contents_url = f"{api_base}/repos/{TARGET_REPO}/contents/{quoted_path}"
        get_url = f"{contents_url}?ref={urllib.parse.quote(branch_clean, safe='/')}"
        g_status, g_data = _gh_request("GET", get_url, tok)
        existing_sha = g_data.get("sha") if (g_status == 200 and isinstance(g_data, dict)) else None

        body: dict[str, Any] = {
            "message": f"bench({run.run_id}): update {Path(path).name}",
            "content": base64.b64encode(content_bytes).decode("ascii"),
            "branch": branch_clean,
        }
        if existing_sha:
            body["sha"] = existing_sha

        p_status, p_data = _gh_request("PUT", contents_url, tok, json_body=body)
        if p_status not in (200, 201):
            raise RuntimeError(
                f"GitHub Contents API upload failed for {path} (HTTP {p_status})."
            )
        uploaded_files.append(path)
        if isinstance(p_data, dict):
            c_sha = ((p_data.get("commit") or {}).get("sha")) if isinstance(p_data.get("commit"), dict) else None
            if c_sha:
                commit_shas.append(str(c_sha))

    return {
        "status": "uploaded",
        "uploaded": True,
        "dry_run": False,
        "repo": TARGET_REPO,
        "branch": branch_clean,
        "owner_login": status.login,
        "files": uploaded_files,
        "latest_commit_sha": commit_shas[-1] if commit_shas else None,
        "url": f"https://github.com/{TARGET_REPO}/tree/{branch_clean}/{prefix}",
    }
