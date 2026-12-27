"""HuggingFace Hub search, info lookup, and safe local download respecting HF_ENDPOINT."""

from __future__ import annotations

import json
import os
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

from cge_bench.config import get_models_download_dir
from cge_bench.llm.prober import probe_local_model
from cge_bench.schemas import ModelKind, ModelPassport

_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)?$")
_ALLOWED_SINGLE_SKIP_PREFIXES = (".git", ".cache")


def _hf_endpoint() -> str:
    raw = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
    if raw:
        parsed = urllib.parse.urlparse(raw)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Invalid HF_ENDPOINT URL: {raw!r}")
        return raw
    return "https://huggingface.co"


def validate_repo_id(repo_id: str) -> str:
    """Validate HuggingFace repo_id strictly against path traversal and injection."""
    rid = repo_id.strip()
    if not rid or ".." in rid or "\\" in rid or not _REPO_ID_RE.fullmatch(rid):
        raise ValueError(f"Invalid HuggingFace repo_id: {repo_id!r}")
    return rid


def _validate_rel_filename(name: str) -> str:
    cleaned = name.strip().replace("\\", "/")
    if not cleaned or cleaned.startswith("/") or ".." in cleaned.split("/"):
        raise ValueError(f"Unsafe HuggingFace filename blocked: {name!r}")
    return cleaned


def _hf_headers() -> dict[str, str]:
    headers = {"Accept": "application/json", "User-Agent": "cge-bench/0.1"}
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return headers


def _http_get_json(url: str, timeout: float = 20.0) -> Any:
    req = urllib.request.Request(url, headers=_hf_headers(), method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def search_hf_models(query: str, limit: int = 15, task: str = "text-generation") -> list[dict[str, Any]]:
    """Search HuggingFace Hub models using ``HF_ENDPOINT`` REST API."""
    ep = _hf_endpoint()
    lim = max(1, min(int(limit), 50))
    params = {"search": query.strip(), "limit": str(lim)}
    if task:
        params["filter"] = task
    url = f"{ep}/api/models?{urllib.parse.urlencode(params)}"
    data = _http_get_json(url)
    if not isinstance(data, list):
        return []
    out: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        rid = item.get("id") or item.get("modelId") or ""
        if not rid:
            continue
        out.append(
            {
                "repo_id": str(rid),
                "downloads": int(item.get("downloads") or 0),
                "likes": int(item.get("likes") or 0),
                "pipeline_tag": item.get("pipeline_tag"),
                "tags": list(item.get("tags") or []),
                "private": bool(item.get("private", False)),
                "gated": bool(item.get("gated", False)),
            }
        )
    return out


def get_hf_model_info(repo_id: str) -> dict[str, Any]:
    """Fetch HuggingFace model metadata and file listing from ``HF_ENDPOINT``."""
    rid = validate_repo_id(repo_id)
    ep = _hf_endpoint()
    url = f"{ep}/api/models/{urllib.parse.quote(rid, safe='/')}"
    data = _http_get_json(url)
    if not isinstance(data, dict):
        raise ValueError(f"Unexpected HuggingFace model info payload for {rid}")
    siblings = data.get("siblings") or []
    files = []
    siblings_bytes = 0
    for s in siblings:
        if isinstance(s, dict) and s.get("rfilename"):
            fsize = int(s["size"]) if isinstance(s.get("size"), (int, float)) else None
            if fsize and fsize > 0:
                siblings_bytes += fsize
            files.append({"rfilename": str(s["rfilename"]), "size": fsize})

    st_obj = data.get("safetensors")
    st_bytes = int(st_obj["total"]) if isinstance(st_obj, dict) and isinstance(st_obj.get("total"), (int, float)) else 0
    used_bytes = int(data["usedStorage"]) if isinstance(data.get("usedStorage"), (int, float)) else 0
    total_bytes = max(used_bytes, st_bytes, siblings_bytes)
    size_mb = round(total_bytes / (1024**2), 2) if total_bytes > 0 else 0.0
    est_ram_gb = round(max(0.25, (total_bytes / (1024**3)) * 1.35 + 0.2), 2) if total_bytes > 0 else 0.5

    ram_warning: str | None = None
    try:
        import psutil  # noqa: PLC0415

        avail_gb = psutil.virtual_memory().available / (1024**3)
        if est_ram_gb > avail_gb:
            ram_warning = f"Estimated RAM ({est_ram_gb:.1f} GB) exceeds available RAM ({avail_gb:.1f} GB)."
    except Exception:
        pass

    return {
        "repo_id": str(data.get("id") or rid),
        "sha": data.get("sha"),
        "downloads": int(data.get("downloads") or 0),
        "likes": int(data.get("likes") or 0),
        "pipeline_tag": data.get("pipeline_tag"),
        "tags": list(data.get("tags") or []),
        "siblings": files,
        "config": data.get("config") or {},
        "gated": bool(data.get("gated", False)),
        "private": bool(data.get("private", False)),
        "size_bytes": total_bytes,
        "size_mb": size_mb,
        "est_ram_gb": est_ram_gb,
        "ram_warning": ram_warning,
    }


def _select_download_files(siblings: list[dict[str, Any]]) -> list[str]:
    names = [str(s["rfilename"]) for s in siblings if s.get("rfilename")]
    if not names:
        return ["config.json"]
    selected: list[str] = []
    has_safetensors = any(n.endswith(".safetensors") for n in names)
    for raw in names:
        try:
            name = _validate_rel_filename(raw)
        except ValueError:
            raise
        if any(name.startswith(pref) for pref in _ALLOWED_SINGLE_SKIP_PREFIXES):
            continue
        low = name.lower()
        # Skip duplicate pytorch_model.bin when safetensors exists
        if has_safetensors and low.endswith(".bin") and "model" in low:
            continue
        if low.endswith((".md", ".png", ".jpg", ".jpeg", ".gif", ".pdf", ".h5", ".msgpack", ".tflite", ".ot")):
            continue
        selected.append(name)
    return selected or names[:1]


def download_hf_model(
    repo_id: str,
    dest_dir: Path | None = None,
    *,
    revision: str = "main",
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> ModelPassport:
    """Download a HuggingFace model repo into isolated local storage and probe capabilities."""
    rid = validate_repo_id(repo_id)
    rev = revision.strip() or "main"
    if ".." in rev or "/" in rev or "\\" in rev:
        raise ValueError(f"Unsafe revision: {revision!r}")

    info = get_hf_model_info(rid)
    files = _select_download_files(info["siblings"])
    ep = _hf_endpoint()

    base_store = (dest_dir or get_models_download_dir(ensure=True)).expanduser().resolve()
    target_dir = (base_store / rid.replace("/", "__")).resolve()
    if base_store not in target_dir.parents and target_dir != base_store:
        raise ValueError(f"Destination path escapes store root: {target_dir}")
    target_dir.mkdir(parents=True, exist_ok=True)

    total_files = len(files)
    if progress_cb:
        progress_cb({"phase": "started", "repo_id": rid, "total_files": total_files, "done_files": 0, "pct": 0})

    for idx, rel in enumerate(files, start=1):
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Download cancelled")
        safe_rel = _validate_rel_filename(rel)
        dest_file = (target_dir / safe_rel).resolve()
        if target_dir not in dest_file.parents:
            raise ValueError(f"Path traversal blocked for {safe_rel!r}")
        dest_file.parent.mkdir(parents=True, exist_ok=True)

        dl_url = f"{ep}/{urllib.parse.quote(rid, safe='/')}/resolve/{urllib.parse.quote(rev, safe='')}/{urllib.parse.quote(safe_rel, safe='/')}"
        req = urllib.request.Request(dl_url, headers=_hf_headers(), method="GET")
        tmp_file = dest_file.with_suffix(dest_file.suffix + ".part")
        with urllib.request.urlopen(req, timeout=120) as resp, tmp_file.open("wb") as out_fh:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    out_fh.close()
                    tmp_file.unlink(missing_ok=True)
                    raise RuntimeError("Download cancelled")
                chunk = resp.read(65536)
                if not chunk:
                    break
                out_fh.write(chunk)
        os.replace(tmp_file, dest_file)
        if progress_cb:
            pct = int(round((idx / max(1, total_files)) * 100))
            progress_cb(
                {
                    "phase": "downloading",
                    "repo_id": rid,
                    "file": safe_rel,
                    "done_files": idx,
                    "total_files": total_files,
                    "pct": pct,
                }
            )

    passport = probe_local_model(
        target_dir,
        display_name=rid,
        kind=ModelKind.HF_HUB,
        source_uri=f"hf://{rid}",
        model_id=f"hf:{rid.replace('/', '--').lower()}",
    )
    if progress_cb:
        progress_cb(
            {
                "phase": "completed",
                "repo_id": rid,
                "model_id": passport.model_id,
                "done_files": total_files,
                "total_files": total_files,
                "pct": 100,
            }
        )
    return passport
