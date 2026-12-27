"""FastAPI REST + SSE server and static 2-window SPA host with strict localhost security."""

from __future__ import annotations

import asyncio
import json
import os
import queue
import threading
import urllib.error
import uuid
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from cge_bench import __version__
from cge_bench.catalog.matcher import match_tests
from cge_bench.catalog.registry_data import load_catalog
from cge_bench.config import discover_repo_root, get_github_api_url
from cge_bench.llm.hardware import probe_environment
from cge_bench.llm.hf_hub import download_hf_model, get_hf_model_info, search_hf_models, validate_repo_id
from cge_bench.llm.presets import list_presets
from cge_bench.llm.prober import probe_api_endpoint, probe_local_model
from cge_bench.llm.store import ModelStore
from cge_bench.reporting.exporter import export_html, export_json, export_markdown
from cge_bench.reporting.github_upload import (
    _sanitize_secret,
    check_github_owner,
    save_github_token,
    upload_run_to_github,
)
from cge_bench.runner.executor import BenchmarkExecutor
from cge_bench.runner.storage import RunStorage, validate_safe_id
from cge_bench.schemas import RunMode

_ALLOWED_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]", "testserver"})
_MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


class SearchRequest(BaseModel):
    query: str = ""
    limit: int = 15
    task: str = "text-generation"


class HfInfoRequest(BaseModel):
    repo_id: str


class HfDownloadRequest(BaseModel):
    repo_id: str
    revision: str = "main"


class RegisterLocalRequest(BaseModel):
    path: str
    display_name: str | None = None


class RegisterApiRequest(BaseModel):
    base_url: str
    api_model_name: str
    api_key: str | None = None
    display_name: str | None = None


class MatchRequest(BaseModel):
    model_ids: list[str] = Field(default_factory=list)


class StartRunRequest(BaseModel):
    model_ids: list[str] = Field(default_factory=list)
    test_ids: list[str] = Field(default_factory=list)
    mode: RunMode = "fast"
    device: str = "cpu"
    timeout_sec: int = 120
    auto_upload: bool = False
    run_id: str | None = None


class TokenRequest(BaseModel):
    token: str = ""


class UploadRequest(BaseModel):
    branch: str = "benchmark-results"
    dry_run: bool = False


class _DownloadJob:
    def __init__(self, job_id: str, repo_id: str) -> None:
        self.job_id = job_id
        self.repo_id = repo_id
        self.status = "starting"
        self.cancel_event = threading.Event()
        self.history: list[dict[str, Any]] = []
        self.subscribers: list[queue.Queue[dict[str, Any] | None]] = []
        self.lock = threading.Lock()
        self.done = False
        self.model_id: str | None = None
        self.error: str | None = None

    def emit(self, event: str, data: dict[str, Any]) -> None:
        msg = {"event": event, "data": data}
        with self.lock:
            self.history.append(msg)
            for q in list(self.subscribers):
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    self.subscribers.remove(q)

    def finish(self) -> None:
        with self.lock:
            self.done = True
            for q in list(self.subscribers):
                try:
                    q.put_nowait(None)
                except queue.Full:
                    pass

    def subscribe(self) -> tuple[list[dict[str, Any]], queue.Queue[dict[str, Any] | None], bool]:
        q: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=200)
        with self.lock:
            replay = list(self.history)
            done = self.done
            if not done:
                self.subscribers.append(q)
            return replay, q, done

    def unsubscribe(self, q: queue.Queue[dict[str, Any] | None]) -> None:
        with self.lock:
            if q in self.subscribers:
                self.subscribers.remove(q)


def _extract_host_name(raw_host: str) -> str:
    h = raw_host.strip().lower()
    if h.startswith("[") and "]" in h:
        return h[: h.index("]") + 1]
    if ":" in h:
        return h.split(":", 1)[0]
    return h


def _sse_format(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _validate_model_id_param(model_id: str) -> None:
    if not model_id or ".." in model_id or "/" in model_id or "\\" in model_id:
        raise HTTPException(status_code=400, detail="Invalid model_id")


def _validate_run_id_param(run_id: str) -> str:
    try:
        return validate_safe_id(run_id, "run_id")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def create_app(repo_root: Path | None = None) -> FastAPI:
    """Create the configured FastAPI application for ``cge-bench``."""
    resolved_root = (repo_root or discover_repo_root()).resolve()
    store = ModelStore()
    storage = RunStorage()
    executor = BenchmarkExecutor(repo_root=resolved_root, storage=storage)
    dl_jobs: dict[str, _DownloadJob] = {}
    dl_lock = threading.Lock()

    app = FastAPI(title="cge-bench", version=__version__)

    @app.middleware("http")
    async def localhost_security_middleware(request: Request, call_next: Any) -> Any:
        raw_host = request.headers.get("host", "")
        if raw_host:
            host_only = _extract_host_name(raw_host)
            if host_only not in _ALLOWED_HOSTS:
                return JSONResponse(status_code=403, content={"detail": "Disallowed Host header"})

        if request.method in _MUTATING_METHODS:
            origin = request.headers.get("origin", "").strip()
            if origin:
                parsed = urlparse(origin)
                origin_host = (parsed.hostname or "").lower()
                if origin_host not in ("127.0.0.1", "localhost", "::1"):
                    return JSONResponse(status_code=403, content={"detail": "Disallowed Origin header"})

        return await call_next(request)

    if _STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    async def serve_index() -> Any:
        index_path = _STATIC_DIR / "index.html"
        if not index_path.is_file():
            return HTMLResponse("<h1>cge-bench UI not found</h1>", status_code=404)
        return FileResponse(str(index_path), media_type="text/html; charset=utf-8")

    @app.get("/api/health")
    async def api_health() -> dict[str, Any]:
        env = probe_environment(repo_root=resolved_root)
        return {
            "status": "ok",
            "version": __version__,
            "repo_version": env.repo_version,
            "repo_commit": env.repo_commit,
        }

    @app.get("/api/environment")
    async def api_environment() -> dict[str, Any]:
        return probe_environment(repo_root=resolved_root).model_dump(mode="json")

    @app.get("/api/presets")
    async def api_presets() -> dict[str, Any]:
        return {"presets": list_presets()}

    @app.get("/api/catalog")
    async def api_catalog(model_ids: str | None = Query(default=None)) -> dict[str, Any]:
        entries = load_catalog(resolved_root)
        cat_counts = Counter(e.category for e in entries)
        payload: dict[str, Any] = {
            "entries": [e.model_dump(mode="json") for e in entries],
            "counts": {
                "total": len(entries),
                "run_script": cat_counts.get("run_script", 0),
                "extra_eval": cat_counts.get("extra_eval", 0),
                "pytest_suite": cat_counts.get("pytest_suite", 0),
            },
        }
        if model_ids:
            wanted = [x.strip() for x in model_ids.split(",") if x.strip()]
            models = [m for m in (store.get(mid) for mid in wanted) if m is not None]
            env = probe_environment(repo_root=resolved_root)
            decisions = match_tests(entries, models, env)
            payload["match_decisions"] = {k: v.model_dump(mode="json") for k, v in decisions.items()}
        return payload

    @app.get("/api/models")
    async def api_models_list() -> dict[str, Any]:
        return {"models": [m.model_dump(mode="json") for m in store.list()]}

    @app.post("/api/models/search")
    async def api_models_search(body: SearchRequest) -> dict[str, Any]:
        try:
            results = await asyncio.to_thread(search_hf_models, body.query, body.limit, body.task)
            return {"results": results}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except urllib.error.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"HuggingFace Hub HTTP {exc.code}") from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"HuggingFace search failed: {type(exc).__name__}") from exc

    @app.post("/api/models/hf-info")
    async def api_models_hf_info(body: HfInfoRequest) -> dict[str, Any]:
        try:
            validate_repo_id(body.repo_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            return await asyncio.to_thread(get_hf_model_info, body.repo_id)
        except urllib.error.HTTPError as exc:
            status = 404 if exc.code == 404 else 502
            raise HTTPException(status_code=status, detail=f"HuggingFace Hub HTTP {exc.code}") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"HuggingFace info failed: {type(exc).__name__}") from exc

    @app.post("/api/models/download", status_code=202)
    async def api_models_download(body: HfDownloadRequest) -> dict[str, Any]:
        try:
            rid = validate_repo_id(body.repo_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rev = body.revision.strip() or "main"
        if ".." in rev or "/" in rev or "\\" in rev:
            raise HTTPException(status_code=400, detail="Invalid revision")

        job_id = f"dl-{uuid.uuid4().hex[:10]}"
        job = _DownloadJob(job_id, rid)
        with dl_lock:
            dl_jobs[job_id] = job

        def _worker() -> None:
            try:
                job.status = "downloading"
                job.emit("progress", {"job_id": job_id, "repo_id": rid, "status": "downloading", "pct": 0})

                def _cb(ev: dict[str, Any]) -> None:
                    job.emit("progress", {"job_id": job_id, **ev})

                passport = download_hf_model(
                    rid,
                    revision=rev,
                    progress_cb=_cb,
                    cancel_event=job.cancel_event,
                )
                store.upsert(passport)
                job.status = "completed"
                job.model_id = passport.model_id
                job.emit(
                    "completed",
                    {
                        "job_id": job_id,
                        "repo_id": rid,
                        "status": "completed",
                        "model_id": passport.model_id,
                        "pct": 100,
                    },
                )
            except Exception as exc:
                if job.cancel_event.is_set() or "cancelled" in str(exc).lower():
                    job.status = "cancelled"
                    job.emit("cancelled", {"job_id": job_id, "repo_id": rid, "status": "cancelled"})
                else:
                    job.status = "failed"
                    job.error = f"{type(exc).__name__}: {exc}"
                    job.emit("error", {"job_id": job_id, "repo_id": rid, "status": "failed", "error": job.error})
            finally:
                job.finish()

        threading.Thread(target=_worker, daemon=True, name=f"cge-dl-{job_id}").start()
        return {"job_id": job_id, "repo_id": rid, "status": "downloading"}

    @app.get("/api/models/downloads/{job_id}/events")
    async def api_models_download_events(job_id: str) -> StreamingResponse:
        with dl_lock:
            job = dl_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Download job not found")

        async def _gen() -> Any:
            replay, q, done = job.subscribe()
            try:
                for ev in replay:
                    yield _sse_format(ev["event"], ev["data"])
                if done:
                    return
                while True:
                    try:
                        item = await asyncio.to_thread(q.get, True, 15.0)
                    except queue.Empty:
                        yield ": ping\n\n"
                        continue
                    if item is None:
                        break
                    yield _sse_format(item["event"], item["data"])
            finally:
                job.unsubscribe(q)

        return StreamingResponse(_gen(), media_type="text/event-stream")

    @app.post("/api/models/downloads/{job_id}/cancel")
    async def api_models_download_cancel(job_id: str) -> dict[str, Any]:
        with dl_lock:
            job = dl_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Download job not found")
        job.cancel_event.set()
        return {"job_id": job_id, "status": "cancelling"}

    @app.post("/api/models/register-local", status_code=201)
    async def api_models_register_local(body: RegisterLocalRequest) -> dict[str, Any]:
        try:
            passport = await asyncio.to_thread(probe_local_model, body.path, body.display_name)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Model probe failed: {type(exc).__name__}") from exc
        store.upsert(passport)
        return passport.model_dump(mode="json")

    @app.post("/api/models/register-api", status_code=201)
    async def api_models_register_api(body: RegisterApiRequest) -> dict[str, Any]:
        try:
            passport = await asyncio.to_thread(
                probe_api_endpoint,
                body.base_url,
                body.api_model_name,
                body.api_key,
                display_name=body.display_name,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_sanitize_secret(str(exc), body.api_key)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"API endpoint probe failed: {_sanitize_secret(type(exc).__name__, body.api_key)}",
            ) from exc
        if passport.probe_status != "ok":
            raise HTTPException(
                status_code=502,
                detail=_sanitize_secret(passport.probe_error or "API endpoint unreachable", body.api_key),
            )
        store.upsert(passport)
        return passport.model_dump(mode="json")

    @app.delete("/api/models/{model_id}")
    async def api_models_delete(model_id: str, remove_files: bool = Query(default=False)) -> dict[str, Any]:
        _validate_model_id_param(model_id)
        deleted = store.delete(model_id, remove_files=remove_files)
        if not deleted:
            raise HTTPException(status_code=404, detail="Model not found")
        return {"deleted": True, "model_id": model_id}

    @app.post("/api/match")
    async def api_match(body: MatchRequest) -> dict[str, Any]:
        entries = load_catalog(resolved_root)
        env = probe_environment(repo_root=resolved_root)
        models = [m for m in (store.get(mid) for mid in body.model_ids) if m is not None]
        decisions = match_tests(entries, models, env)
        compat = sum(1 for d in decisions.values() if d.compatible)
        auto_sel = sum(1 for d in decisions.values() if d.auto_selected)
        return {
            "decisions": {k: v.model_dump(mode="json") for k, v in decisions.items()},
            "counts": {
                "total": len(decisions),
                "compatible": compat,
                "auto_selected": auto_sel,
                "incompatible": len(decisions) - compat,
            },
        }

    @app.post("/api/runs", status_code=202)
    async def api_runs_start(body: StartRunRequest) -> dict[str, Any]:
        models = [m for m in (store.get(mid) for mid in body.model_ids) if m is not None]
        try:
            run_id = executor.start_run(
                models=models,
                test_ids=body.test_ids,
                mode=body.mode,
                device=body.device,
                timeout_sec=body.timeout_sec,
                auto_upload=body.auto_upload,
                run_id=body.run_id,
            )
        except FileExistsError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"run_id": run_id, "status": "running"}

    @app.get("/api/runs")
    async def api_runs_list() -> dict[str, Any]:
        runs = executor.list_runs()
        return {"runs": [r.model_dump(mode="json") for r in runs]}

    @app.get("/api/runs/{run_id}")
    async def api_runs_get(run_id: str) -> dict[str, Any]:
        rid = _validate_run_id_param(run_id)
        run = executor.get_run_state(rid)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return run.model_dump(mode="json")

    @app.get("/api/runs/{run_id}/events")
    async def api_runs_events(run_id: str) -> StreamingResponse:
        rid = _validate_run_id_param(run_id)
        ctx = executor.get_run_context(rid)
        if ctx is None:
            run = executor.get_run_state(rid)
            if run is None:
                raise HTTPException(status_code=404, detail="Run not found")

            async def _static_done() -> Any:
                ev_name = "run_cancelled" if run.status == "cancelled" else ("run_failed" if run.status == "failed" else "run_completed")
                yield _sse_format(ev_name, {"run_id": run.run_id, "status": run.status, "summary": run.summary})

            return StreamingResponse(_static_done(), media_type="text/event-stream")

        async def _stream() -> Any:
            replay, q, done = ctx.subscribe()
            try:
                for ev in replay:
                    yield _sse_format(ev["event"], ev["data"])
                if done:
                    return
                while True:
                    try:
                        item = await asyncio.to_thread(q.get, True, 15.0)
                    except queue.Empty:
                        yield ": ping\n\n"
                        continue
                    if item is None:
                        break
                    yield _sse_format(item["event"], item["data"])
            finally:
                ctx.unsubscribe(q)

        return StreamingResponse(_stream(), media_type="text/event-stream")

    @app.post("/api/runs/{run_id}/cancel")
    async def api_runs_cancel(run_id: str) -> dict[str, Any]:
        rid = _validate_run_id_param(run_id)
        if executor.get_run_state(rid) is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return {"run_id": rid, "cancelled": bool(executor.cancel_run(rid))}

    @app.get("/api/runs/{run_id}/export/{fmt}")
    async def api_runs_export(run_id: str, fmt: str, lang: str = Query(default="uk")) -> Any:
        rid = _validate_run_id_param(run_id)
        fmt_clean = fmt.strip().lower()
        if fmt_clean not in ("json", "md", "html"):
            raise HTTPException(status_code=400, detail=f"Unsupported export format: {fmt!r}")
        run = executor.get_run_state(rid)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        if fmt_clean == "json":
            return PlainTextResponse(export_json(run), media_type="application/json; charset=utf-8")
        if fmt_clean == "md":
            return PlainTextResponse(export_markdown(run, lang=lang), media_type="text/markdown; charset=utf-8")
        return HTMLResponse(export_html(run, lang=lang), media_type="text/html; charset=utf-8")

    @app.get("/api/github/status")
    async def api_github_status() -> dict[str, Any]:
        status = await asyncio.to_thread(check_github_owner, api_base_url=get_github_api_url())
        return status.model_dump(mode="json")

    @app.post("/api/github/token")
    async def api_github_token(body: TokenRequest) -> dict[str, Any]:
        save_github_token(body.token)
        status = await asyncio.to_thread(check_github_owner, api_base_url=get_github_api_url())
        return status.model_dump(mode="json")

    @app.post("/api/runs/{run_id}/upload")
    async def api_runs_upload(run_id: str, body: UploadRequest) -> dict[str, Any]:
        rid = _validate_run_id_param(run_id)
        run = executor.get_run_state(rid)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        try:
            res = await asyncio.to_thread(
                upload_run_to_github,
                run,
                branch=body.branch,
                dry_run=body.dry_run,
                api_base_url=get_github_api_url(),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=_sanitize_secret(str(exc), os.environ.get("GITHUB_TOKEN"))) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"GitHub upload failed: {type(exc).__name__}") from exc

        if not body.dry_run:
            run.github_upload = res
            storage.save_run(run)
        return res

    return app
