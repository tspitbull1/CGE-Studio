"""Threaded benchmark execution engine with SSE event streams, cancellation, and summaries."""

from __future__ import annotations

import queue
import threading
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from cge_bench.catalog.matcher import match_tests
from cge_bench.catalog.registry_data import load_catalog
from cge_bench.config import discover_repo_root
from cge_bench.llm.hardware import probe_environment
from cge_bench.runner.adapters import (
    make_skipped_result,
    make_stub_result,
    run_hf_adapted_entry,
    run_subprocess_entry,
)
from cge_bench.runner.storage import RunStorage, validate_safe_id
from cge_bench.schemas import (
    BenchmarkRun,
    EnvironmentProfile,
    ExecutionStatus,
    MatchDecision,
    ModelPassport,
    RunMode,
    ScientificVerdict,
    TestEntry,
    TestRunResult,
)

POSITIVE_VERDICTS = frozenset({ScientificVerdict.POSITIVE_SUPPORTED, ScientificVerdict.POSITIVE_PASS})
NEGATIVE_VERDICTS = frozenset({ScientificVerdict.NEGATIVE_FALSIFIED, ScientificVerdict.NEGATIVE_FAIL})


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _build_summary(results: list[TestRunResult], entries_by_id: dict[str, TestEntry]) -> dict[str, Any]:
    exec_counts = Counter(r.execution_status.value for r in results)
    sci_counts = Counter(r.scientific_verdict.value for r in results)

    by_family: dict[str, dict[str, int]] = {}
    by_model: dict[str, dict[str, int]] = {}

    for r in results:
        fam = entries_by_id[r.test_id].family if r.test_id in entries_by_id else "UNKNOWN"
        fb = by_family.setdefault(fam, {"total": 0, "passed": 0, "positive": 0, "negative": 0, "inconclusive": 0})
        fb["total"] += 1
        if r.execution_status == ExecutionStatus.PASSED:
            fb["passed"] += 1
        if r.scientific_verdict in POSITIVE_VERDICTS:
            fb["positive"] += 1
        if r.scientific_verdict in NEGATIVE_VERDICTS:
            fb["negative"] += 1
        if r.scientific_verdict == ScientificVerdict.INCONCLUSIVE:
            fb["inconclusive"] += 1

        mk = r.model_id or "no_llm"
        mb = by_model.setdefault(mk, {"total": 0, "passed": 0, "positive": 0, "negative": 0})
        mb["total"] += 1
        if r.execution_status == ExecutionStatus.PASSED:
            mb["passed"] += 1
        if r.scientific_verdict in POSITIVE_VERDICTS:
            mb["positive"] += 1
        if r.scientific_verdict in NEGATIVE_VERDICTS:
            mb["negative"] += 1

    total = len(results)
    passed = exec_counts.get(ExecutionStatus.PASSED.value, 0)
    positive = sum(sci_counts.get(v.value, 0) for v in POSITIVE_VERDICTS)
    negative = sum(sci_counts.get(v.value, 0) for v in NEGATIVE_VERDICTS)
    inconclusive = sci_counts.get(ScientificVerdict.INCONCLUSIVE.value, 0)
    recorded = sci_counts.get(ScientificVerdict.RECORDED_NO_THRESHOLD.value, 0)
    stub = sci_counts.get(ScientificVerdict.STUB_EXCLUDED.value, 0)
    contract_verified = sci_counts.get(ScientificVerdict.CONTRACT_VERIFIED.value, 0)
    oracle_only = sci_counts.get(ScientificVerdict.ORACLE_CEILING_ONLY.value, 0)

    return {
        "total_tests": total,
        "passed": passed,
        "execution_passed": passed,
        "execution_failed": exec_counts.get(ExecutionStatus.FAILED.value, 0),
        "execution_error": exec_counts.get(ExecutionStatus.ERROR.value, 0),
        "execution_timeout": exec_counts.get(ExecutionStatus.TIMEOUT.value, 0),
        "execution_skipped": (
            exec_counts.get(ExecutionStatus.SKIPPED_INCOMPATIBLE.value, 0)
            + exec_counts.get(ExecutionStatus.SKIPPED_MISSING_ASSET.value, 0)
        ),
        "execution_cancelled": exec_counts.get(ExecutionStatus.CANCELLED.value, 0),
        "execution_stub": exec_counts.get(ExecutionStatus.EXCLUDED_STUB.value, 0),
        "stub_excluded": stub,
        "scientific_positive": positive,
        "scientific_supported": sci_counts.get(ScientificVerdict.POSITIVE_SUPPORTED.value, 0),
        "scientific_pass": sci_counts.get(ScientificVerdict.POSITIVE_PASS.value, 0),
        "scientific_inconclusive": inconclusive,
        "scientific_partial": sci_counts.get(ScientificVerdict.PARTIAL.value, 0),
        "scientific_negative": negative,
        "scientific_oracle_ceiling": oracle_only,
        "scientific_recorded": recorded,
        "scientific_contract_verified": contract_verified,
        "scientific_stub_excluded": stub,
        "pass_rate_pct": round((passed / total) * 100.0, 1) if total else 0.0,
        "positive_rate_pct": round((positive / total) * 100.0, 1) if total else 0.0,
        "total_latency_sec": round(sum(r.latency_sec for r in results), 3),
        "by_family": by_family,
        "by_model": by_model,
    }


class _RunContext:
    def __init__(self) -> None:
        self.cancel_event = threading.Event()
        self.history: list[dict[str, Any]] = []
        self.subscribers: list[queue.Queue[dict[str, Any] | None]] = []
        self.lock = threading.Lock()
        self.done = False

    def emit(self, event_type: str, data: dict[str, Any]) -> None:
        payload = {"event": event_type, "data": data, "ts": _now_iso()}
        with self.lock:
            self.history.append(payload)
            dead: list[queue.Queue[dict[str, Any] | None]] = []
            for q in self.subscribers:
                try:
                    q.put_nowait(payload)
                except queue.Full:
                    dead.append(q)
            for q in dead:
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
        q: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=500)
        with self.lock:
            replay = list(self.history)
            is_done = self.done
            if not is_done:
                self.subscribers.append(q)
            return replay, q, is_done

    def unsubscribe(self, q: queue.Queue[dict[str, Any] | None]) -> None:
        with self.lock:
            if q in self.subscribers:
                self.subscribers.remove(q)


class BenchmarkExecutor:
    """Orchestrates benchmark runs in background threads with live SSE events."""

    def __init__(self, repo_root: Path | None = None, storage: RunStorage | None = None):
        self.repo_root = (repo_root or discover_repo_root()).resolve()
        self.storage = storage or RunStorage()
        self._lock = threading.RLock()
        self._active_runs: dict[str, BenchmarkRun] = {}
        self._contexts: dict[str, _RunContext] = {}

    def get_run_context(self, run_id: str) -> _RunContext | None:
        with self._lock:
            return self._contexts.get(run_id)

    def start_run(
        self,
        *,
        models: list[ModelPassport],
        test_ids: list[str],
        mode: RunMode = "fast",
        device: str = "cpu",
        timeout_sec: int = 120,
        env: EnvironmentProfile | None = None,
        entries: list[TestEntry] | None = None,
        auto_upload: bool = False,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        run_id: str | None = None,
    ) -> str:
        """Start a benchmark run asynchronously and return its unique ``run_id``."""
        catalog = list(entries) if entries is not None else load_catalog(self.repo_root)
        entries_by_id = {e.id: e for e in catalog}

        unknown = [tid for tid in test_ids if tid not in entries_by_id]
        if unknown:
            raise ValueError(f"Unknown test_id(s): {unknown}")

        selected_ids = list(dict.fromkeys(test_ids))
        if not selected_ids:
            raise ValueError("test_ids must not be empty")

        if run_id is not None:
            rid = validate_safe_id(run_id, "run_id")
            if self.storage.run_exists(rid) or rid in self._active_runs:
                raise FileExistsError(f"run_id already exists: {rid}")
        else:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            rid = f"run-{stamp}-{uuid.uuid4().hex[:8]}"

        env_profile = env or probe_environment(repo_root=self.repo_root)
        decisions: dict[str, MatchDecision] = match_tests(catalog, models, env_profile)

        run = BenchmarkRun(
            run_id=rid,
            created_at=_now_iso(),
            status="running",
            mode=mode,
            device=device,
            repo_commit=env_profile.repo_commit,
            repo_version=env_profile.repo_version,
            environment=env_profile,
            models=list(models),
            selected_test_ids=selected_ids,
            match_decisions={tid: decisions[tid] for tid in selected_ids if tid in decisions},
            results=[],
            summary={},
        )
        ctx = _RunContext()

        with self._lock:
            self._active_runs[rid] = run
            self._contexts[rid] = ctx
            self.storage.save_run(run)

        def _emit(ev_type: str, payload: dict[str, Any]) -> None:
            ctx.emit(ev_type, payload)
            if on_event is not None:
                try:
                    on_event({"event": ev_type, "data": payload})
                except Exception:
                    pass

        thread = threading.Thread(
            target=self._execute_worker,
            args=(run, entries_by_id, decisions, timeout_sec, auto_upload, ctx, _emit),
            daemon=True,
            name=f"cge-bench-{rid}",
        )
        thread.start()
        return rid

    def _execute_worker(
        self,
        run: BenchmarkRun,
        entries_by_id: dict[str, TestEntry],
        decisions: dict[str, MatchDecision],
        timeout_sec: int,
        auto_upload: bool,
        ctx: _RunContext,
        emit: Callable[[str, dict[str, Any]], None],
    ) -> None:
        emit("run_started", {"run_id": run.run_id, "status": "running", "total": len(run.selected_test_ids)})
        try:
            total = len(run.selected_test_ids)
            for idx, tid in enumerate(run.selected_test_ids, start=1):
                if ctx.cancel_event.is_set():
                    run.status = "cancelled"
                    break
                entry = entries_by_id[tid]
                decision = decisions.get(tid)
                art_dir = self.storage.get_artifact_path(run.run_id, tid, ensure=True)
                emit("test_started", {"run_id": run.run_id, "test_id": tid, "index": idx, "total": total})

                def _log_line(msg: str) -> None:
                    emit("log", {"run_id": run.run_id, "test_id": tid, "line": msg})

                if entry.is_stub:
                    res = make_stub_result(run.run_id, entry, art_dir)
                elif decision is not None and decision.execution_mode == "black_box_skipped":
                    res = make_skipped_result(
                        run.run_id,
                        entry,
                        ExecutionStatus.SKIPPED_INCOMPATIBLE,
                        "black_box_skipped",
                        decision.reason_en,
                        art_dir,
                        model_id=run.models[0].model_id if run.models else None,
                    )
                elif (
                    decision is not None
                    and decision.execution_mode in ("hf_adapted_single", "hf_adapted_pair")
                    and run.models
                ):
                    hf_models = [m for m in run.models if not m.black_box_only and m.local_path]
                    if hf_models:
                        chosen = hf_models[:2] if decision.execution_mode == "hf_adapted_pair" else hf_models[:1]
                        res = run_hf_adapted_entry(
                            run_id=run.run_id,
                            entry=entry,
                            models=chosen,
                            artifact_dir=art_dir,
                            execution_mode=decision.execution_mode,
                            mode=run.mode,
                            device=run.device,
                            on_log=_log_line,
                        )
                    else:
                        res = make_skipped_result(
                            run.run_id,
                            entry,
                            ExecutionStatus.SKIPPED_INCOMPATIBLE,
                            "incompatible",
                            "No local HuggingFace white-box model available for HF adapter.",
                            art_dir,
                        )
                elif entry.execution_tier in ("GUPPY_MORB_ONLY", "MORB_V1_RT_ONLY") and not (
                    run.environment.has_guppylm or run.environment.has_morblm_bundle
                ):
                    res = make_skipped_result(
                        run.run_id,
                        entry,
                        ExecutionStatus.SKIPPED_MISSING_ASSET,
                        decision.execution_mode if decision else "incompatible",
                        decision.reason_en if decision else "Requires GuppyLM or MorbLM local bundle.",
                        art_dir,
                        model_id=run.models[0].model_id if run.models else None,
                    )
                else:
                    exec_mode = decision.execution_mode if decision else ("pytest" if entry.category == "pytest_suite" else "native")
                    chosen_model = run.models[0] if run.models else None
                    res = run_subprocess_entry(
                        run_id=run.run_id,
                        entry=entry,
                        repo_root=self.repo_root,
                        artifact_dir=art_dir,
                        execution_mode=exec_mode,
                        mode=run.mode,
                        device=run.device,
                        timeout_sec=min(timeout_sec, max(1, entry.default_timeout_sec)) if timeout_sec > 0 else entry.default_timeout_sec,
                        cancel_event=ctx.cancel_event,
                        on_log=_log_line,
                        model=chosen_model,
                    )

                with self._lock:
                    run.results.append(res)
                    run.summary = _build_summary(run.results, entries_by_id)
                    self.storage.save_run(run)

                emit(
                    "test_completed",
                    {
                        "run_id": run.run_id,
                        "test_id": tid,
                        "index": idx,
                        "total": total,
                        "execution_status": res.execution_status.value,
                        "scientific_verdict": res.scientific_verdict.value,
                        "latency_sec": res.latency_sec,
                    },
                )
                if ctx.cancel_event.is_set() or res.execution_status == ExecutionStatus.CANCELLED:
                    run.status = "cancelled"
                    break

            if run.status != "cancelled":
                run.status = "completed"
            run.finished_at = _now_iso()
            run.summary = _build_summary(run.results, entries_by_id)

            # Generate bilingual full analysis automatically (if reporting module exists)
            try:
                from cge_bench.reporting.analyzer import generate_analysis  # noqa: PLC0415

                run.analysis_uk = generate_analysis(run, lang="uk")
                run.analysis_en = generate_analysis(run, lang="en")
            except Exception as exc:
                emit("log", {"run_id": run.run_id, "line": f"analysis skipped: {type(exc).__name__}: {exc}"})

            with self._lock:
                self.storage.save_run(run)
                run.manifest_sha256 = self.storage.compute_manifest(run.run_id)
                self.storage.save_run(run)

            if auto_upload and run.status == "completed":
                try:
                    from cge_bench.reporting.github_upload import check_github_owner, upload_run_to_github  # noqa: PLC0415

                    status = check_github_owner()
                    if status.is_owner:
                        run.github_upload = upload_run_to_github(run, branch=status.target_branch, dry_run=False)
                    else:
                        run.github_upload = {
                            "status": "locked",
                            "uploaded": False,
                            "skipped": True,
                            "reason": "owner_gate_locked",
                        }
                    with self._lock:
                        self.storage.save_run(run)
                except Exception as exc:
                    run.github_upload = {"uploaded": False, "error": f"{type(exc).__name__}: {exc}"}
                    with self._lock:
                        self.storage.save_run(run)

            ev_name = "run_cancelled" if run.status == "cancelled" else "run_completed"
            emit(ev_name, {"run_id": run.run_id, "status": run.status, "summary": run.summary})
        except Exception as exc:
            run.status = "failed"
            run.finished_at = _now_iso()
            run.summary = {"error": f"{type(exc).__name__}: {exc}"}
            with self._lock:
                try:
                    self.storage.save_run(run)
                except Exception:
                    pass
            emit("run_failed", {"run_id": run.run_id, "status": "failed", "error": run.summary["error"]})
        finally:
            ctx.finish()

    def cancel_run(self, run_id: str) -> bool:
        with self._lock:
            ctx = self._contexts.get(run_id)
            if ctx is not None:
                ctx.cancel_event.set()
                return True
            return self.storage.run_exists(run_id)

    def get_run_state(self, run_id: str) -> BenchmarkRun | None:
        with self._lock:
            if run_id in self._active_runs:
                return self._active_runs[run_id].model_copy(deep=True)
        return self.storage.load_run(run_id)

    def list_runs(self) -> list[BenchmarkRun]:
        return self.storage.list_runs()
