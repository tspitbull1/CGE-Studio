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
    run_black_box_api_entry,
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
_BAD_PROBE_STATUSES = frozenset({"error", "unreachable"})


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _unique_by_id(models: list[ModelPassport]) -> list[ModelPassport]:
    seen: set[str] = set()
    out: list[ModelPassport] = []
    for m in models:
        if m.model_id not in seen:
            seen.add(m.model_id)
            out.append(m)
    return out


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_hf_direct_fallback_error(res: TestRunResult, model: ModelPassport) -> bool:
    """Return True when an hf_direct script failed due to hardcoded Qwen/Guppy/offline/tokenizer mismatch."""
    if res.execution_status not in (ExecutionStatus.ERROR, ExecutionStatus.FAILED):
        return False
    text = f"{res.stderr_tail}\n{res.stdout_tail}".lower()
    always_markers = (
        "qwen2.5-0.5b-instruct",
        "guppy",
        "localentrynotfounderror",
        "couldn't connect",
        "offline mode",
        "cannot find the requested files in the local cache",
    )
    if any(tok in text for tok in always_markers):
        return True
    model_desc = f"{model.display_name} {model.source_uri} {model.local_path or ''}".lower()
    is_non_qwen = "qwen" not in model_desc
    if is_non_qwen and any(
        tok in text
        for tok in (
            "list index out of range",
            "can't load tokenizer",
            "does not appear to have a file named tokenizer",
            "tokenizer",
        )
    ):
        return True
    return False


def _short_err_line(res: TestRunResult) -> str:
    lines = [ln.strip() for ln in (res.stderr_tail or res.stdout_tail or "").splitlines() if ln.strip()]
    return (lines[-1] if lines else f"exit_code={res.exit_code}")[:240]


def _build_summary(results: list[TestRunResult], entries_by_id: dict[str, TestEntry]) -> dict[str, Any]:
    exec_counts = Counter(r.execution_status.value for r in results)
    sci_counts = Counter(r.scientific_verdict.value for r in results)

    by_family: dict[str, dict[str, int]] = {}
    by_model: dict[str, dict[str, Any]] = {}
    model_latencies: dict[str, list[float]] = {}
    model_tps: dict[str, list[float]] = {}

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

        raw_keys = list(r.compared_model_ids) if r.compared_model_ids else ([r.model_id] if r.model_id else ["no_llm"])
        model_keys = list(dict.fromkeys(raw_keys))
        per_model_metrics = r.metrics.get("per_model") if isinstance(r.metrics.get("per_model"), dict) else {}

        for mid in model_keys:
            mb = by_model.setdefault(
                mid,
                {
                    "total": 0,
                    "passed": 0,
                    "positive": 0,
                    "negative": 0,
                    "avg_latency_sec": 0.0,
                    "avg_throughput_tok_s": None,
                },
            )
            mb["total"] += 1
            if r.execution_status == ExecutionStatus.PASSED:
                mb["passed"] += 1
            if r.scientific_verdict in POSITIVE_VERDICTS:
                mb["positive"] += 1
            if r.scientific_verdict in NEGATIVE_VERDICTS:
                mb["negative"] += 1

            pm = per_model_metrics.get(mid) if isinstance(per_model_metrics, dict) else None
            if isinstance(pm, dict):
                if _is_num(pm.get("latency_sec")):
                    lat_val = float(pm["latency_sec"])
                elif _is_num(pm.get("load_sec")) and _is_num(pm.get("forward_sec")):
                    lat_val = float(pm["load_sec"]) + float(pm["forward_sec"])
                else:
                    lat_val = float(r.latency_sec)
                model_latencies.setdefault(mid, []).append(lat_val)
                if _is_num(pm.get("throughput_tok_s")):
                    model_tps.setdefault(mid, []).append(float(pm["throughput_tok_s"]))
            else:
                model_latencies.setdefault(mid, []).append(float(r.latency_sec))
                if (
                    r.model_id == mid
                    and not r.compared_model_ids
                    and _is_num(r.metrics.get("throughput_tok_s"))
                ):
                    model_tps.setdefault(mid, []).append(float(r.metrics["throughput_tok_s"]))

    for mid, mb in by_model.items():
        lats = model_latencies.get(mid) or []
        mb["avg_latency_sec"] = round(sum(lats) / len(lats), 4) if lats else 0.0
        tps_vals = model_tps.get(mid) or []
        mb["avg_throughput_tok_s"] = round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else None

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
            cancelled = False
            for idx, tid in enumerate(run.selected_test_ids, start=1):
                if ctx.cancel_event.is_set():
                    cancelled = True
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
                    bb_models = _unique_by_id([m for m in run.models if m.black_box_only])
                    res = make_skipped_result(
                        run.run_id,
                        entry,
                        ExecutionStatus.SKIPPED_INCOMPATIBLE,
                        "black_box_skipped",
                        decision.reason_en,
                        art_dir,
                        model_id=bb_models[0].model_id if len(bb_models) == 1 else None,
                    )
                    if len(bb_models) > 1:
                        res.compared_model_ids = [m.model_id for m in bb_models]
                elif (
                    decision is not None
                    and decision.execution_mode in ("hf_adapted_single", "hf_adapted_pair")
                    and run.models
                ):
                    hf_models = _unique_by_id(
                        [
                            m
                            for m in run.models
                            if not m.black_box_only
                            and m.local_path
                            and m.probe_status not in _BAD_PROBE_STATUSES
                        ]
                    )
                    if hf_models:
                        chosen = hf_models[:4]
                        res = run_hf_adapted_entry(
                            run_id=run.run_id,
                            entry=entry,
                            models=chosen,
                            artifact_dir=art_dir,
                            execution_mode=decision.execution_mode,
                            mode=run.mode,
                            device=run.device,
                            cancel_event=ctx.cancel_event,
                            on_log=_log_line,
                        )
                    elif decision.reason_code == "OK_TEXT_GEN_API":
                        api_models = _unique_by_id(
                            [
                                m
                                for m in run.models
                                if m.black_box_only
                                and m.probe_status not in _BAD_PROBE_STATUSES
                            ]
                        )[:4]
                        if api_models:
                            eff_timeout = (
                                min(timeout_sec, max(1, entry.default_timeout_sec))
                                if timeout_sec > 0
                                else entry.default_timeout_sec
                            )
                            res = run_black_box_api_entry(
                                run_id=run.run_id,
                                entry=entry,
                                models=api_models,
                                artifact_dir=art_dir,
                                execution_mode=decision.execution_mode,
                                mode=run.mode,
                                timeout_sec=eff_timeout,
                                cancel_event=ctx.cancel_event,
                                on_log=_log_line,
                            )
                        else:
                            res = make_skipped_result(
                                run.run_id,
                                entry,
                                ExecutionStatus.SKIPPED_INCOMPATIBLE,
                                "incompatible",
                                "No reachable black-box API model available for text-generation probe.",
                                art_dir,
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
                        model_id=None,
                    )
                else:
                    exec_mode = decision.execution_mode if decision else ("pytest" if entry.category == "pytest_suite" else "native")
                    is_model_agnostic = (
                        exec_mode in ("native", "pytest")
                        or entry.category == "pytest_suite"
                        or entry.execution_tier in ("NO_LLM", "PYTEST_PORTABLE")
                        or (entry.execution_tier == "EXTRA_EVAL" and entry.model_bucket == "NO_LLM")
                    )
                    hf_models: list[ModelPassport] = []
                    if is_model_agnostic:
                        chosen_model = None
                    elif exec_mode == "hf_direct":
                        hf_models = _unique_by_id(
                            [
                                m
                                for m in run.models
                                if not m.black_box_only
                                and m.local_path
                                and m.probe_status not in _BAD_PROBE_STATUSES
                            ]
                        )
                        chosen_model = hf_models[0] if hf_models else None
                    else:
                        guppy_models = _unique_by_id(
                            [
                                m
                                for m in run.models
                                if m.is_guppy_or_morb
                                and m.probe_status not in _BAD_PROBE_STATUSES
                            ]
                        )
                        chosen_model = guppy_models[0] if guppy_models else None

                    eff_timeout = (
                        min(timeout_sec, max(1, entry.default_timeout_sec))
                        if timeout_sec > 0
                        else entry.default_timeout_sec
                    )
                    res = run_subprocess_entry(
                        run_id=run.run_id,
                        entry=entry,
                        repo_root=self.repo_root,
                        artifact_dir=art_dir,
                        execution_mode=exec_mode,
                        mode=run.mode,
                        device=run.device,
                        timeout_sec=eff_timeout,
                        cancel_event=ctx.cancel_event,
                        on_log=_log_line,
                        model=chosen_model,
                        has_guppylm=run.environment.has_guppylm,
                    )
                    if (
                        exec_mode == "hf_direct"
                        and hf_models
                        and not ctx.cancel_event.is_set()
                        and _is_hf_direct_fallback_error(res, hf_models[0])
                    ):
                        err_summary = _short_err_line(res)
                        _log_line(
                            f"[{entry.id}] hf_direct failed ({err_summary}); "
                            "falling back honestly to UniversalModelAdapter (HF_ADAPTED_NON_CANONICAL)"
                        )
                        res = run_hf_adapted_entry(
                            run_id=run.run_id,
                            entry=entry,
                            models=hf_models[:4],
                            artifact_dir=art_dir,
                            execution_mode="hf_adapted_pair" if len(hf_models) >= 2 else "hf_adapted_single",
                            mode=run.mode,
                            device=run.device,
                            cancel_event=ctx.cancel_event,
                            on_log=_log_line,
                            fallback_from="hf_direct",
                            hf_direct_error=err_summary,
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
                    cancelled = True
                    break

            final_status = "cancelled" if (cancelled or ctx.cancel_event.is_set()) else "completed"
            finished_at = _now_iso()
            summary = _build_summary(run.results, entries_by_id)
            snapshot_run = run.model_copy(
                update={
                    "status": final_status,
                    "finished_at": finished_at,
                    "summary": summary,
                },
                deep=True,
            )

            # Generate bilingual full analysis automatically (if reporting module exists)
            analysis_uk: dict[str, Any] | None = None
            analysis_en: dict[str, Any] | None = None
            try:
                from cge_bench.reporting.analyzer import generate_analysis  # noqa: PLC0415

                analysis_uk = generate_analysis(snapshot_run, lang="uk")
                analysis_en = generate_analysis(snapshot_run, lang="en")
                snapshot_run.analysis_uk = analysis_uk
                snapshot_run.analysis_en = analysis_en
            except Exception as exc:
                emit("log", {"run_id": run.run_id, "line": f"analysis skipped: {type(exc).__name__}: {exc}"})

            # Re-check cancellation before starting any optional upload so manifest & status stay consistent.
            if ctx.cancel_event.is_set() and final_status != "cancelled":
                final_status = "cancelled"
                snapshot_run.status = "cancelled"

            manifest_sha = self.storage.compute_manifest_for_run(snapshot_run)
            snapshot_run.manifest_sha256 = manifest_sha

            github_upload: dict[str, Any] | None = None
            if auto_upload and final_status == "completed":
                try:
                    from cge_bench.reporting.github_upload import check_github_owner, upload_run_to_github  # noqa: PLC0415

                    status = check_github_owner()
                    if status.is_owner:
                        github_upload = upload_run_to_github(snapshot_run, branch=status.target_branch, dry_run=False)
                    else:
                        github_upload = {
                            "status": "locked",
                            "uploaded": False,
                            "skipped": True,
                            "reason": "owner_gate_locked",
                        }
                except Exception as exc:
                    github_upload = {"uploaded": False, "error": f"{type(exc).__name__}: {exc}"}

            with self._lock:
                run.summary = summary
                run.finished_at = finished_at
                run.analysis_uk = analysis_uk
                run.analysis_en = analysis_en
                run.manifest_sha256 = manifest_sha
                if github_upload is not None:
                    run.github_upload = github_upload
                run.status = final_status
                self.storage.save_run(run)

            ev_name = "run_cancelled" if final_status == "cancelled" else "run_completed"
            emit(ev_name, {"run_id": run.run_id, "status": final_status, "summary": summary})
        except Exception as exc:
            with self._lock:
                run.status = "failed"
                run.finished_at = _now_iso()
                run.summary = {"error": f"{type(exc).__name__}: {exc}"}
                try:
                    self.storage.save_run(run)
                except Exception:
                    pass
            emit("run_failed", {"run_id": run.run_id, "status": "failed", "error": run.summary["error"]})
        finally:
            ctx.finish()

    def is_active(self, run_id: str) -> bool:
        with self._lock:
            ctx = self._contexts.get(run_id)
            run = self._active_runs.get(run_id)
            return ctx is not None and not ctx.done and run is not None and run.status == "running"

    def run_exists(self, run_id: str) -> bool:
        with self._lock:
            if run_id in self._active_runs:
                return True
        return self.storage.run_exists(run_id)

    def cancel_run(self, run_id: str) -> bool:
        with self._lock:
            ctx = self._contexts.get(run_id)
            run = self._active_runs.get(run_id)
            if ctx is not None and not ctx.done and run is not None and run.status == "running":
                ctx.cancel_event.set()
                return True
            return False

    def get_run_state(self, run_id: str) -> BenchmarkRun | None:
        with self._lock:
            if run_id in self._active_runs:
                return self._active_runs[run_id].model_copy(deep=True)
        return self.storage.load_run(run_id)

    def list_runs(self) -> list[BenchmarkRun]:
        return self.storage.list_runs()
