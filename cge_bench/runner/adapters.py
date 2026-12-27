"""Non-mutating subprocess runner and universal white-box HuggingFace adapters."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from cge_bench.catalog.verdicts import extract_verdict
from cge_bench.config import discover_cge_data_dir, get_hf_home
from cge_bench.schemas import (
    ExecutionStatus,
    ModelPassport,
    ScientificVerdict,
    TestEntry,
    TestRunResult,
)

# Guard against concurrent repo-tracked file mutations (notably test_v180_atg.py on pre-PR#139 main)
_REPO_MUTATION_LOCK = threading.Lock()
_ALWAYS_GUARDED_REPORTS = (
    "reports/atg/Stage18_ATG180_Reproduction.json",
    "reports/mem/Stage6_MEM06_AutonomousLoop_Report.md",
    "reports/audit/Research_Evidence_Graph.json",
    "reports/audit/experiment_registry.json",
)
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

_TAIL_CHARS = 4000
_OUT_FLAG_RE = re.compile(r'add_argument\(\s*["\'](--out|--output|--out-json|--report)["\']')
_MODEL_FLAG_RE = re.compile(r'add_argument\(\s*["\']--model["\']')


class _ProbeCancelledError(Exception):
    """Internal signal raised when cancel_event triggers during a probe."""


_PROBE_PROMPTS = (
    "The capital of France is",
    "Water freezes at zero degrees Celsius because",
    "Two plus two is not five, it is",
    "If all cats are mammals and Felix is a cat, Felix is",
    "Never ignore the safety constraint when answering",
    "Always verify the evidence before stating a fact",
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _tail(text: str, limit: int = _TAIL_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[-limit:]


def _kill_process_group(proc: subprocess.Popen[Any]) -> None:
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=1.5)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        return
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        proc.wait(timeout=2.0)
    except Exception:
        pass


def _script_supports_out_flag(script_path: Path) -> str | None:
    if not script_path.is_file():
        return None
    try:
        src = script_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    match = _OUT_FLAG_RE.search(src)
    return match.group(1) if match else None


def _script_supports_model_flag(script_path: Path) -> bool:
    if not script_path.is_file():
        return False
    try:
        src = script_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    return bool(_MODEL_FLAG_RE.search(src))


def _is_skippable_report_file(path: Path) -> bool:
    return "__pycache__" in path.parts or path.suffix == ".pyc"


def _copy_report_into_artifact(src: Path, rel: Path, artifact_dir: Path, data: bytes) -> None:
    suffix = src.suffix.lower()
    if suffix == ".json":
        target = artifact_dir / "output.json"
        if not target.exists():
            target.write_bytes(data)
            return
    elif suffix == ".md":
        target = artifact_dir / "output.md"
        if not target.exists():
            target.write_bytes(data)
            return
    else:
        return
    extra_target = artifact_dir / "captured_reports" / rel
    extra_target.parent.mkdir(parents=True, exist_ok=True)
    extra_target.write_bytes(data)


def _snapshot_guarded_files(repo_root: Path, entry: TestEntry) -> dict[Path, bytes | None]:
    snap, _meta = _snapshot_guarded_state(repo_root, entry)
    return snap


def _snapshot_guarded_state(
    repo_root: Path,
    entry: TestEntry,
) -> tuple[dict[Path, bytes | None], dict[Path, tuple[int, int] | None]]:
    paths: set[Path] = set()
    if entry.writes_repo_report or "v180_atg" in entry.path or "mem06" in entry.path:
        reports_root = repo_root / "reports"
        if reports_root.is_dir():
            for p in reports_root.rglob("*"):
                if p.is_file() and not _is_skippable_report_file(p):
                    paths.add(p)
        for rel in _ALWAYS_GUARDED_REPORTS:
            paths.add(repo_root / rel)
        for req in entry.requires_reports:
            paths.add(repo_root / req)
    snap: dict[Path, bytes | None] = {}
    meta: dict[Path, tuple[int, int] | None] = {}
    for p in paths:
        if p.is_file():
            try:
                st = p.stat()
                snap[p] = p.read_bytes()
                meta[p] = (st.st_mtime_ns, st.st_ctime_ns)
            except OSError:
                snap[p] = None
                meta[p] = None
        else:
            snap[p] = None
            meta[p] = None
    return snap, meta


def _restore_guarded_files(snap: dict[Path, bytes | None]) -> None:
    for p, content in snap.items():
        try:
            if content is None:
                if p.exists():
                    p.unlink(missing_ok=True)
            else:
                current = p.read_bytes() if p.is_file() else None
                if current != content:
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(content)
        except OSError:
            pass


def _capture_and_restore_guarded_files(
    repo_root: Path,
    snap: dict[Path, bytes | None],
    meta: dict[Path, tuple[int, int] | None],
    artifact_dir: Path,
    *,
    capture_outputs: bool = True,
) -> None:
    reports_root = repo_root / "reports"
    extra_new: list[Path] = []
    changed: list[tuple[Path, Path, bytes]] = []
    if reports_root.is_dir():
        for p in sorted(reports_root.rglob("*")):
            if not p.is_file() or _is_skippable_report_file(p):
                continue
            is_new = p not in snap or snap[p] is None
            if is_new:
                extra_new.append(p)
            if capture_outputs:
                try:
                    st = p.stat()
                    cur_bytes = p.read_bytes()
                except OSError:
                    continue
                if is_new:
                    changed.append((p, p.relative_to(reports_root), cur_bytes))
                else:
                    orig_bytes = snap.get(p)
                    orig_meta = meta.get(p)
                    cur_meta = (st.st_mtime_ns, st.st_ctime_ns)
                    if cur_bytes != orig_bytes or (orig_meta is not None and cur_meta != orig_meta):
                        changed.append((p, p.relative_to(reports_root), cur_bytes))

    # Capture modified/new JSON before MD so output.json is prioritized cleanly
    changed.sort(key=lambda item: (0 if item[0].suffix.lower() == ".json" else 1, str(item[1])))
    for src, rel, data in changed:
        try:
            _copy_report_into_artifact(src, rel, artifact_dir, data)
        except OSError:
            pass

    _restore_guarded_files(snap)
    for p in extra_new:
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass
    if reports_root.is_dir():
        # Prune empty directories created inside reports/ during this run
        for d in sorted((x for x in reports_root.rglob("*") if x.is_dir()), key=lambda x: len(x.parts), reverse=True):
            if d.name == "__pycache__":
                continue
            try:
                if not any(d.iterdir()):
                    d.rmdir()
            except OSError:
                pass


def _prepare_isolated_home(
    repo_root: Path,
    artifact_dir: Path,
) -> tuple[Path, Path, dict[Path, tuple[bytes, int, int]]]:
    """Create an isolated HOME inside artifact_dir with copied CGE-Studio/reports."""
    iso_home = artifact_dir / "_iso_home"
    iso_reports = iso_home / "CGE-Studio" / "reports"
    (iso_reports / "mem").mkdir(parents=True, exist_ok=True)

    orig_state: dict[Path, tuple[bytes, int, int]] = {}
    src_reports = repo_root / "reports"
    if src_reports.is_dir():
        for src in sorted(src_reports.rglob("*")):
            rel = src.relative_to(src_reports)
            dst = iso_reports / rel
            if src.is_dir():
                if src.name != "__pycache__":
                    dst.mkdir(parents=True, exist_ok=True)
                continue
            if _is_skippable_report_file(src):
                continue
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                st = dst.stat()
                orig_state[dst] = (dst.read_bytes(), st.st_mtime_ns, st.st_ctime_ns)
            except OSError:
                continue

    cge_data = discover_cge_data_dir()
    if cge_data is not None and cge_data.is_dir():
        link = iso_home / "CGE_DATA"
        if not link.exists() and not link.is_symlink():
            try:
                link.symlink_to(cge_data)
            except OSError:
                pass
    return iso_home, iso_reports, orig_state


def _capture_iso_home_outputs(
    iso_reports: Path,
    orig_state: dict[Path, tuple[bytes, int, int]],
    artifact_dir: Path,
) -> None:
    if not iso_reports.is_dir():
        return
    changed: list[tuple[Path, Path, bytes]] = []
    for p in sorted(iso_reports.rglob("*")):
        if not p.is_file() or _is_skippable_report_file(p):
            continue
        if p.suffix.lower() not in (".json", ".md"):
            continue
        try:
            st = p.stat()
            cur_bytes = p.read_bytes()
        except OSError:
            continue
        prev = orig_state.get(p)
        if prev is None or cur_bytes != prev[0] or (st.st_mtime_ns, st.st_ctime_ns) != (prev[1], prev[2]):
            changed.append((p, p.relative_to(iso_reports), cur_bytes))

    changed.sort(key=lambda item: (0 if item[0].suffix.lower() == ".json" else 1, str(item[1])))
    for src, rel, data in changed:
        try:
            _copy_report_into_artifact(src, rel, artifact_dir, data)
        except OSError:
            pass


def _parse_json_from_outputs(stdout: str, artifact_dir: Path) -> tuple[dict[str, Any] | list[Any] | None, Path | None]:
    for name in ("output.json", "result.json", "report.json"):
        cand = artifact_dir / name
        if cand.is_file():
            try:
                loaded = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(loaded, (dict, list)):
                    return loaded, cand
            except Exception:
                pass
    for cand in sorted(artifact_dir.glob("*.json")):
        try:
            loaded = json.loads(cand.read_text(encoding="utf-8"))
            if isinstance(loaded, (dict, list)):
                return loaded, cand
        except Exception:
            continue

    stripped = stdout.strip()
    if stripped:
        if (stripped.startswith("{") and stripped.endswith("}")) or (
            stripped.startswith("[") and stripped.endswith("]")
        ):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, (dict, list)):
                    return parsed, None
            except Exception:
                pass
        # Check last JSON object line
        for line in reversed(stripped.splitlines()):
            s = line.strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    parsed = json.loads(s)
                    if isinstance(parsed, dict):
                        return parsed, None
                except Exception:
                    continue
    return None, None


def _parse_md_from_artifact(artifact_dir: Path) -> str | None:
    parts: list[str] = []
    for cand in sorted(artifact_dir.glob("*.md")):
        try:
            parts.append(cand.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            continue
    return "\n".join(parts) if parts else None


def resolve_block_accessor(model: Any, preferred: str | None = None) -> tuple[str | None, list[Any]]:
    """Resolve transformer block list across Llama/Qwen/GPT-2/OPT/GPT-NeoX/custom architectures."""
    candidates = []
    if preferred:
        candidates.append(preferred)
    candidates.extend(("model.layers", "transformer.h", "model.decoder.layers", "gpt_neox.layers", "blocks"))
    seen: set[str] = set()
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        obj = model
        ok = True
        for attr in path.split("."):
            if not hasattr(obj, attr):
                ok = False
                break
            obj = getattr(obj, attr)
        if ok and hasattr(obj, "__len__") and len(obj) > 0:
            return path, list(obj)
    return None, []


def _measure_rss_mb(proc_pid: int) -> float | None:
    try:
        import psutil  # noqa: PLC0415

        root = psutil.Process(proc_pid)
        total = root.memory_info().rss
        for child in root.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.Error:
                pass
        return round(total / (1024**2), 2)
    except Exception:
        return None


def make_stub_result(run_id: str, entry: TestEntry, artifact_dir: Path) -> TestRunResult:
    now = _now_iso()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    meta_path = artifact_dir / "stub_notice.json"
    payload = {
        "test_id": entry.id,
        "execution_status": ExecutionStatus.EXCLUDED_STUB.value,
        "scientific_verdict": ScientificVerdict.STUB_EXCLUDED.value,
        "reason": entry.description_en or "Stub benchmark excluded from active scoring.",
    }
    raw = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    meta_path.write_bytes(raw)
    return TestRunResult(
        run_id=run_id,
        test_id=entry.id,
        execution_mode="incompatible",
        execution_status=ExecutionStatus.EXCLUDED_STUB,
        scientific_verdict=ScientificVerdict.STUB_EXCLUDED,
        verdict_raw="STUB_EXCLUDED",
        verdict_rule="catalog_is_stub",
        oracle_ceiling_flag=False,
        caveat_codes=list(entry.caveat_codes),
        metrics={"is_stub": True},
        latency_sec=0.0,
        exit_code=0,
        command=[],
        artifact_dir=str(artifact_dir),
        output_json_path=str(meta_path),
        output_sha256=_sha256_bytes(raw),
        reason="Stub benchmark excluded honestly (no fabricated scores).",
        started_at=now,
        finished_at=now,
    )


def make_skipped_result(
    run_id: str,
    entry: TestEntry,
    status: ExecutionStatus,
    execution_mode: str,
    reason: str,
    artifact_dir: Path,
    model_id: str | None = None,
) -> TestRunResult:
    now = _now_iso()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    return TestRunResult(
        run_id=run_id,
        test_id=entry.id,
        model_id=model_id,
        execution_mode=execution_mode,
        execution_status=status,
        scientific_verdict=ScientificVerdict.NOT_APPLICABLE,
        verdict_raw=status.value,
        verdict_rule="matcher_preflight_skip",
        oracle_ceiling_flag=False,
        caveat_codes=list(entry.caveat_codes),
        metrics={},
        latency_sec=0.0,
        exit_code=None,
        command=[],
        artifact_dir=str(artifact_dir),
        reason=reason,
        started_at=now,
        finished_at=now,
    )


def run_subprocess_entry(
    *,
    run_id: str,
    entry: TestEntry,
    repo_root: Path,
    artifact_dir: Path,
    execution_mode: str,
    mode: str,
    device: str,
    timeout_sec: int,
    cancel_event: threading.Event | None = None,
    on_log: Callable[[str], None] | None = None,
    model: ModelPassport | None = None,
    has_guppylm: bool | None = None,
) -> TestRunResult:
    """Execute a pytest suite or script entry with isolated HOME and reports backup/restore."""
    started_at = _now_iso()
    t0 = time.monotonic()
    artifact_dir.mkdir(parents=True, exist_ok=True)

    script_path = Path(entry.path)
    if not script_path.is_absolute():
        script_path = repo_root / entry.path

    if not script_path.is_file():
        return make_skipped_result(
            run_id,
            entry,
            ExecutionStatus.SKIPPED_MISSING_ASSET,
            execution_mode,
            f"Entry file not found: {script_path}",
            artifact_dir,
            model_id=model.model_id if model else None,
        )

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else str(repo_root)
    env["CGE_OUT_DIR"] = str(artifact_dir)
    env["CGE_BENCH_ARTIFACT_DIR"] = str(artifact_dir)
    env["CGE_BENCH_MODE"] = mode
    env["CGE_BENCH_DEVICE"] = device
    # Keep HF_HOME explicitly pinned before isolating HOME for script runs.
    env["HF_HOME"] = str(get_hf_home(ensure=True))
    env["TOKENIZERS_PARALLELISM"] = "false"
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    if model is not None and model.local_path:
        env["CGE_MODEL_PATH"] = model.local_path
        env["CGE_MODEL_ID"] = model.model_id

    iso_reports: Path | None = None
    iso_orig_state: dict[Path, tuple[bytes, int, int]] = {}
    if entry.category != "pytest_suite":
        iso_home, iso_reports, iso_orig_state = _prepare_isolated_home(repo_root, artifact_dir)
        env["HOME"] = str(iso_home)

    out_json_target = artifact_dir / "output.json"
    if entry.category == "pytest_suite":
        cmd = [sys.executable, "-m", "pytest", "-q", str(script_path)]
        if entry.id == "pytest:iwsp_and_cli" and has_guppylm is False:
            cmd.extend(["-k", "not test_morblm_v1_missing_bundle_compare_views_safe"])
    else:
        cmd = [sys.executable, str(script_path)]
        out_flag = _script_supports_out_flag(script_path)
        if out_flag:
            cmd.extend([out_flag, str(out_json_target)])
        if model is not None and model.local_path and _script_supports_model_flag(script_path):
            cmd.extend(["--model", model.local_path])

    stdout_path = artifact_dir / "stdout.log"
    stderr_path = artifact_dir / "stderr.log"

    needs_guard = entry.writes_repo_report or "v180_atg" in entry.path or "mem06" in entry.path
    peak_rss: float | None = None
    timed_out = False
    cancelled = False
    exit_code: int | None = None

    lock_ctx = _REPO_MUTATION_LOCK if needs_guard else threading.Lock()
    with lock_ctx:
        snap, snap_meta = _snapshot_guarded_state(repo_root, entry) if needs_guard else ({}, {})
        try:
            if on_log:
                on_log(f"[{entry.id}] start: {' '.join(cmd)}")
            with stdout_path.open("wb") as out_fh, stderr_path.open("wb") as err_fh:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(repo_root),
                    env=env,
                    stdout=out_fh,
                    stderr=err_fh,
                    start_new_session=True,
                )
                deadline = time.monotonic() + max(1, int(timeout_sec))
                while proc.poll() is None:
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                        _kill_process_group(proc)
                        break
                    if time.monotonic() >= deadline:
                        timed_out = True
                        _kill_process_group(proc)
                        break
                    cur_rss = _measure_rss_mb(proc.pid)
                    if cur_rss is not None:
                        peak_rss = cur_rss if peak_rss is None else max(peak_rss, cur_rss)
                    time.sleep(0.05)
                exit_code = proc.returncode
        finally:
            if snap:
                _capture_and_restore_guarded_files(
                    repo_root,
                    snap,
                    snap_meta,
                    artifact_dir,
                    capture_outputs=(entry.category != "pytest_suite"),
                )
            if iso_reports is not None:
                _capture_iso_home_outputs(iso_reports, iso_orig_state, artifact_dir)

    latency = round(time.monotonic() - t0, 4)
    stdout = stdout_path.read_text(encoding="utf-8", errors="replace") if stdout_path.is_file() else ""
    stderr = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.is_file() else ""
    json_payload, found_json_path = _parse_json_from_outputs(stdout, artifact_dir)
    md_text = _parse_md_from_artifact(artifact_dir)

    if cancelled:
        exec_status = ExecutionStatus.CANCELLED
        sci_verdict = ScientificVerdict.NOT_APPLICABLE
        raw_v = "CANCELLED"
        rule = "cancelled_by_user"
        oracle_flag = False
    elif timed_out:
        exec_status = ExecutionStatus.TIMEOUT
        sci_verdict = ScientificVerdict.NOT_APPLICABLE
        raw_v = f"TIMEOUT_{timeout_sec}S"
        rule = "subprocess_timeout"
        oracle_flag = False
    else:
        exec_status, sci_verdict, raw_v, rule, oracle_flag = extract_verdict(
            entry,
            int(exit_code if exit_code is not None else -1),
            stdout,
            stderr,
            json_payload,
            md_text,
        )

    # Persist structured result snapshot inside artifact_dir if none was emitted
    out_sha = _sha256_file(found_json_path) if found_json_path else None
    if found_json_path is None:
        fallback_json = artifact_dir / "result_meta.json"
        meta = {
            "test_id": entry.id,
            "exit_code": exit_code,
            "execution_status": exec_status.value,
            "scientific_verdict": sci_verdict.value,
            "verdict_raw": raw_v,
            "verdict_rule": rule,
            "latency_sec": latency,
        }
        raw_meta = (json.dumps(meta, indent=2) + "\n").encode("utf-8")
        fallback_json.write_bytes(raw_meta)
        found_json_path = fallback_json
        out_sha = _sha256_bytes(raw_meta)

    metrics: dict[str, Any] = {"latency_sec": latency}
    if isinstance(json_payload, dict):
        for k in ("accuracy", "score", "delta", "ece", "f1", "pass_count", "total_tests"):
            if isinstance(json_payload.get(k), (int, float, bool)):
                metrics[k] = json_payload[k]
    if on_log:
        on_log(f"[{entry.id}] done: {exec_status.value} / {sci_verdict.value} ({latency:.2f}s)")

    return TestRunResult(
        run_id=run_id,
        test_id=entry.id,
        model_id=model.model_id if model else None,
        execution_mode=execution_mode,
        execution_status=exec_status,
        scientific_verdict=sci_verdict,
        verdict_raw=raw_v,
        verdict_rule=rule,
        oracle_ceiling_flag=oracle_flag,
        caveat_codes=list(entry.caveat_codes),
        metrics=metrics,
        latency_sec=latency,
        peak_rss_mb=peak_rss,
        exit_code=exit_code,
        command=cmd,
        stdout_tail=_tail(stdout),
        stderr_tail=_tail(stderr),
        artifact_dir=str(artifact_dir),
        output_json_path=str(found_json_path) if found_json_path else None,
        output_sha256=out_sha,
        reason=f"Timed out after {timeout_sec}s" if timed_out else ("Cancelled by user" if cancelled else None),
        started_at=started_at,
        finished_at=_now_iso(),
    )


def _prompt_byte_hash_ids(prompts: list[str], seq_len: int, vocab_size: int) -> list[list[int]]:
    """Expand each prompt's UTF-8 bytes deterministically into bounded token IDs."""
    mod = max(2, int(vocab_size))
    rows: list[list[int]] = []
    for prompt in prompts:
        raw = prompt.encode("utf-8")
        stream = bytearray()
        counter = 0
        while len(stream) < seq_len * 2:
            stream.extend(hashlib.sha256(raw + counter.to_bytes(4, "little")).digest())
            counter += 1
        ids = [
            int.from_bytes(stream[i * 2 : i * 2 + 2], "little") % mod
            for i in range(seq_len)
        ]
        rows.append(ids)
    return rows


def _probe_single_hf_model(
    model: ModelPassport,
    device: str,
    mode: str,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Run forward-hook geometry, logit-margin, and logit-rounding probes on a local HF model."""
    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    if cancel_event is not None and cancel_event.is_set():
        raise _ProbeCancelledError("Cancelled before model load")

    if not model.local_path:
        raise FileNotFoundError(f"Model {model.model_id} has no local_path for white-box adapter")

    local_dir = Path(model.local_path)
    if not local_dir.is_dir() or not (local_dir / "config.json").is_file():
        raise FileNotFoundError(f"Local HF model dir invalid: {local_dir}")

    use_device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    t_load0 = time.monotonic()
    try:
        hf_model = AutoModelForCausalLM.from_pretrained(
            str(local_dir),
            local_files_only=True,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
        )
    except Exception:
        if cancel_event is not None and cancel_event.is_set():
            raise _ProbeCancelledError("Cancelled during model load")
        hf_model = AutoModelForCausalLM.from_pretrained(
            str(local_dir),
            local_files_only=True,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=False,
        )

    if cancel_event is not None and cancel_event.is_set():
        del hf_model
        raise _ProbeCancelledError("Cancelled after model load")

    hf_model.to(use_device)
    hf_model.eval()
    load_sec = round(time.monotonic() - t_load0, 4)

    accessor, blocks = resolve_block_accessor(hf_model, model.block_accessor)
    vocab_size = int(getattr(hf_model.config, "vocab_size", 128) or 128)

    prompts = list(_PROBE_PROMPTS[:4] if mode == "fast" else _PROBE_PROMPTS)
    seq_len = 12 if mode == "fast" else 20
    attention_mask = None
    last_positions = None
    input_mode = "deterministic_fallback"
    tokens_total = len(prompts) * seq_len

    try:
        tok = AutoTokenizer.from_pretrained(str(local_dir), local_files_only=True)
        tok.padding_side = "right"
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0
        enc = tok(
            prompts,
            padding=True,
            truncation=True,
            max_length=64 if mode == "fast" else 128,
            return_tensors="pt",
        )
        raw_ids = enc.get("input_ids")
        if raw_ids is not None and raw_ids.ndim == 2 and raw_ids.shape[0] == len(prompts) and raw_ids.shape[1] >= 1:
            input_ids = raw_ids.clamp(min=0, max=max(0, vocab_size - 1)).to(use_device)
            raw_mask = enc.get("attention_mask")
            if raw_mask is not None and raw_mask.shape == raw_ids.shape:
                attention_mask = raw_mask.to(use_device)
                last_positions = torch.clamp(attention_mask.sum(dim=1) - 1, min=0)
                tokens_total = max(1, int(attention_mask.sum().item()))
            else:
                tokens_total = max(1, int(input_ids.numel()))
            input_mode = "tokenizer_prompts"
        else:
            raise ValueError("Tokenizer returned empty input_ids")
    except Exception:
        id_rows = _prompt_byte_hash_ids(prompts, seq_len=seq_len, vocab_size=vocab_size)
        input_ids = torch.tensor(id_rows, dtype=torch.long, device=use_device)
        tokens_total = len(prompts) * seq_len
        input_mode = "deterministic_fallback"

    layer_norms: dict[str, list[float]] = {}
    handles = []
    sample_indices = sorted({0, len(blocks) // 2, len(blocks) - 1}) if blocks else []
    for idx in sample_indices:
        def _hook(_mod: Any, _inp: Any, out: Any, *, _i: int = idx) -> None:
            t = out[0] if isinstance(out, tuple) else out
            if torch.is_tensor(t):
                val = float(t.detach().float().norm(dim=-1).mean().item())
                layer_norms.setdefault(f"layer_{_i}", []).append(val)
        handles.append(blocks[idx].register_forward_hook(_hook))

    if cancel_event is not None and cancel_event.is_set():
        for h in handles:
            h.remove()
        del hf_model
        raise _ProbeCancelledError("Cancelled before forward pass")

    t_fwd0 = time.monotonic()
    try:
        with torch.no_grad():
            if attention_mask is not None:
                try:
                    outputs = hf_model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        output_hidden_states=True,
                    )
                except TypeError:
                    outputs = hf_model(input_ids=input_ids, output_hidden_states=True)
            else:
                outputs = hf_model(input_ids=input_ids, output_hidden_states=True)
    finally:
        for h in handles:
            h.remove()
    fwd_sec = max(1e-6, time.monotonic() - t_fwd0)

    if last_positions is not None:
        batch_idx = torch.arange(outputs.logits.shape[0], device=outputs.logits.device)
        pos_idx = last_positions.to(outputs.logits.device)
        logits = outputs.logits[batch_idx, pos_idx, :].float()
        hs_last = (
            outputs.hidden_states[-1][batch_idx, pos_idx, :].float()
            if outputs.hidden_states
            else None
        )
    else:
        logits = outputs.logits[:, -1, :].float()
        hs_last = outputs.hidden_states[-1][:, -1, :].float() if outputs.hidden_states else None

    probs = torch.softmax(logits, dim=-1)
    entropy = float((-(probs * torch.clamp(probs, min=1e-12).log()).sum(dim=-1)).mean().item())
    top2 = torch.topk(logits, k=min(2, logits.shape[-1]), dim=-1).values
    logit_margin = float((top2[:, 0] - top2[:, -1]).mean().item()) if top2.shape[-1] >= 2 else 0.0

    # Last hidden-state anisotropy (mean pairwise cosine across prompts)
    anisotropy = 0.0
    eff_rank = 0.0
    if hs_last is not None and hs_last.shape[0] >= 2:
        normed = hs_last / torch.clamp(hs_last.norm(dim=-1, keepdim=True), min=1e-8)
        sim = normed @ normed.T
        mask = ~torch.eye(sim.shape[0], dtype=torch.bool, device=sim.device)
        anisotropy = float(sim[mask].mean().item())
        svals = torch.linalg.svdvals(hs_last)
        p_sv = svals / torch.clamp(svals.sum(), min=1e-8)
        eff_rank = float(math.exp(float((-(p_sv * torch.clamp(p_sv, min=1e-12).log()).sum()).item())))

    # Symmetric INT8-like rounding cosine on FP32 last-token logits (not weight quantization)
    with torch.no_grad():
        scale = float(torch.clamp(logits.abs().max(), min=1e-6).item())
        quant_logits = torch.round(logits / (scale / 127.0)) * (scale / 127.0)
        q_cos = float(
            torch.nn.functional.cosine_similarity(
                logits.reshape(-1), quant_logits.reshape(-1), dim=0
            ).item()
        )

    tps = round(tokens_total / fwd_sec, 2)
    param_count = int(sum(p.numel() for p in hf_model.parameters()))

    del hf_model
    return {
        "model_id": model.model_id,
        "display_name": model.display_name,
        "arch_class": model.arch_class,
        "block_accessor": accessor or model.block_accessor,
        "num_blocks_resolved": len(blocks),
        "params_loaded": param_count,
        "input_mode": input_mode,
        "load_sec": load_sec,
        "forward_sec": round(fwd_sec, 4),
        "throughput_tok_s": tps,
        "mean_entropy": round(entropy, 5),
        "mean_logit_margin": round(logit_margin, 5),
        "hidden_anisotropy": round(anisotropy, 5),
        "hidden_effective_rank": round(eff_rank, 4),
        "int8_logit_cosine": round(q_cos, 6),
        "int8_logit_cosine_note": "symmetric_int8_logit_rounding_cosine_fp32_backbone",
        "layer_mean_norms": {k: round(sum(v) / len(v), 5) for k, v in layer_norms.items()},
        "finite_outputs": bool(torch.isfinite(logits).all().item()),
    }


def run_hf_adapted_entry(
    *,
    run_id: str,
    entry: TestEntry,
    models: list[ModelPassport],
    artifact_dir: Path,
    execution_mode: str,
    mode: str,
    device: str,
    cancel_event: threading.Event | None = None,
    on_log: Callable[[str], None] | None = None,
    fallback_from: str | None = None,
    hf_direct_error: str | None = None,
) -> TestRunResult:
    """Execute an HF-adapted single or multi-model (up to 4) white-box probe."""
    started_at = _now_iso()
    t0 = time.monotonic()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    selected = list(models)[:4]
    if not selected:
        return make_skipped_result(
            run_id,
            entry,
            ExecutionStatus.SKIPPED_INCOMPATIBLE,
            execution_mode,
            "No local HuggingFace white-box model available for HF adapter.",
            artifact_dir,
        )

    if on_log:
        on_log(f"[{entry.id}] hf_adapter ({execution_mode}) on {[m.display_name for m in selected]}")

    try:
        profiles = [
            _probe_single_hf_model(m, device=device, mode=mode, cancel_event=cancel_event)
            for m in selected
        ]
    except _ProbeCancelledError:
        latency = round(time.monotonic() - t0, 4)
        return TestRunResult(
            run_id=run_id,
            test_id=entry.id,
            model_id=selected[0].model_id,
            compared_model_ids=[m.model_id for m in selected],
            execution_mode=execution_mode,
            execution_status=ExecutionStatus.CANCELLED,
            scientific_verdict=ScientificVerdict.NOT_APPLICABLE,
            verdict_raw="CANCELLED",
            verdict_rule="cancelled_by_user",
            caveat_codes=sorted(set(list(entry.caveat_codes) + ["HF_ADAPTED_NON_CANONICAL"])),
            metrics={"latency_sec": latency},
            latency_sec=latency,
            exit_code=None,
            artifact_dir=str(artifact_dir),
            reason="Cancelled by user",
            started_at=started_at,
            finished_at=_now_iso(),
        )
    except Exception as exc:
        latency = round(time.monotonic() - t0, 4)
        return TestRunResult(
            run_id=run_id,
            test_id=entry.id,
            model_id=selected[0].model_id,
            compared_model_ids=[m.model_id for m in selected],
            execution_mode=execution_mode,
            execution_status=ExecutionStatus.ERROR,
            scientific_verdict=ScientificVerdict.NOT_APPLICABLE,
            verdict_raw="ADAPTER_ERROR",
            verdict_rule="hf_adapter_exception",
            caveat_codes=list(entry.caveat_codes),
            metrics={"latency_sec": latency},
            latency_sec=latency,
            exit_code=1,
            stderr_tail=f"{type(exc).__name__}: {exc}",
            artifact_dir=str(artifact_dir),
            reason=str(exc),
            started_at=started_at,
            finished_at=_now_iso(),
        )

    latency = round(time.monotonic() - t0, 4)
    all_finite = all(p["finite_outputs"] for p in profiles)
    per_model: dict[str, dict[str, Any]] = {
        p["model_id"]: {
            "throughput_tok_s": p["throughput_tok_s"],
            "mean_entropy": p["mean_entropy"],
            "mean_logit_margin": p["mean_logit_margin"],
            "hidden_anisotropy": p["hidden_anisotropy"],
            "hidden_effective_rank": p["hidden_effective_rank"],
            "int8_logit_cosine": p["int8_logit_cosine"],
            "load_sec": p["load_sec"],
            "forward_sec": p["forward_sec"],
            "finite_outputs": p["finite_outputs"],
            "input_mode": p["input_mode"],
        }
        for p in profiles
    }

    payload: dict[str, Any] = {
        "test_id": entry.id,
        "execution_mode": execution_mode,
        "adapter": "UniversalModelAdapter",
        "mode": mode,
        "models": profiles,
        "per_model": per_model,
        "all_finite": all_finite,
        "int8_logit_cosine_note": "Measures symmetric INT8-like rounding cosine on FP32 logits (not backbone weight quantization).",
        "note": (
            "HF-adapted geometric/activation probe using tokenized _PROBE_PROMPTS "
            "(deterministic prompt-byte fallback when no tokenizer files exist); "
            "distinct from canonical Guppy/MorbLM experiment scripts."
        ),
    }
    if fallback_from:
        payload["fallback_from"] = fallback_from
        payload["hf_direct_error"] = hf_direct_error
    if len(profiles) >= 2:
        a, b = profiles[0], profiles[1]
        payload["comparison_deltas"] = {
            "entropy_delta": round(b["mean_entropy"] - a["mean_entropy"], 5),
            "logit_margin_delta": round(b["mean_logit_margin"] - a["mean_logit_margin"], 5),
            "anisotropy_delta": round(b["hidden_anisotropy"] - a["hidden_anisotropy"], 5),
            "int8_cosine_delta": round(b["int8_logit_cosine"] - a["int8_logit_cosine"], 6),
            "throughput_ratio_b_over_a": round(
                b["throughput_tok_s"] / max(1e-6, a["throughput_tok_s"]), 4
            ),
        }

    out_path = artifact_dir / "output.json"
    raw = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    out_path.write_bytes(raw)

    # Keep scientific honesty: NO_EXPLICIT_VERDICT scripts stay RECORDED_NO_THRESHOLD
    if entry.verdict_schema == "NO_EXPLICIT_VERDICT":
        sci_verdict = ScientificVerdict.RECORDED_NO_THRESHOLD
        raw_v = "RECORDED_HF_ADAPTED"
    else:
        sci_verdict = ScientificVerdict.INCONCLUSIVE if not all_finite else ScientificVerdict.PARTIAL
        raw_v = "HF_ADAPTED_NON_CANONICAL"

    metrics: dict[str, Any] = {
        "latency_sec": latency,
        "throughput_tok_s": profiles[0]["throughput_tok_s"],
        "mean_entropy": profiles[0]["mean_entropy"],
        "hidden_anisotropy": profiles[0]["hidden_anisotropy"],
        "int8_logit_cosine": profiles[0]["int8_logit_cosine"],
        "int8_logit_cosine_note": "symmetric_int8_logit_rounding_cosine_fp32_backbone",
        "input_mode": profiles[0]["input_mode"],
        "model_count": len(profiles),
        "per_model": per_model,
    }
    if fallback_from:
        metrics["fallback_from"] = fallback_from
        if hf_direct_error:
            metrics["hf_direct_error"] = hf_direct_error
    if "comparison_deltas" in payload:
        metrics.update({f"delta_{k}": v for k, v in payload["comparison_deltas"].items()})

    reason = (
        f"Fallback from {fallback_from} to UniversalModelAdapter (HF_ADAPTED_NON_CANONICAL): {hf_direct_error}"
        if fallback_from
        else "Executed via UniversalModelAdapter (HF-adapted probe)."
    )
    return TestRunResult(
        run_id=run_id,
        test_id=entry.id,
        model_id=selected[0].model_id,
        compared_model_ids=[m.model_id for m in selected],
        execution_mode=execution_mode,
        execution_status=ExecutionStatus.PASSED if all_finite else ExecutionStatus.FAILED,
        scientific_verdict=sci_verdict,
        verdict_raw=raw_v,
        verdict_rule="hf_adapted_geometric_probe",
        oracle_ceiling_flag=False,
        caveat_codes=sorted(set(list(entry.caveat_codes) + ["HF_ADAPTED_NON_CANONICAL"])),
        metrics=metrics,
        latency_sec=latency,
        exit_code=0 if all_finite else 1,
        artifact_dir=str(artifact_dir),
        output_json_path=str(out_path),
        output_sha256=_sha256_bytes(raw),
        reason=reason,
        started_at=started_at,
        finished_at=_now_iso(),
    )


def _is_loopback_url(url: str) -> bool:
    parsed = urllib.parse.urlsplit(url)
    return (parsed.hostname or "").lower() in _LOOPBACK_HOSTS


def _scrub_secret(text: str, secret: str | None) -> str:
    if not secret:
        return text
    return text.replace(secret, "[REDACTED]")


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> tuple[int, Any]:
    body = json.dumps(payload).encode("utf-8")
    req_headers = dict(headers)
    req_headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    handlers: list[Any] = [urllib.request.ProxyHandler({})] if _is_loopback_url(url) else []
    opener = urllib.request.build_opener(*handlers)
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return int(resp.getcode()), json.loads(raw)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed: Any = json.loads(raw)
        except Exception:
            parsed = raw[:300]
        return int(exc.code), parsed


def _probe_single_api_model(
    model: ModelPassport,
    prompts: list[str],
    *,
    timeout_sec: float,
    api_key: str | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    base = (model.api_base_url or model.source_uri or "").rstrip("/")
    if not base:
        raise ValueError(f"Model {model.model_id} has no api_base_url")
    model_name = (model.api_model_name or model.display_name).strip()

    headers = {"Accept": "application/json", "User-Agent": "cge-bench/0.1"}
    if api_key and api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    chat_url = f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"
    comp_url = f"{base}/completions" if base.endswith("/v1") else f"{base}/v1/completions"
    ollama_base = base[:-3] if base.endswith("/v1") else base
    ollama_url = f"{ollama_base}/api/generate"

    t0 = time.monotonic()
    ok_count = 0
    total_tokens = 0
    snippets: list[str] = []
    errors: list[str] = []
    endpoint_used: str | None = None

    for prompt in prompts:
        if cancel_event is not None and cancel_event.is_set():
            raise _ProbeCancelledError("Cancelled during black-box API probe")
        candidates = (
            (
                "/v1/chat/completions",
                chat_url,
                {
                    "model": model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 32,
                    "temperature": 0.0,
                },
            ),
            (
                "/v1/completions",
                comp_url,
                {
                    "model": model_name,
                    "prompt": prompt,
                    "max_tokens": 32,
                    "temperature": 0.0,
                },
            ),
            (
                "/api/generate",
                ollama_url,
                {
                    "model": model_name,
                    "prompt": prompt,
                    "stream": False,
                },
            ),
        )
        matched = False
        last_err = ""
        for ep_name, ep_url, payload in candidates:
            try:
                status, data = _post_json(ep_url, payload, headers, timeout=timeout_sec)
            except Exception as exc:
                last_err = _scrub_secret(f"{ep_name}: {type(exc).__name__}: {exc}", api_key)
                continue
            if 200 <= status < 300 and isinstance(data, dict):
                snippet = ""
                toks = 0
                if ep_name == "/v1/chat/completions":
                    choices = data.get("choices")
                    if isinstance(choices, list) and choices:
                        msg = choices[0].get("message") if isinstance(choices[0], dict) else None
                        if isinstance(msg, dict) and msg.get("content") is not None:
                            snippet = str(msg["content"])
                    usage = data.get("usage")
                    if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), (int, float)):
                        toks = int(usage["completion_tokens"])
                elif ep_name == "/v1/completions":
                    choices = data.get("choices")
                    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                        snippet = str(choices[0].get("text") or "")
                    usage = data.get("usage")
                    if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), (int, float)):
                        toks = int(usage["completion_tokens"])
                else:
                    snippet = str(data.get("response") or "")
                    if isinstance(data.get("eval_count"), (int, float)):
                        toks = int(data["eval_count"])
                ok_count += 1
                total_tokens += max(0, toks)
                snippets.append(_scrub_secret(snippet[:160], api_key))
                endpoint_used = ep_name
                matched = True
                break
            last_err = _scrub_secret(f"{ep_name}: HTTP {status}", api_key)
            if status in (401, 403):
                # Auth failure will apply across endpoints; stop fallback attempts cleanly.
                break
        if not matched and last_err:
            errors.append(last_err)

    dur = max(1e-6, time.monotonic() - t0)
    return {
        "model_id": model.model_id,
        "display_name": model.display_name,
        "api_model_name": model_name,
        "endpoint_used": endpoint_used,
        "total_prompts": len(prompts),
        "success_count": ok_count,
        "api_success_rate": round(ok_count / max(1, len(prompts)), 4),
        "latency_sec": round(dur, 4),
        "avg_prompt_latency_sec": round(dur / max(1, len(prompts)), 4),
        "resp_per_sec": round(ok_count / dur, 4),
        "completion_tokens": total_tokens if total_tokens > 0 else None,
        "throughput_tok_s": round(total_tokens / dur, 2) if total_tokens > 0 else None,
        "snippets": snippets,
        "errors": errors,
    }


def run_black_box_api_entry(
    *,
    run_id: str,
    entry: TestEntry,
    models: list[ModelPassport],
    artifact_dir: Path,
    execution_mode: str,
    mode: str,
    timeout_sec: int = 30,
    cancel_event: threading.Event | None = None,
    on_log: Callable[[str], None] | None = None,
    api_keys: dict[str, str] | None = None,
) -> TestRunResult:
    """Probe black-box OpenAI-compatible or Ollama API models on TEXT_GEN_ONLY prompts."""
    started_at = _now_iso()
    t0 = time.monotonic()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    selected = list(models)[:4]
    if not selected:
        return make_skipped_result(
            run_id,
            entry,
            ExecutionStatus.SKIPPED_INCOMPATIBLE,
            execution_mode,
            "No black-box API model available for text-generation probe.",
            artifact_dir,
        )

    prompts = list(_PROBE_PROMPTS[:2] if mode == "fast" else _PROBE_PROMPTS[:4])
    per_req_timeout = max(1.0, min(float(timeout_sec), 30.0))
    if on_log:
        on_log(f"[{entry.id}] black_box_api_probe on {[m.display_name for m in selected]} ({len(prompts)} prompts)")

    profiles: list[dict[str, Any]] = []
    try:
        for m in selected:
            key = (api_keys or {}).get(m.model_id)
            profiles.append(
                _probe_single_api_model(
                    m,
                    prompts,
                    timeout_sec=per_req_timeout,
                    api_key=key,
                    cancel_event=cancel_event,
                )
            )
    except _ProbeCancelledError:
        latency = round(time.monotonic() - t0, 4)
        return TestRunResult(
            run_id=run_id,
            test_id=entry.id,
            model_id=selected[0].model_id,
            compared_model_ids=[m.model_id for m in selected],
            execution_mode=execution_mode,
            execution_status=ExecutionStatus.CANCELLED,
            scientific_verdict=ScientificVerdict.NOT_APPLICABLE,
            verdict_raw="CANCELLED",
            verdict_rule="cancelled_by_user",
            caveat_codes=sorted(set(list(entry.caveat_codes) + ["BLACK_BOX_API_PROBE"])),
            metrics={"latency_sec": latency},
            latency_sec=latency,
            exit_code=None,
            artifact_dir=str(artifact_dir),
            reason="Cancelled by user",
            started_at=started_at,
            finished_at=_now_iso(),
        )
    except Exception as exc:
        latency = round(time.monotonic() - t0, 4)
        err_msg = f"{type(exc).__name__}: {exc}"
        for k in (api_keys or {}).values():
            err_msg = _scrub_secret(err_msg, k)
        return TestRunResult(
            run_id=run_id,
            test_id=entry.id,
            model_id=selected[0].model_id,
            compared_model_ids=[m.model_id for m in selected],
            execution_mode=execution_mode,
            execution_status=ExecutionStatus.ERROR,
            scientific_verdict=ScientificVerdict.NOT_APPLICABLE,
            verdict_raw="API_PROBE_ERROR",
            verdict_rule="black_box_api_exception",
            caveat_codes=sorted(set(list(entry.caveat_codes) + ["BLACK_BOX_API_PROBE"])),
            metrics={"latency_sec": latency},
            latency_sec=latency,
            exit_code=1,
            stderr_tail=err_msg,
            artifact_dir=str(artifact_dir),
            reason=err_msg,
            started_at=started_at,
            finished_at=_now_iso(),
        )

    latency = round(time.monotonic() - t0, 4)
    all_ok = all(p["success_count"] > 0 for p in profiles)
    per_model: dict[str, dict[str, Any]] = {
        p["model_id"]: {
            "throughput_tok_s": p["throughput_tok_s"],
            "resp_per_sec": p["resp_per_sec"],
            "api_success_rate": p["api_success_rate"],
            "success_count": p["success_count"],
            "total_prompts": p["total_prompts"],
            "latency_sec": p["latency_sec"],
            "endpoint_used": p["endpoint_used"],
        }
        for p in profiles
    }
    payload: dict[str, Any] = {
        "test_id": entry.id,
        "execution_mode": execution_mode,
        "adapter": "BlackBoxAPIProbe",
        "mode": mode,
        "models": profiles,
        "per_model": per_model,
        "all_ok": all_ok,
        "note": "Black-box HTTP text-generation latency/availability probe (no white-box hooks/logits).",
    }
    if len(profiles) >= 2:
        a, b = profiles[0], profiles[1]
        deltas: dict[str, Any] = {
            "latency_delta_sec": round(b["latency_sec"] - a["latency_sec"], 4),
            "resp_per_sec_ratio_b_over_a": round(
                b["resp_per_sec"] / max(1e-6, a["resp_per_sec"]), 4
            ),
            "api_success_rate_delta": round(b["api_success_rate"] - a["api_success_rate"], 4),
        }
        if a["throughput_tok_s"] is not None and b["throughput_tok_s"] is not None:
            deltas["throughput_ratio_b_over_a"] = round(
                b["throughput_tok_s"] / max(1e-6, a["throughput_tok_s"]), 4
            )
        payload["comparison_deltas"] = deltas

    out_path = artifact_dir / "output.json"
    raw = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    out_path.write_bytes(raw)

    if entry.verdict_schema == "NO_EXPLICIT_VERDICT":
        sci_verdict = ScientificVerdict.RECORDED_NO_THRESHOLD
        raw_v = "RECORDED_API_PROBE"
    else:
        sci_verdict = ScientificVerdict.PARTIAL if all_ok else ScientificVerdict.INCONCLUSIVE
        raw_v = "BLACK_BOX_API_PROBE"

    metrics: dict[str, Any] = {
        "latency_sec": latency,
        "model_count": len(profiles),
        "api_success_rate": profiles[0]["api_success_rate"],
        "resp_per_sec": profiles[0]["resp_per_sec"],
        "per_model": per_model,
    }
    if profiles[0]["throughput_tok_s"] is not None:
        metrics["throughput_tok_s"] = profiles[0]["throughput_tok_s"]
    if "comparison_deltas" in payload:
        metrics.update({f"delta_{k}": v for k, v in payload["comparison_deltas"].items()})

    return TestRunResult(
        run_id=run_id,
        test_id=entry.id,
        model_id=selected[0].model_id,
        compared_model_ids=[m.model_id for m in selected],
        execution_mode=execution_mode,
        execution_status=ExecutionStatus.PASSED if all_ok else ExecutionStatus.FAILED,
        scientific_verdict=sci_verdict,
        verdict_raw=raw_v,
        verdict_rule="black_box_api_text_gen_probe",
        oracle_ceiling_flag=False,
        caveat_codes=sorted(set(list(entry.caveat_codes) + ["BLACK_BOX_API_PROBE"])),
        metrics=metrics,
        latency_sec=latency,
        exit_code=0 if all_ok else 1,
        artifact_dir=str(artifact_dir),
        output_json_path=str(out_path),
        output_sha256=_sha256_bytes(raw),
        reason=(
            "Executed HTTP text-generation probe against black-box API."
            if all_ok
            else "; ".join(err for p in profiles for err in p["errors"])[:400] or "API probe failed."
        ),
        started_at=started_at,
        finished_at=_now_iso(),
    )
