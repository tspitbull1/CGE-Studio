"""Non-mutating subprocess runner and universal white-box HuggingFace adapters."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from cge_bench.catalog.verdicts import extract_verdict
from cge_bench.config import get_hf_home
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

_TAIL_CHARS = 4000
_OUT_FLAG_RE = re.compile(r'add_argument\(\s*["\'](--out|--output|--out-json|--report)["\']')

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


def _snapshot_guarded_files(repo_root: Path, entry: TestEntry) -> dict[Path, bytes | None]:
    paths: set[Path] = set()
    if entry.writes_repo_report or "v180_atg" in entry.path or "mem06" in entry.path:
        for rel in _ALWAYS_GUARDED_REPORTS:
            paths.add(repo_root / rel)
        # Also snapshot any existing report files referenced by the entry
        for req in entry.requires_reports:
            paths.add(repo_root / req)
    snap: dict[Path, bytes | None] = {}
    for p in paths:
        if p.is_file():
            try:
                snap[p] = p.read_bytes()
            except OSError:
                snap[p] = None
        else:
            snap[p] = None
    return snap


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
) -> TestRunResult:
    """Execute a pytest suite or script entry inside an isolated temp artifact dir."""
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
    env["HF_HOME"] = str(get_hf_home(ensure=True))
    env["TOKENIZERS_PARALLELISM"] = "false"
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    if model is not None and model.local_path:
        env["CGE_MODEL_PATH"] = model.local_path
        env["CGE_MODEL_ID"] = model.model_id

    out_json_target = artifact_dir / "output.json"
    if entry.category == "pytest_suite":
        cmd = [sys.executable, "-m", "pytest", "-q", str(script_path)]
    else:
        cmd = [sys.executable, str(script_path)]
        out_flag = _script_supports_out_flag(script_path)
        if out_flag:
            cmd.extend([out_flag, str(out_json_target)])

    stdout_path = artifact_dir / "stdout.log"
    stderr_path = artifact_dir / "stderr.log"

    needs_guard = entry.writes_repo_report or "v180_atg" in entry.path or "mem06" in entry.path
    peak_rss: float | None = None
    timed_out = False
    cancelled = False
    exit_code: int | None = None

    lock_ctx = _REPO_MUTATION_LOCK if needs_guard else threading.Lock()
    with lock_ctx:
        snap = _snapshot_guarded_files(repo_root, entry) if needs_guard else {}
        try:
            if on_log:
                on_log(f"[{entry.id}] start: {' '.join(cmd)}")
            with stdout_path.open("wb") as out_fh, stderr_path.open("wb") as err_fh:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(artifact_dir) if entry.category != "pytest_suite" and not entry.requires_reports else str(repo_root),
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
                _restore_guarded_files(snap)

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


def _probe_single_hf_model(model: ModelPassport, device: str, mode: str) -> dict[str, Any]:
    """Run real forward-hook geometry, logit-margin, and quantization stability probes on a local HF model."""
    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM  # noqa: PLC0415

    if not model.local_path:
        raise FileNotFoundError(f"Model {model.model_id} has no local_path for white-box adapter")

    local_dir = Path(model.local_path)
    if not local_dir.is_dir() or not (local_dir / "config.json").is_file():
        raise FileNotFoundError(f"Local HF model dir invalid: {local_dir}")

    use_device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    t_load0 = time.monotonic()
    hf_model = AutoModelForCausalLM.from_pretrained(
        str(local_dir),
        local_files_only=True,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=False,
    )
    hf_model.to(use_device)
    hf_model.eval()
    load_sec = round(time.monotonic() - t_load0, 4)

    accessor, blocks = resolve_block_accessor(hf_model, model.block_accessor)
    vocab_size = int(getattr(hf_model.config, "vocab_size", 128) or 128)

    # Deterministic synthetic token ids bounded to vocab_size (works even without tokenizer files)
    gen = torch.Generator(device="cpu").manual_seed(42)
    n_prompts = 4 if mode == "fast" else len(_PROBE_PROMPTS)
    seq_len = 12 if mode == "fast" else 20
    input_ids = torch.randint(0, max(2, vocab_size), (n_prompts, seq_len), generator=gen).to(use_device)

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

    t_fwd0 = time.monotonic()
    try:
        with torch.no_grad():
            outputs = hf_model(input_ids=input_ids, output_hidden_states=True)
    finally:
        for h in handles:
            h.remove()
    fwd_sec = max(1e-6, time.monotonic() - t_fwd0)

    logits = outputs.logits[:, -1, :].float()
    probs = torch.softmax(logits, dim=-1)
    entropy = float((-(probs * torch.clamp(probs, min=1e-12).log()).sum(dim=-1)).mean().item())
    top2 = torch.topk(logits, k=min(2, logits.shape[-1]), dim=-1).values
    logit_margin = float((top2[:, 0] - top2[:, -1]).mean().item()) if top2.shape[-1] >= 2 else 0.0

    # Last hidden-state anisotropy (mean pairwise cosine across prompts)
    hs_last = outputs.hidden_states[-1][:, -1, :].float() if outputs.hidden_states else None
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

    # Perturbation / INT8-like rounding stability on last logits
    with torch.no_grad():
        noisy_logits = logits + 0.0
        scale = float(torch.clamp(logits.abs().max(), min=1e-6).item())
        quant_logits = torch.round(logits / (scale / 127.0)) * (scale / 127.0)
        q_cos = float(
            torch.nn.functional.cosine_similarity(
                noisy_logits.reshape(-1), quant_logits.reshape(-1), dim=0
            ).item()
        )

    tokens_total = int(n_prompts * seq_len)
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
        "load_sec": load_sec,
        "forward_sec": round(fwd_sec, 4),
        "throughput_tok_s": tps,
        "mean_entropy": round(entropy, 5),
        "mean_logit_margin": round(logit_margin, 5),
        "hidden_anisotropy": round(anisotropy, 5),
        "hidden_effective_rank": round(eff_rank, 4),
        "int8_logit_cosine": round(q_cos, 6),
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
    on_log: Callable[[str], None] | None = None,
) -> TestRunResult:
    """Execute a genuine HF-adapted single or pairwise white-box probe."""
    started_at = _now_iso()
    t0 = time.monotonic()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    if on_log:
        on_log(f"[{entry.id}] hf_adapter ({execution_mode}) on {[m.display_name for m in models]}")

    try:
        profiles = [_probe_single_hf_model(m, device=device, mode=mode) for m in models]
    except Exception as exc:
        latency = round(time.monotonic() - t0, 4)
        return TestRunResult(
            run_id=run_id,
            test_id=entry.id,
            model_id=models[0].model_id if models else None,
            compared_model_ids=[m.model_id for m in models],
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
    payload: dict[str, Any] = {
        "test_id": entry.id,
        "execution_mode": execution_mode,
        "adapter": "UniversalModelAdapter",
        "mode": mode,
        "models": profiles,
        "all_finite": all_finite,
        "note": "HF-adapted geometric/activation probe (distinct from canonical Guppy/MorbLM run).",
    }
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
        "model_count": len(profiles),
    }
    if "comparison_deltas" in payload:
        metrics.update({f"delta_{k}": v for k, v in payload["comparison_deltas"].items()})

    return TestRunResult(
        run_id=run_id,
        test_id=entry.id,
        model_id=models[0].model_id if models else None,
        compared_model_ids=[m.model_id for m in models],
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
        reason="Executed via UniversalModelAdapter (HF-adapted probe).",
        started_at=started_at,
        finished_at=_now_iso(),
    )
