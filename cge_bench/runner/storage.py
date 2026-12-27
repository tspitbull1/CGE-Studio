"""Isolated XDG persistence for BenchmarkRun JSONs, artifacts, and SHA-256 manifests."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from pathlib import Path
from typing import Any

from cge_bench.config import get_runs_dir
from cge_bench.schemas import BenchmarkRun

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def validate_safe_id(raw: str, label: str = "id") -> str:
    """Reject path traversal and unsafe characters in run/test identifiers."""
    cleaned = str(raw).strip()
    if not cleaned or ".." in cleaned or "/" in cleaned or "\\" in cleaned or not _SAFE_ID_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid {label}: {raw!r}")
    return cleaned


def _safe_fs_name(raw: str) -> str:
    cleaned = str(raw).replace("/", "__").replace(":", "__").replace("\\", "__")
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", cleaned).strip(".-")
    return (cleaned[:120] or "item")


class RunStorage:
    """Thread-safe atomic run storage under XDG data dir."""

    def __init__(self, runs_dir: Path | None = None):
        self.runs_dir = (runs_dir or get_runs_dir(ensure=False)).expanduser().resolve()
        self._lock = threading.RLock()

    def _run_dir(self, run_id: str, *, ensure: bool = False) -> Path:
        rid = validate_safe_id(run_id, "run_id")
        target = (self.runs_dir / rid).resolve()
        if self.runs_dir not in target.parents:
            raise ValueError(f"run_id escapes runs_dir: {run_id!r}")
        if ensure:
            target.mkdir(parents=True, exist_ok=True)
        return target

    def run_exists(self, run_id: str) -> bool:
        try:
            rdir = self._run_dir(run_id, ensure=False)
        except ValueError:
            return False
        return (rdir / "run.json").is_file()

    def get_run_dir(self, run_id: str, *, ensure: bool = False) -> Path:
        return self._run_dir(run_id, ensure=ensure)

    def get_artifact_path(self, run_id: str, test_id: str, *, ensure: bool = True) -> Path:
        """Return an isolated per-(run_id, test_id) directory under ``runs_dir``."""
        rdir = self._run_dir(run_id, ensure=ensure)
        digest = hashlib.sha256(test_id.encode("utf-8")).hexdigest()[:8]
        art_dir = (rdir / "artifacts" / f"{_safe_fs_name(test_id)}-{digest}").resolve()
        if rdir not in art_dir.parents:
            raise ValueError(f"artifact path escapes run dir for test_id={test_id!r}")
        if ensure:
            art_dir.mkdir(parents=True, exist_ok=True)
        return art_dir

    def save_run(self, run: BenchmarkRun) -> Path:
        with self._lock:
            rdir = self._run_dir(run.run_id, ensure=True)
            out_path = rdir / "run.json"
            tmp_path = rdir / "run.json.tmp"
            payload = run.model_dump(mode="json")
            tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_path, out_path)
            return out_path

    def load_run(self, run_id: str) -> BenchmarkRun | None:
        with self._lock:
            try:
                rdir = self._run_dir(run_id, ensure=False)
            except ValueError:
                return None
            p = rdir / "run.json"
            if not p.is_file():
                return None
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                return BenchmarkRun.model_validate(raw)
            except Exception:
                return None

    def list_runs(self) -> list[BenchmarkRun]:
        with self._lock:
            if not self.runs_dir.is_dir():
                return []
            runs: list[BenchmarkRun] = []
            for child in self.runs_dir.iterdir():
                if not child.is_dir():
                    continue
                p = child / "run.json"
                if not p.is_file():
                    continue
                try:
                    raw = json.loads(p.read_text(encoding="utf-8"))
                    runs.append(BenchmarkRun.model_validate(raw))
                except Exception:
                    continue
            runs.sort(key=lambda r: r.created_at, reverse=True)
            return runs

    def compute_manifest_for_run(self, run: BenchmarkRun) -> str:
        """Compute deterministic SHA-256 manifest digest over a BenchmarkRun instance."""
        manifest_obj: dict[str, Any] = {
            "run_id": run.run_id,
            "created_at": run.created_at,
            "finished_at": run.finished_at,
            "status": run.status,
            "mode": run.mode,
            "device": run.device,
            "repo_commit": run.repo_commit,
            "repo_version": run.repo_version,
            "models": [m.model_id for m in run.models],
            "results": [
                {
                    "test_id": r.test_id,
                    "model_id": r.model_id,
                    "compared_model_ids": list(r.compared_model_ids),
                    "execution_status": r.execution_status.value,
                    "scientific_verdict": r.scientific_verdict.value,
                    "exit_code": r.exit_code,
                    "output_sha256": r.output_sha256,
                }
                for r in run.results
            ],
        }
        canonical = json.dumps(manifest_obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def compute_manifest(self, run_id: str) -> str:
        """Compute deterministic SHA-256 manifest digest over a persisted run."""
        run = self.load_run(run_id)
        if run is None:
            raise FileNotFoundError(f"Run not found: {run_id}")
        return self.compute_manifest_for_run(run)
