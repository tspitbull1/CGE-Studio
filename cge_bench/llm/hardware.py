"""Host hardware, library, and local CGE-Studio asset discovery."""

from __future__ import annotations

import importlib
import os
import platform
import shutil
import subprocess
from pathlib import Path

import psutil

from cge_bench.config import (
    discover_cge_data_dir,
    discover_guppylm_dir,
    discover_repo_root,
)
from cge_bench.schemas import EnvironmentProfile

KNOWN_DATASETS = (
    "data/mem_corpus_v1_14_0",
    "datasets/stage2_v1",
    "datasets/stage2_v2",
    "datasets/stage12_binary_v1",
    "datasets/stage5_reasoning_v1",
    "benchmark_v2_clean.jsonl",
    "data/benchmark_v2_clean.jsonl",
)


def _read_cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name") and ":" in line:
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine() or "Unknown CPU"


def _read_simd_flags() -> list[str]:
    wanted = ("avx512f", "avx2", "avx", "sse4_2", "fma", "neon", "asimd")
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith(("flags", "features")) and ":" in line:
                    tokens = set(line.split(":", 1)[1].strip().lower().split())
                    return [f for f in wanted if f in tokens]
        except OSError:
            pass
    return []


def _pkg_version(name: str) -> str | None:
    try:
        mod = importlib.import_module(name)
        return str(getattr(mod, "__version__", "installed"))
    except Exception:
        return None


def _detect_gpu() -> tuple[bool, str | None, str | None]:
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            cuda_ver = getattr(torch.version, "cuda", None) or getattr(torch.version, "hip", None)
            return True, str(name), str(cuda_ver) if cuda_ver else None
    except Exception:
        pass
    return False, None, None


def _read_repo_commit(repo_root: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _read_repo_version(repo_root: Path) -> str:
    ver_p = repo_root / "VERSION"
    if ver_p.is_file():
        return ver_p.read_text(encoding="utf-8").strip()
    return "unknown"


def _discover_datasets(repo_root: Path, cge_data_dir: Path | None) -> list[str]:
    found: list[str] = []
    for rel in KNOWN_DATASETS:
        if (repo_root / rel).exists():
            found.append(rel.rstrip("/"))
    for base in ("datasets", "data"):
        base_dir = repo_root / base
        if base_dir.is_dir():
            for child in sorted(base_dir.iterdir()):
                if child.is_file() and child.suffix == ".jsonl":
                    found.append(f"{base}/{child.name}")
                elif child.is_dir():
                    for p in sorted(child.glob("*.jsonl")):
                        if p.is_file():
                            found.append(f"{base}/{child.name}/{p.name}")
    if cge_data_dir is not None and cge_data_dir.is_dir():
        for name in ("fgl_cache", "models", "validated_models", "datasets"):
            if (cge_data_dir / name).exists():
                found.append(f"CGE_DATA/{name}")
    return sorted(set(found))


def _has_morblm_bundle(repo_root: Path, cge_data_dir: Path | None) -> bool:
    if (repo_root / "artifacts_manifest.json").is_file() and (repo_root / "morblm_unified_cli.py").is_file():
        if cge_data_dir is not None and (cge_data_dir / "validated_models" / "MorbLM_v0.3c_sft.pt").is_file():
            return True
    return False


def probe_environment(repo_root: Path | None = None) -> EnvironmentProfile:
    """Inspect host hardware, Python ML runtime, and optional CGE-Studio local assets."""
    resolved_root = discover_repo_root(repo_root)
    vm = psutil.virtual_memory()
    disk_target = resolved_root if resolved_root.exists() else Path.home()
    du = shutil.disk_usage(str(disk_target))
    has_gpu, gpu_name, cuda_ver = _detect_gpu()

    cge_data = discover_cge_data_dir()
    guppy_dir = discover_guppylm_dir()
    gh_path = shutil.which("gh")

    # Also allow explicit env override when CGE_DATA_DIR is set to an existing directory
    raw_cge_env = os.environ.get("CGE_DATA_DIR", "").strip()
    if raw_cge_env and cge_data is None:
        cand = Path(raw_cge_env).expanduser()
        if cand.is_dir():
            cge_data = cand.resolve()

    return EnvironmentProfile(
        os_name=f"{platform.system()} {platform.release()}",
        kernel=platform.release(),
        cpu_model=_read_cpu_model(),
        cpu_cores=os.cpu_count() or 1,
        simd_flags=_read_simd_flags(),
        ram_total_gb=round(vm.total / (1024**3), 2),
        ram_available_gb=round(vm.available / (1024**3), 2),
        disk_free_gb=round(du.free / (1024**3), 2),
        has_gpu=has_gpu,
        gpu_name=gpu_name,
        cuda_version=cuda_ver,
        python_version=platform.python_version(),
        torch_version=_pkg_version("torch"),
        transformers_version=_pkg_version("transformers"),
        repo_root=str(resolved_root),
        repo_commit=_read_repo_commit(resolved_root),
        repo_version=_read_repo_version(resolved_root),
        cge_data_dir=str(cge_data) if cge_data is not None else None,
        has_cge_data=cge_data is not None,
        has_guppylm=guppy_dir is not None,
        guppylm_dir=str(guppy_dir) if guppy_dir is not None else None,
        has_morblm_bundle=_has_morblm_bundle(resolved_root, cge_data),
        available_datasets=_discover_datasets(resolved_root, cge_data),
        has_gh_cli=gh_path is not None,
    )
