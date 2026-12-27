"""Configuration, XDG directory resolution, and repository root discovery.

All path helpers are pure reads with zero import-time filesystem side effects.
Callers that need directories created should invoke ``ensure_xdg_dirs()`` or
pass ``ensure=True`` where supported.
"""

from __future__ import annotations

import os
from pathlib import Path

APP_NAME = "cge-bench"

OWNER_LOGIN = "tspitbull1"
OWNER_ID = 353578039
TARGET_REPO = "tspitbull1/CGE-Studio"
DEFAULT_RESULTS_BRANCH = "benchmark-results"
DEFAULT_GITHUB_API_URL = "https://api.github.com"


def _xdg_base(env_var: str, fallback_relative: tuple[str, ...]) -> Path:
    """Resolve an XDG base directory, honoring the env var only if absolute."""
    raw = os.environ.get(env_var, "").strip()
    if raw:
        candidate = Path(raw)
        if candidate.is_absolute():
            return candidate
    return Path.home().joinpath(*fallback_relative)


def _bench_home() -> Path | None:
    """Return ``CGE_BENCH_HOME`` when set to a non-empty absolute path."""
    raw = os.environ.get("CGE_BENCH_HOME", "").strip()
    if raw:
        candidate = Path(raw).expanduser()
        if candidate.is_absolute():
            return candidate
    return None


def get_data_dir(*, ensure: bool = False) -> Path:
    """Return the persistent XDG data directory for ``cge-bench``."""
    home_override = _bench_home()
    path = (
        home_override / "data"
        if home_override is not None
        else _xdg_base("XDG_DATA_HOME", (".local", "share")) / APP_NAME
    )
    if ensure:
        path.mkdir(parents=True, exist_ok=True)
    return path


def get_cache_dir(*, ensure: bool = False) -> Path:
    """Return the XDG cache directory for ``cge-bench``."""
    home_override = _bench_home()
    path = (
        home_override / "cache"
        if home_override is not None
        else _xdg_base("XDG_CACHE_HOME", (".cache",)) / APP_NAME
    )
    if ensure:
        path.mkdir(parents=True, exist_ok=True)
    return path


def get_config_dir(*, ensure: bool = False) -> Path:
    """Return the XDG configuration directory for ``cge-bench``."""
    home_override = _bench_home()
    path = (
        home_override / "config"
        if home_override is not None
        else _xdg_base("XDG_CONFIG_HOME", (".config",)) / APP_NAME
    )
    if ensure:
        path.mkdir(parents=True, exist_ok=True)
    return path


def get_runs_dir(*, ensure: bool = False) -> Path:
    """Return the directory storing isolated benchmark run artifacts."""
    path = get_data_dir(ensure=ensure) / "runs"
    if ensure:
        path.mkdir(parents=True, exist_ok=True)
    return path


def get_models_registry_path(*, ensure_parent: bool = False) -> Path:
    """Return the JSON path storing registered LLM passports."""
    return get_data_dir(ensure=ensure_parent) / "llm_registry.json"


def get_models_download_dir(*, ensure: bool = False) -> Path:
    """Return the directory where downloaded HuggingFace models are stored."""
    path = get_data_dir(ensure=ensure) / "hf_store"
    if ensure:
        path.mkdir(parents=True, exist_ok=True)
    return path


def get_hf_home(*, ensure: bool = False) -> Path:
    """Return HuggingFace cache home, respecting ``HF_HOME`` only when absolute."""
    raw = os.environ.get("HF_HOME", "").strip()
    if raw:
        candidate = Path(raw).expanduser()
        path = candidate if candidate.is_absolute() else get_cache_dir(ensure=ensure) / "hf"
    else:
        path = get_cache_dir(ensure=ensure) / "hf"
    if ensure:
        path.mkdir(parents=True, exist_ok=True)
    return path


def get_token_config_path(*, ensure_parent: bool = False) -> Path:
    """Return the 0600 config path used for optional saved GitHub tokens."""
    return get_config_dir(ensure=ensure_parent) / "github_token.json"


def ensure_xdg_dirs() -> dict[str, Path]:
    """Create and return standard ``cge-bench`` XDG directories."""
    return {
        "data_dir": get_data_dir(ensure=True),
        "cache_dir": get_cache_dir(ensure=True),
        "config_dir": get_config_dir(ensure=True),
        "runs_dir": get_runs_dir(ensure=True),
        "models_download_dir": get_models_download_dir(ensure=True),
        "hf_home": get_hf_home(ensure=True),
    }


def get_github_api_url() -> str:
    """Return the GitHub REST API base URL (overridable via ``CGE_GITHUB_API_URL``)."""
    raw = os.environ.get("CGE_GITHUB_API_URL", "").strip().rstrip("/")
    if raw:
        return raw
    return DEFAULT_GITHUB_API_URL


def is_valid_repo_root(path: Path) -> bool:
    """Return True if ``path`` looks like a valid CGE-Studio checkout."""
    return (
        (path / "scripts").is_dir()
        and (path / "VERSION").is_file()
        and (path / "reports").is_dir()
    )


def discover_repo_root(explicit: str | Path | None = None) -> Path:
    """Discover the CGE-Studio repository root using strict precedence.

    Precedence:
      1. ``explicit`` argument (raises ``FileNotFoundError`` if invalid).
      2. ``CGE_STUDIO_ROOT`` env var (raises if set and invalid).
      3. ``CGE_REPO_ROOT`` env var (raises if set and invalid).
      4. Checkout containing this package (``Path(__file__).resolve().parent.parent``).
      5. ``Path.cwd()`` and each parent directory.
      6. ``get_data_dir() / "repo"`` (standalone snapshot).
    """
    if explicit is not None:
        candidate = Path(explicit).expanduser().resolve()
        if not is_valid_repo_root(candidate):
            raise FileNotFoundError(
                f"Вказаний корінь репозиторію CGE-Studio недійсний / "
                f"Invalid explicit CGE-Studio repository root: {candidate}"
            )
        return candidate

    for env_name in ("CGE_STUDIO_ROOT", "CGE_REPO_ROOT"):
        raw = os.environ.get(env_name, "").strip()
        if raw:
            candidate = Path(raw).expanduser().resolve()
            if not is_valid_repo_root(candidate):
                raise FileNotFoundError(
                    f"Змінна {env_name} вказує на недійсний репозиторій CGE-Studio / "
                    f"{env_name} does not point to a valid CGE-Studio root: {candidate}"
                )
            return candidate

    pkg_parent = Path(__file__).resolve().parent.parent
    if is_valid_repo_root(pkg_parent):
        return pkg_parent

    cwd = Path.cwd().resolve()
    for parent in (cwd, *cwd.parents):
        if is_valid_repo_root(parent):
            return parent

    standalone_repo = get_data_dir() / "repo"
    if is_valid_repo_root(standalone_repo):
        return standalone_repo.resolve()

    raise FileNotFoundError(
        "Не знайдено корінь репозиторію CGE-Studio. Встановіть CGE_STUDIO_ROOT або CGE_REPO_ROOT. / "
        "Could not locate CGE-Studio repository root. Set CGE_STUDIO_ROOT or CGE_REPO_ROOT."
    )


def discover_cge_data_dir() -> Path | None:
    """Locate an optional local ``CGE_DATA`` directory without hardcoding usernames."""
    raw = os.environ.get("CGE_DATA_DIR", "").strip()
    if raw:
        candidate = Path(raw).expanduser()
        return candidate.resolve() if candidate.is_dir() else None
    home_candidate = Path.home() / "CGE_DATA"
    return home_candidate.resolve() if home_candidate.is_dir() else None


def discover_guppylm_dir() -> Path | None:
    """Locate an optional local ``guppylm`` sibling repository."""
    raw = os.environ.get("GUPPYLM_DIR", "").strip()
    if raw:
        candidate = Path(raw).expanduser()
        return candidate.resolve() if candidate.is_dir() else None
    home_candidate = Path.home() / "guppylm"
    return home_candidate.resolve() if home_candidate.is_dir() else None
