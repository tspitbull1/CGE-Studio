"""Shared pytest fixtures, marker registration, and lazy guards for cge-bench E2E tests.

Zero module-level imports of optional or unbuilt packages (``cge_bench``, ``fastapi``,
``uvicorn``, ``httpx``, ``playwright``, ``pydantic``, ``psutil``, ``huggingface_hub``,
``scipy``) so ``pytest --collect-only`` and repo-wide CI always pass cleanly.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import pytest

_E2E_DIR = str(Path(__file__).resolve().parent)
if _E2E_DIR not in sys.path:
    sys.path.insert(0, _E2E_DIR)

import helpers  # noqa: E402
import mock_servers  # noqa: E402

_DEFAULT_PLAYWRIGHT_BROWSERS_PATH = "/opt/ms-playwright"


def pytest_configure(config: pytest.Config) -> None:
    """Register all 8 E2E markers so ``--strict-markers`` passes globally."""
    for spec in (
        "tier1: Isolated happy-path E2E tests (F1-F17)",
        "tier2: Boundary, error, schema edge-case, and security E2E tests",
        "tier3: Pairwise cross-feature integration E2E tests",
        "tier4: Complete real-world end-user workflow E2E tests",
        "live_model: Requires network access to download a real HF model (--run-live / CGE_E2E_LIVE_MODEL=1)",
        "playwright: Requires playwright Python package and installed Chromium browser",
        "installer: Executes cge_bench/install.sh in an isolated temporary HOME/XDG prefix (--run-installer / CGE_E2E_INSTALLER=1)",
        "slow: Long-running E2E tests (>15s)",
    ):
        config.addinivalue_line("markers", spec)


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add opt-in flags controlling live-model, installer, and timeout behavior."""
    group = parser.getgroup("cge-bench-e2e", "cge-bench E2E test options")
    group.addoption(
        "--run-live",
        action="store_true",
        default=False,
        help="Enable @pytest.mark.live_model tests that download real HF models.",
    )
    group.addoption(
        "--run-installer",
        action="store_true",
        default=False,
        help="Enable slow @pytest.mark.installer tests running cge_bench/install.sh.",
    )
    group.addoption(
        "--e2e-timeout",
        action="store",
        type=int,
        default=60,
        help="Default HTTP/subprocess timeout in seconds for E2E tests (default: 60).",
    )


def _module_available(dotted_name: str) -> bool:
    """Return True iff ``dotted_name`` can be located without importing it."""
    parts = dotted_name.split(".")
    for idx in range(1, len(parts) + 1):
        prefix = ".".join(parts[:idx])
        try:
            spec = importlib.util.find_spec(prefix)
        except (ModuleNotFoundError, ValueError):
            return False
        if spec is None:
            return False
    return True


def _require_modules(modules: Sequence[str], label: str) -> None:
    missing = [m for m in modules if not _module_available(m)]
    if missing:
        pytest.skip(f"{label} not implemented/available yet (missing: {', '.join(missing)})")


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return helpers.REPO_ROOT


@pytest.fixture(scope="session")
def e2e_timeout(request: pytest.FixtureRequest) -> int:
    val = int(request.config.getoption("--e2e-timeout"))
    return max(5, val)


@pytest.fixture()
def isolated_env(tmp_path: Path, repo_root: Path) -> dict[str, str]:
    """Isolated XDG env with stub ``gh`` prepended on ``PATH`` and GitHub tokens cleared."""
    return helpers.build_isolated_env(tmp_path / "isolated_env", repo_root=repo_root)


# ---------------------------------------------------------------------------
# Lazy dependency & implementation readiness guards
# ---------------------------------------------------------------------------
@pytest.fixture()
def require_cge_bench() -> None:
    _require_modules(("cge_bench", "cge_bench.config"), "cge_bench core")


@pytest.fixture()
def require_catalog(require_cge_bench: None) -> None:
    pytest.importorskip("pydantic")
    _require_modules(
        (
            "cge_bench.catalog",
            "cge_bench.catalog.registry_data",
            "cge_bench.catalog.matcher",
            "cge_bench.catalog.verdicts",
        ),
        "cge_bench.catalog",
    )


@pytest.fixture()
def require_llm(require_cge_bench: None) -> None:
    pytest.importorskip("pydantic")
    pytest.importorskip("psutil")
    _require_modules(
        (
            "cge_bench.llm",
            "cge_bench.llm.hardware",
            "cge_bench.llm.hf_hub",
            "cge_bench.llm.prober",
            "cge_bench.llm.store",
        ),
        "cge_bench.llm",
    )


@pytest.fixture()
def require_runner(require_cge_bench: None) -> None:
    pytest.importorskip("pydantic")
    pytest.importorskip("psutil")
    _require_modules(
        ("cge_bench.runner", "cge_bench.runner.executor", "cge_bench.runner.storage"),
        "cge_bench.runner",
    )


@pytest.fixture()
def require_reporting(require_cge_bench: None) -> None:
    pytest.importorskip("pydantic")
    pytest.importorskip("psutil")
    _require_modules(
        (
            "cge_bench.reporting",
            "cge_bench.reporting.analyzer",
            "cge_bench.reporting.exporter",
            "cge_bench.reporting.github_upload",
        ),
        "cge_bench.reporting",
    )


@pytest.fixture()
def require_server(require_cge_bench: None) -> None:
    _require_modules(("cge_bench.server", "cge_bench.server.app"), "cge_bench.server")


@pytest.fixture()
def require_cli(require_cge_bench: None) -> None:
    pytest.importorskip("pydantic")
    pytest.importorskip("psutil")
    _require_modules(("cge_bench.cli",), "cge_bench.cli")


@pytest.fixture()
def require_installer_script(repo_root: Path) -> Path:
    script = repo_root / "cge_bench" / "install.sh"
    if not script.is_file():
        pytest.skip(f"Installer script not present yet: {script}")
    return script


@pytest.fixture()
def require_server_deps() -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    pytest.importorskip("pydantic")
    pytest.importorskip("psutil")


@pytest.fixture()
def require_hf_deps() -> None:
    pytest.importorskip("huggingface_hub")
    pytest.importorskip("transformers")
    pytest.importorskip("torch")


@pytest.fixture()
def live_model_guard(request: pytest.FixtureRequest) -> None:
    enabled = bool(request.config.getoption("--run-live")) or os.getenv("CGE_E2E_LIVE_MODEL") == "1"
    if not enabled:
        pytest.skip("live HF model test skipped; pass --run-live or set CGE_E2E_LIVE_MODEL=1")


@pytest.fixture()
def installer_guard(request: pytest.FixtureRequest, require_installer_script: Path) -> Path:
    enabled = bool(request.config.getoption("--run-installer")) or os.getenv("CGE_E2E_INSTALLER") == "1"
    if not enabled:
        pytest.skip("installer E2E test skipped; pass --run-installer or set CGE_E2E_INSTALLER=1")
    return require_installer_script


# ---------------------------------------------------------------------------
# Loopback mock server fixtures
# ---------------------------------------------------------------------------
@pytest.fixture()
def mock_github() -> Iterator[mock_servers.MockGitHubServer]:
    server = mock_servers.MockGitHubServer()
    server.start()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture()
def mock_openai() -> Iterator[mock_servers.MockOpenAIAPIServer]:
    server = mock_servers.MockOpenAIAPIServer()
    server.start()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture()
def mock_hf_hub() -> Iterator[mock_servers.MockHFHubServer]:
    server = mock_servers.MockHFHubServer()
    server.start()
    try:
        yield server
    finally:
        server.stop()


# ---------------------------------------------------------------------------
# cge-bench FastAPI server subprocess fixtures
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class CgeServerHandle:
    """Handle to a running ``cge-bench serve`` subprocess."""

    base_url: str
    host: str
    port: int
    process: subprocess.Popen[bytes]
    env: dict[str, str]
    log_path: Path

    def read_logs(self) -> str:
        if self.log_path.is_file():
            return self.log_path.read_text(encoding="utf-8", errors="replace")
        return ""

    def stop(self, timeout: float = 5.0) -> None:
        if self.process.poll() is not None:
            return
        self.process.terminate()
        try:
            self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=5.0)


@pytest.fixture()
def start_cge_server(
    require_server: None,
    require_cli: None,
    require_server_deps: None,
    isolated_env: dict[str, str],
    repo_root: Path,
    tmp_path: Path,
    e2e_timeout: int,
) -> Iterator[Callable[..., CgeServerHandle]]:
    """Factory fixture spawning isolated ``python -m cge_bench.cli serve`` instances."""
    handles: list[CgeServerHandle] = []

    def _start(
        env_overrides: Mapping[str, str | None] | None = None,
        *,
        port: int | None = None,
        extra_args: Sequence[str] = (),
        wait_ready: bool = True,
        ready_timeout: float | None = None,
    ) -> CgeServerHandle:
        chosen_port = int(port) if port is not None else helpers.free_port()
        host = "127.0.0.1"
        env = dict(isolated_env)
        if env_overrides:
            for key, value in env_overrides.items():
                if value is None:
                    env.pop(key, None)
                else:
                    env[key] = str(value)

        log_path = tmp_path / f"cge_server_{len(handles)}_{chosen_port}.log"
        log_fh = log_path.open("wb")
        cmd = [
            sys.executable,
            "-m",
            "cge_bench.cli",
            "serve",
            "--host",
            host,
            "--port",
            str(chosen_port),
            "--no-browser",
            *extra_args,
        ]
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(repo_root),
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
            )
        finally:
            log_fh.close()

        handle = CgeServerHandle(
            base_url=f"http://{host}:{chosen_port}",
            host=host,
            port=chosen_port,
            process=proc,
            env=env,
            log_path=log_path,
        )
        handles.append(handle)

        if wait_ready:
            wait_sec = float(ready_timeout) if ready_timeout is not None else float(min(30, e2e_timeout))
            try:
                helpers.wait_for_http(f"{handle.base_url}/api/health", timeout=wait_sec, process=proc)
            except Exception as exc:
                logs = handle.read_logs()[-2000:]
                handle.stop()
                raise RuntimeError(f"Failed starting cge-bench server at {handle.base_url}: {exc}\nLogs:\n{logs}") from exc
        return handle

    try:
        yield _start
    finally:
        for handle in reversed(handles):
            handle.stop()


@pytest.fixture()
def cge_server(start_cge_server: Callable[..., CgeServerHandle]) -> CgeServerHandle:
    """Default running ``cge-bench`` server bound to ``127.0.0.1`` with ``isolated_env``."""
    return start_cge_server()


# ---------------------------------------------------------------------------
# Playwright browser & diagnostic-tracking page fixtures
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class BrowserPageSession:
    """Playwright ``Page`` plus captured console, page, network, CDN, and dialog diagnostics."""

    page: Any
    context: Any
    console_errors: list[str]
    page_errors: list[str]
    failed_requests: list[str]
    external_requests: list[str]
    dialogs: list[str]

    def assert_clean(
        self,
        *,
        allow_console_errors: bool = False,
        allow_failed_requests: bool = False,
        allow_external_requests: bool = False,
        allow_dialogs: bool = False,
    ) -> None:
        problems: list[str] = []
        if not allow_console_errors and self.console_errors:
            problems.append(f"console_errors={self.console_errors}")
        if self.page_errors:
            problems.append(f"page_errors={self.page_errors}")
        if not allow_failed_requests and self.failed_requests:
            problems.append(f"failed_requests={self.failed_requests}")
        if not allow_external_requests and self.external_requests:
            problems.append(f"external_requests={self.external_requests}")
        if not allow_dialogs and self.dialogs:
            problems.append(f"dialogs={self.dialogs}")
        if problems:
            raise AssertionError("Browser diagnostics not clean: " + "; ".join(problems))


@pytest.fixture(scope="session")
def playwright_browser() -> Iterator[Any]:
    """Session-scoped headless Chromium browser (skips cleanly if Playwright or Chromium is absent)."""
    if "PLAYWRIGHT_BROWSERS_PATH" not in os.environ and Path(_DEFAULT_PLAYWRIGHT_BROWSERS_PATH).is_dir():
        os.environ["PLAYWRIGHT_BROWSERS_PATH"] = _DEFAULT_PLAYWRIGHT_BROWSERS_PATH

    pw_sync = pytest.importorskip("playwright.sync_api")
    pw = pw_sync.sync_playwright().start()
    browser = None
    try:
        try:
            browser = pw.chromium.launch(headless=True)
        except Exception as exc:
            pytest.skip(f"Playwright Chromium unavailable: {exc}")
        yield browser
    finally:
        if browser is not None:
            browser.close()
        pw.stop()


@pytest.fixture()
def browser_page(playwright_browser: Any, e2e_timeout: int) -> Iterator[BrowserPageSession]:
    """Function-scoped browser page blocking non-loopback requests and tracking UI errors."""
    context = playwright_browser.new_context(viewport={"width": 1440, "height": 900})
    context.set_default_timeout(min(30_000, max(10_000, e2e_timeout * 1000)))

    console_errors: list[str] = []
    page_errors: list[str] = []
    failed_requests: list[str] = []
    external_requests: list[str] = []
    dialogs: list[str] = []

    def _route_handler(route: Any) -> None:
        url = route.request.url
        if helpers.is_localhost_url(url):
            route.continue_()
        else:
            external_requests.append(url)
            route.abort("blockedbyclient")

    context.route("**/*", _route_handler)
    page = context.new_page()

    def _on_console(msg: Any) -> None:
        if msg.type == "error":
            console_errors.append(msg.text)

    def _on_pageerror(err: Any) -> None:
        page_errors.append(str(err))

    def _on_requestfailed(req: Any) -> None:
        failure = req.failure
        reason = failure if isinstance(failure, str) else getattr(failure, "error_text", str(failure))
        if req.url not in external_requests:
            failed_requests.append(f"{req.method} {req.url} ({reason})")

    def _on_dialog(dialog: Any) -> None:
        dialogs.append(f"{dialog.type}: {dialog.message}")
        dialog.dismiss()

    page.on("console", _on_console)
    page.on("pageerror", _on_pageerror)
    page.on("requestfailed", _on_requestfailed)
    page.on("dialog", _on_dialog)

    session = BrowserPageSession(
        page=page,
        context=context,
        console_errors=console_errors,
        page_errors=page_errors,
        failed_requests=failed_requests,
        external_requests=external_requests,
        dialogs=dialogs,
    )
    try:
        yield session
    finally:
        context.close()


# ---------------------------------------------------------------------------
# Synthetic HF model directory factory
# ---------------------------------------------------------------------------
@pytest.fixture()
def synthetic_hf_model_dir(tmp_path: Path) -> Callable[..., Path]:
    """Factory creating tiny synthetic CausalLM dirs under ``tmp_path``."""
    counter = 0

    def _create(
        name: str | None = None,
        *,
        arch: str = "llama",
        num_layers: int = 2,
        hidden_size: int = 32,
        vocab_size: int = 64,
        intermediate_size: int = 64,
        num_heads: int = 2,
        include_weights: bool = True,
        weights_format: str = "safetensors",
        tokenizer_valid: bool = True,
    ) -> Path:
        nonlocal counter
        counter += 1
        dir_name = name or f"synth_{arch}_{counter}"
        if include_weights and weights_format != "config_only":
            if not _module_available("torch"):
                pytest.skip("torch not available for synthetic HF weights")
            if arch not in ("custom_blocks", "blocks") and not _module_available("transformers"):
                pytest.skip("transformers not available for synthetic HF weights")
            if weights_format == "safetensors" and not _module_available("safetensors"):
                pytest.skip("safetensors not available for synthetic HF weights")
        target = tmp_path / "synth_hf" / dir_name
        return helpers.create_synthetic_hf_dir(
            target,
            arch=arch,
            num_layers=num_layers,
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            intermediate_size=intermediate_size,
            num_heads=num_heads,
            include_weights=include_weights,
            weights_format=weights_format,
            tokenizer_valid=tokenizer_valid,
        )

    return _create


# ---------------------------------------------------------------------------
# Repository SHA-256 lock snapshot guard
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class RepoLockGuard:
    """Pre-test SHA-256 snapshot with on-demand and automatic teardown drift checking."""

    snapshot: dict[str, str]
    repo_root: Path
    captured_at: float

    def verify(self) -> None:
        mismatches = helpers.verify_repo_locks(self.snapshot, repo_root=self.repo_root)
        if mismatches:
            raise AssertionError("Repository SHA-256 lock drift detected:\n" + "\n".join(mismatches))


@pytest.fixture()
def repo_lock_snapshot(repo_root: Path) -> Iterator[RepoLockGuard]:
    """Snapshot locked scripts, reports, and all 19 Evidence Graph pairs; assert zero drift on teardown."""
    guard = RepoLockGuard(
        snapshot=helpers.snapshot_repo_locks(repo_root=repo_root),
        repo_root=repo_root,
        captured_at=time.time(),
    )
    yield guard
    guard.verify()
