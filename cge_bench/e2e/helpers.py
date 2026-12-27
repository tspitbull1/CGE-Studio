"""100% stdlib helper utilities for cge-bench opaque-box E2E tests.

Zero module-level imports of non-stdlib packages so repo-wide CI collection
succeeds cleanly on minimal CPU-only runners.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import os
import re
import socket
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

CLEARED_GITHUB_ENV_VARS: tuple[str, ...] = (
    "GH_TOKEN",
    "GITHUB_TOKEN",
    "GH_ENTERPRISE_TOKEN",
    "GITHUB_ENTERPRISE_TOKEN",
    "GITHUB_TOKEN_FILE",
)

# Canonical locked SHA-256 baseline at HEAD b815253 (TEST_INFRA.md Section 5).
DEFAULT_LOCKED_FILES: dict[str, str] = {
    "scripts/fgl_protocol.py": "96375b45577d4b285a368a75213d221022f272a82b374eb17ad779623d305476",
    "scripts/stage28_protocol.py": "256633f19f94bb4fcee945ccfbc07a5ba6d6c77a4852738c659af464bc12b6a1",
    "reports/atg/Stage18_ATG180_Reproduction.json": "0b9cdf7dd8671642fbd5f1019d626469aadd75b4612874182ac830fade95f001",
    "reports/audit/Research_Evidence_Graph.json": "f8602b6adeee701c12a7816e8bae3d56c8d8cdea70ce5354de16aae25361ca3b",
    "reports/audit/experiment_registry.json": "a7a2ee494e509cf8024598b99643aeb72fec23b757799521083e2a08ab14bd93",
}

SYNTHETIC_ARCH_SPECS: dict[str, dict[str, str]] = {
    "llama": {
        "model_type": "llama",
        "architectures": "LlamaForCausalLM",
        "block_accessor": "model.layers",
        "norm_type": "RMSNorm",
        "ffn_down_path": "mlp.down_proj",
    },
    "gpt2": {
        "model_type": "gpt2",
        "architectures": "GPT2LMHeadModel",
        "block_accessor": "transformer.h",
        "norm_type": "LayerNorm",
        "ffn_down_path": "mlp.c_proj",
    },
    "gpt_neox": {
        "model_type": "gpt_neox",
        "architectures": "GPTNeoXForCausalLM",
        "block_accessor": "gpt_neox.layers",
        "norm_type": "LayerNorm",
        "ffn_down_path": "mlp.dense_4h_to_h",
    },
    "opt": {
        "model_type": "opt",
        "architectures": "OPTForCausalLM",
        "block_accessor": "model.decoder.layers",
        "norm_type": "LayerNorm",
        "ffn_down_path": "fc2",
    },
    "custom_blocks": {
        "model_type": "custom_blocks",
        "architectures": "CustomBlocksForCausalLM",
        "block_accessor": "blocks",
        "norm_type": "LayerNorm",
        "ffn_down_path": "mlp.down_proj",
    },
}

_SAFE_TESTID_RE = re.compile(r"[^a-zA-Z0-9_.-]")
_CSS_IMPORT_RE = re.compile(r"@import\s+(?:url\(\s*)?['\"]?([^'\"\s\);]+)", re.IGNORECASE)
_CSS_URL_RE = re.compile(r"url\(\s*['\"]?([^'\"\)]+)['\"]?\s*\)", re.IGNORECASE)
_RAW_SCRIPT_TAG_RE = re.compile(r"<\s*script\b", re.IGNORECASE)


def sanitize_testid(raw: str) -> str:
    """Normalize dynamic identifiers for ``data-testid`` selectors."""
    normalized = str(raw).replace("/", "__").replace(":", "__")
    return _SAFE_TESTID_RE.sub("-", normalized)


def free_port() -> int:
    """Reserve and return an available ephemeral TCP port on ``127.0.0.1``."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        return int(sock.getsockname()[1])


def is_localhost_url(url: str) -> bool:
    """Return True iff ``url`` uses a loopback host (or relative/data/blob URL)."""
    stripped = url.strip()
    if not stripped:
        return True
    lower = stripped.lower()
    if lower.startswith(("data:", "blob:", "about:", "#", "mailto:")):
        return True
    if stripped.startswith("//"):
        parsed = urllib.parse.urlsplit("http:" + stripped)
        return (parsed.hostname or "").lower() in LOOPBACK_HOSTS
    parsed = urllib.parse.urlsplit(stripped)
    if not parsed.scheme and not parsed.netloc:
        return True
    return (parsed.hostname or "").lower() in LOOPBACK_HOSTS


@dataclasses.dataclass(frozen=True)
class HttpResponse:
    """Structured HTTP response returned by :func:`http_request` without throwing on 4xx/5xx."""

    status: int
    headers: dict[str, str]
    body_bytes: bytes
    url: str

    @property
    def text(self) -> str:
        return self.body_bytes.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.body_bytes.decode("utf-8"))

    def header(self, name: str, default: str | None = None) -> str | None:
        target = name.lower()
        for key, value in self.headers.items():
            if key.lower() == target:
                return value
        return default


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Prevents following unexpected or external HTTP redirects."""

    def __init__(self, allow_loopback_redirects: bool = False) -> None:
        super().__init__()
        self._allow_loopback = allow_loopback_redirects

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        if self._allow_loopback and is_localhost_url(newurl):
            return super().redirect_request(req, fp, code, msg, headers, newurl)
        return None


def http_request(
    method: str,
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    json_body: Any = None,
    data: bytes | None = None,
    timeout: float = 30.0,
    allow_loopback_redirects: bool = False,
) -> HttpResponse:
    """Perform an HTTP request via stdlib ``urllib.request``.

    Always bypasses proxies for loopback URLs, never follows external redirects,
    and returns ``HttpResponse`` on 4xx/5xx errors so callers can assert status codes cleanly.
    """
    if json_body is not None and data is not None:
        raise ValueError("Pass either json_body or data, not both")

    req_headers: dict[str, str] = {str(k): str(v) for k, v in (headers or {}).items()}
    payload: bytes | None = data
    if json_body is not None:
        payload = json.dumps(json_body).encode("utf-8")
        if not any(k.lower() == "content-type" for k in req_headers):
            req_headers["Content-Type"] = "application/json"

    req = urllib.request.Request(
        url=url,
        data=payload,
        headers=req_headers,
        method=method.upper(),
    )

    handlers: list[Any] = [_SafeRedirectHandler(allow_loopback_redirects=allow_loopback_redirects)]
    if is_localhost_url(url):
        handlers.append(urllib.request.ProxyHandler({}))
    opener = urllib.request.build_opener(*handlers)

    try:
        with opener.open(req, timeout=timeout) as resp:
            body = resp.read()
            resp_headers = {k: v for k, v in resp.headers.items()}
            return HttpResponse(
                status=int(resp.getcode()),
                headers=resp_headers,
                body_bytes=body,
                url=resp.geturl(),
            )
    except urllib.error.HTTPError as exc:
        body = exc.read()
        resp_headers = {k: v for k, v in exc.headers.items()} if exc.headers else {}
        return HttpResponse(
            status=int(exc.code),
            headers=resp_headers,
            body_bytes=body,
            url=exc.geturl() or url,
        )


def wait_for_http(
    url: str,
    *,
    timeout: float = 20.0,
    interval: float = 0.2,
    process: subprocess.Popen[Any] | None = None,
    expected_status: int = 200,
) -> HttpResponse:
    """Poll ``url`` until ``expected_status`` is returned or ``timeout`` elapses."""
    deadline = time.monotonic() + timeout
    last_error: str = "no attempt made"
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"Server process exited early with code {process.returncode} while waiting for {url}")
        try:
            resp = http_request("GET", url, timeout=min(2.0, max(0.5, deadline - time.monotonic())))
            if resp.status == expected_status:
                return resp
            last_error = f"HTTP {resp.status}: {resp.text[:200]}"
        except OSError as exc:
            last_error = repr(exc)
        time.sleep(interval)
    raise TimeoutError(f"Timed out waiting for {url} (expected HTTP {expected_status}); last={last_error}")


@dataclasses.dataclass(frozen=True)
class SSEEvent:
    """Parsed Server-Sent Event frame."""

    event: str
    data: str
    id: str | None = None
    retry: int | None = None

    def json(self) -> Any:
        return json.loads(self.data)


def parse_sse_stream(lines: Iterable[str]) -> list[SSEEvent]:
    """Parse SSE text lines into structured :class:`SSEEvent` frames."""
    events: list[SSEEvent] = []
    event_type: str = "message"
    data_lines: list[str] = []
    event_id: str | None = None
    retry_ms: int | None = None

    def _flush() -> None:
        nonlocal event_type, data_lines, event_id, retry_ms
        if data_lines:
            events.append(
                SSEEvent(
                    event=event_type,
                    data="\n".join(data_lines),
                    id=event_id,
                    retry=retry_ms,
                )
            )
        event_type = "message"
        data_lines = []
        event_id = None
        retry_ms = None

    for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        if line == "":
            _flush()
            continue
        if line.startswith(":"):
            continue
        if ":" in line:
            field, value = line.split(":", 1)
            if value.startswith(" "):
                value = value[1:]
        else:
            field, value = line, ""

        if field == "event":
            event_type = value or "message"
        elif field == "data":
            data_lines.append(value)
        elif field == "id":
            if "\x00" not in value:
                event_id = value
        elif field == "retry":
            if value.isdigit():
                retry_ms = int(value)

    return events


def read_sse_events(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = 30.0,
    max_events: int | None = None,
    stop_events: set[str] | None = None,
    stop_predicate: Callable[[SSEEvent], bool] | None = None,
) -> list[SSEEvent]:
    """Stream and parse SSE frames from ``url`` until EOF, stop condition, or timeout."""
    req_headers: dict[str, str] = {"Accept": "text/event-stream"}
    for k, v in (headers or {}).items():
        req_headers[str(k)] = str(v)

    req = urllib.request.Request(url=url, headers=req_headers, method="GET")
    handlers: list[Any] = [_SafeRedirectHandler(allow_loopback_redirects=False)]
    if is_localhost_url(url):
        handlers.append(urllib.request.ProxyHandler({}))
    opener = urllib.request.build_opener(*handlers)

    events: list[SSEEvent] = []
    event_type = "message"
    data_lines: list[str] = []
    event_id: str | None = None
    retry_ms: int | None = None
    deadline = time.monotonic() + timeout

    def _emit_if_ready() -> SSEEvent | None:
        nonlocal event_type, data_lines, event_id, retry_ms
        if not data_lines:
            event_type = "message"
            event_id = None
            retry_ms = None
            return None
        ev = SSEEvent(event=event_type, data="\n".join(data_lines), id=event_id, retry=retry_ms)
        event_type = "message"
        data_lines = []
        event_id = None
        retry_ms = None
        events.append(ev)
        return ev

    try:
        with opener.open(req, timeout=timeout) as resp:
            while time.monotonic() < deadline:
                try:
                    raw = resp.readline()
                except (TimeoutError, socket.timeout):
                    break
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if line == "":
                    ev = _emit_if_ready()
                    if ev is not None:
                        if stop_events and ev.event in stop_events:
                            break
                        if stop_predicate and stop_predicate(ev):
                            break
                        if max_events is not None and len(events) >= max_events:
                            break
                    continue
                if line.startswith(":"):
                    continue
                if ":" in line:
                    field, value = line.split(":", 1)
                    if value.startswith(" "):
                        value = value[1:]
                else:
                    field, value = line, ""

                if field == "event":
                    event_type = value or "message"
                elif field == "data":
                    data_lines.append(value)
                elif field == "id":
                    if "\x00" not in value:
                        event_id = value
                elif field == "retry" and value.isdigit():
                    retry_ms = int(value)
    except (TimeoutError, socket.timeout):
        pass

    return events


def build_isolated_env(
    base_dir: Path,
    *,
    repo_root: Path | None = None,
    extra_env: Mapping[str, str | None] | None = None,
    base_env: Mapping[str, str] | None = None,
    stub_gh_message: str = "gh disabled by e2e isolation",
) -> dict[str, str]:
    """Create an isolated XDG environment with host ``gh`` and GitHub tokens blocked."""
    resolved_repo = Path(repo_root) if repo_root is not None else REPO_ROOT
    env = dict(os.environ if base_env is None else base_env)

    xdg_data = base_dir / "xdg_data"
    xdg_cache = base_dir / "xdg_cache"
    xdg_config = base_dir / "xdg_config"
    cge_home = base_dir / "cge_bench_home"
    hf_home = base_dir / "hf_home"
    empty_gh = base_dir / "empty_gh"
    stub_bin = base_dir / "stub_bin"

    for d in (xdg_data, xdg_cache, xdg_config, cge_home, hf_home, empty_gh, stub_bin):
        d.mkdir(parents=True, exist_ok=True)

    gh_stub = stub_bin / "gh"
    safe_msg = stub_gh_message.replace("'", "'\"'\"'")
    gh_stub.write_text(f"#!/usr/bin/env bash\necho '{safe_msg}' >&2\nexit 1\n", encoding="utf-8")
    gh_stub.chmod(gh_stub.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    for var in CLEARED_GITHUB_ENV_VARS:
        env.pop(var, None)

    existing_path = env.get("PATH", "")
    env["PATH"] = f"{stub_bin}{os.pathsep}{existing_path}" if existing_path else str(stub_bin)
    env["GH_CONFIG_DIR"] = str(empty_gh)
    env["XDG_DATA_HOME"] = str(xdg_data)
    env["XDG_CACHE_HOME"] = str(xdg_cache)
    env["XDG_CONFIG_HOME"] = str(xdg_config)
    env["CGE_BENCH_HOME"] = str(cge_home)
    env["HF_HOME"] = str(hf_home)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"

    existing_pythonpath = env.get("PYTHONPATH", "")
    repo_str = str(resolved_repo)
    if existing_pythonpath:
        parts = existing_pythonpath.split(os.pathsep)
        if repo_str not in parts:
            env["PYTHONPATH"] = f"{repo_str}{os.pathsep}{existing_pythonpath}"
    else:
        env["PYTHONPATH"] = repo_str

    if extra_env:
        for key, value in extra_env.items():
            if value is None:
                env.pop(key, None)
            else:
                env[key] = str(value)

    return env


def run_cli(
    args: Sequence[str],
    *,
    env: Mapping[str, str],
    cwd: Path | None = None,
    timeout: float = 60.0,
    executable: str | None = None,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run ``cge-bench`` CLI (or ``python -m cge_bench.cli``) with safe timeout and env."""
    cmd = [executable, *args] if executable else [sys.executable, "-m", "cge_bench.cli", *args]
    return subprocess.run(
        cmd,
        cwd=str(cwd or REPO_ROOT),
        env=dict(env),
        input=input_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def _minimal_tokenizer_json(vocab_size: int) -> dict[str, Any]:
    specials = ["<unk>", "<s>", "</s>", "<pad>"]
    vocab: dict[str, int] = {}
    for idx, tok in enumerate(specials):
        if idx < vocab_size:
            vocab[tok] = idx
    for idx in range(len(vocab), vocab_size):
        vocab[f"tok{idx}"] = idx
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": idx, "content": tok, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
            for idx, tok in enumerate(specials)
            if idx < vocab_size
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"},
    }


def _build_config_dict(
    arch: str,
    *,
    num_layers: int,
    hidden_size: int,
    vocab_size: int,
    intermediate_size: int,
    num_heads: int,
) -> dict[str, Any]:
    spec = SYNTHETIC_ARCH_SPECS[arch]
    if arch == "gpt2":
        return {
            "architectures": [spec["architectures"]],
            "model_type": "gpt2",
            "vocab_size": vocab_size,
            "n_positions": 64,
            "n_ctx": 64,
            "n_embd": hidden_size,
            "n_layer": num_layers,
            "n_head": num_heads,
            "n_inner": intermediate_size,
            "activation_function": "gelu_new",
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 3,
        }
    if arch == "llama":
        return {
            "architectures": [spec["architectures"]],
            "model_type": "llama",
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_hidden_layers": num_layers,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_heads,
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 3,
        }
    if arch == "gpt_neox":
        return {
            "architectures": [spec["architectures"]],
            "model_type": "gpt_neox",
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_hidden_layers": num_layers,
            "num_attention_heads": num_heads,
            "max_position_embeddings": 64,
            "rotary_pct": 0.25,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 3,
        }
    if arch == "opt":
        return {
            "architectures": [spec["architectures"]],
            "model_type": "opt",
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "ffn_dim": intermediate_size,
            "num_hidden_layers": num_layers,
            "num_attention_heads": num_heads,
            "word_embed_proj_dim": hidden_size,
            "max_position_embeddings": 64,
            "do_layer_norm_before": True,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 3,
        }
    return {
        "architectures": [spec["architectures"]],
        "model_type": "custom_blocks",
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "max_position_embeddings": 64,
    }


def create_synthetic_hf_dir(
    target_dir: Path,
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
    """Build a tiny synthetic CausalLM directory under ``target_dir`` (intended for ``tmp_path``).

    Supports ``llama`` (``model.layers``), ``gpt2`` (``transformer.h``),
    ``gpt_neox`` (``gpt_neox.layers``), ``opt`` (``model.decoder.layers``),
    and ``custom_blocks``/``blocks`` (``blocks``).
    """
    normalized_arch = "custom_blocks" if arch == "blocks" else arch
    if normalized_arch not in SYNTHETIC_ARCH_SPECS:
        raise ValueError(f"Unsupported synthetic arch {arch!r}; expected one of {sorted(SYNTHETIC_ARCH_SPECS)} or 'blocks'")
    if hidden_size % num_heads != 0:
        raise ValueError(f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})")
    if weights_format not in ("safetensors", "pytorch", "config_only"):
        raise ValueError(f"Unsupported weights_format {weights_format!r}")

    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    config_dict = _build_config_dict(
        normalized_arch,
        num_layers=num_layers,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        intermediate_size=intermediate_size,
        num_heads=num_heads,
    )
    (target_dir / "config.json").write_text(json.dumps(config_dict, indent=2), encoding="utf-8")

    if tokenizer_valid:
        tok_json = _minimal_tokenizer_json(vocab_size)
        (target_dir / "tokenizer.json").write_text(json.dumps(tok_json, indent=2), encoding="utf-8")
        (target_dir / "tokenizer_config.json").write_text(
            json.dumps(
                {
                    "tokenizer_class": "PreTrainedTokenizerFast",
                    "unk_token": "<unk>",
                    "bos_token": "<s>",
                    "eos_token": "</s>",
                    "pad_token": "<pad>",
                    "model_max_length": 64,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    should_write_weights = include_weights and weights_format != "config_only"
    if not should_write_weights:
        return target_dir

    if importlib.util.find_spec("torch") is None:
        raise RuntimeError("torch is required when include_weights=True")
    import torch  # noqa: PLC0415

    torch.manual_seed(0)
    if normalized_arch == "custom_blocks":
        tensors: dict[str, Any] = {
            "embed.weight": torch.randn(vocab_size, hidden_size) * 0.02,
            "lm_head.weight": torch.randn(vocab_size, hidden_size) * 0.02,
        }
        for layer_idx in range(num_layers):
            tensors[f"blocks.{layer_idx}.ln.weight"] = torch.ones(hidden_size)
            tensors[f"blocks.{layer_idx}.mlp.down_proj.weight"] = torch.randn(hidden_size, intermediate_size) * 0.02
        if weights_format == "safetensors":
            if importlib.util.find_spec("safetensors") is None:
                raise RuntimeError("safetensors is required for weights_format='safetensors'")
            from safetensors.torch import save_file  # noqa: PLC0415

            save_file(tensors, str(target_dir / "model.safetensors"))
        else:
            torch.save(tensors, str(target_dir / "pytorch_model.bin"))
        return target_dir

    if importlib.util.find_spec("transformers") is None:
        raise RuntimeError("transformers is required when include_weights=True for standard HF architectures")
    import transformers  # noqa: PLC0415

    if normalized_arch == "llama":
        cfg = transformers.LlamaConfig(**{k: v for k, v in config_dict.items() if k != "architectures"})
        model = transformers.LlamaForCausalLM(cfg)
    elif normalized_arch == "gpt2":
        cfg = transformers.GPT2Config(**{k: v for k, v in config_dict.items() if k != "architectures"})
        model = transformers.GPT2LMHeadModel(cfg)
    elif normalized_arch == "gpt_neox":
        cfg = transformers.GPTNeoXConfig(**{k: v for k, v in config_dict.items() if k != "architectures"})
        model = transformers.GPTNeoXForCausalLM(cfg)
    else:
        cfg = transformers.OPTConfig(**{k: v for k, v in config_dict.items() if k != "architectures"})
        model = transformers.OPTForCausalLM(cfg)

    use_safe = weights_format == "safetensors"
    if use_safe and importlib.util.find_spec("safetensors") is None:
        raise RuntimeError("safetensors is required for weights_format='safetensors'")
    model.save_pretrained(str(target_dir), safe_serialization=use_safe)
    return target_dir


def create_dummy_pt_file(path: Path, *, valid_torch_state: bool = False, corrupt: bool = False) -> Path:
    """Create a synthetic ``.pt`` file under ``path`` (intended for ``tmp_path``)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if corrupt:
        target.write_bytes(b"not-a-valid-pytorch-checkpoint\x00\xff\xfe")
        return target
    if not valid_torch_state:
        target.write_bytes(b"")
        return target
    if importlib.util.find_spec("torch") is None:
        raise RuntimeError("torch is required for valid_torch_state=True")
    import torch  # noqa: PLC0415

    torch.save({"model_state_dict": {"weight": torch.zeros(2, 2)}}, str(target))
    return target


def compute_sha256(path: Path) -> str:
    """Return lowercase hex SHA-256 digest for ``path``."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_repo_locks(repo_root: Path | None = None, *, extra_files: Sequence[str] = ()) -> dict[str, str]:
    """Capture SHA-256 hashes of all canonical locked files and Evidence Graph pairs."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    rel_paths: set[str] = set(DEFAULT_LOCKED_FILES.keys()) | set(extra_files)

    graph_path = root / "reports" / "audit" / "Research_Evidence_Graph.json"
    if graph_path.is_file():
        graph = json.loads(graph_path.read_text(encoding="utf-8"))
        for item in graph.get("hypothesis_registry", []):
            if item.get("script"):
                rel_paths.add(str(item["script"]))
            if item.get("report"):
                rel_paths.add(str(item["report"]))

    snapshot: dict[str, str] = {}
    for rel in sorted(rel_paths):
        full = root / rel
        snapshot[rel] = compute_sha256(full) if full.is_file() else "__MISSING__"
    return snapshot


def verify_repo_locks(snapshot: Mapping[str, str], repo_root: Path | None = None) -> list[str]:
    """Compare current on-disk SHA-256 hashes against ``snapshot``; return drift messages."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    mismatches: list[str] = []
    for rel, expected in sorted(snapshot.items()):
        full = root / rel
        if not full.is_file():
            if expected != "__MISSING__":
                mismatches.append(f"MISSING: {rel} (expected {expected})")
            continue
        actual = compute_sha256(full)
        if actual != expected:
            mismatches.append(f"DRIFT: {rel} (expected {expected}, got {actual})")
    return mismatches


def verify_evidence_graph_pairs(repo_root: Path | None = None) -> dict[str, Any]:
    """Independently verify every script+report SHA-256 pair in ``Research_Evidence_Graph.json``."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    graph_path = root / "reports" / "audit" / "Research_Evidence_Graph.json"
    data = json.loads(graph_path.read_text(encoding="utf-8"))

    mismatches: list[str] = []
    verdict_counts: dict[str, int] = {}
    registry = data.get("hypothesis_registry", [])
    for entry in registry:
        hyp_id = str(entry.get("id", "?"))
        verdict = str(entry.get("verdict", "UNKNOWN"))
        verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1

        for kind, path_key, sha_key in (
            ("script", "script", "script_sha256"),
            ("report", "report", "report_sha256"),
        ):
            rel = str(entry.get(path_key, ""))
            expected = str(entry.get(sha_key, ""))
            full = root / rel
            if not full.is_file():
                mismatches.append(f"{hyp_id} missing {kind}: {rel}")
            else:
                actual = compute_sha256(full)
                if actual != expected:
                    mismatches.append(f"{hyp_id} {kind} SHA mismatch on {rel}: expected {expected}, got {actual}")

    summary = data.get("auditor_summary", {})
    summary_ok = summary.get("status") == "PASS" and summary.get("errors") == []
    if not summary_ok:
        mismatches.append(f"auditor_summary not clean: {summary}")

    return {
        "ok": len(mismatches) == 0,
        "total_pairs": len(registry),
        "mismatches": mismatches,
        "verdict_counts": verdict_counts,
        "repo_version": data.get("repo_version"),
    }


class _ResourceURLParser(HTMLParser):
    """Extract resource-loading URLs (excluding benign ``<a href>`` navigation links)."""

    _RESOURCE_ATTRS: dict[str, tuple[str, ...]] = {
        "script": ("src",),
        "link": ("href",),
        "img": ("src", "srcset"),
        "iframe": ("src",),
        "embed": ("src",),
        "object": ("data",),
        "audio": ("src",),
        "video": ("src", "poster"),
        "source": ("src", "srcset"),
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.urls: list[str] = []
        self._in_style = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower_tag = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        for attr_name in self._RESOURCE_ATTRS.get(lower_tag, ()):
            raw_val = attr_map.get(attr_name, "").strip()
            if not raw_val:
                continue
            if attr_name == "srcset":
                for candidate in raw_val.split(","):
                    part = candidate.strip().split(" ", 1)[0].strip()
                    if part:
                        self.urls.append(part)
            else:
                self.urls.append(raw_val)
        if "style" in attr_map and attr_map["style"]:
            self._extract_css_urls(attr_map["style"])
        if lower_tag == "style":
            self._in_style = True

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "style":
            self._in_style = False

    def handle_data(self, data: str) -> None:
        if self._in_style:
            self._extract_css_urls(data)

    def _extract_css_urls(self, css_text: str) -> None:
        for match in _CSS_IMPORT_RE.findall(css_text):
            self.urls.append(match.strip())
        for match in _CSS_URL_RE.findall(css_text):
            self.urls.append(match.strip())


def find_external_urls_in_html(
    html: str,
    *,
    allowed_hosts: tuple[str, ...] = ("127.0.0.1", "localhost", "::1"),
) -> list[str]:
    """Return all external resource-loading URLs (script/link/img/@import/url(...)) in ``html``.

    Benign ``<a href="...">`` hyperlinks, ``data:`` URIs, relative paths, and loopback URLs
    matching ``allowed_hosts`` are ignored.
    """
    parser = _ResourceURLParser()
    parser.feed(html)
    parser.close()

    allowed = {h.lower() for h in allowed_hosts}
    external: list[str] = []
    for raw in parser.urls:
        cleaned = raw.strip()
        lower = cleaned.lower()
        if not cleaned or lower.startswith(("data:", "blob:", "about:", "#")):
            continue
        if cleaned.startswith("//"):
            parsed = urllib.parse.urlsplit("http:" + cleaned)
            host = (parsed.hostname or "").lower()
            if host not in allowed:
                external.append(cleaned)
            continue
        parsed = urllib.parse.urlsplit(cleaned)
        if parsed.scheme in ("http", "https"):
            host = (parsed.hostname or "").lower()
            if host not in allowed:
                external.append(cleaned)
    return external


_MD_JS_LINK_RE = re.compile(r"\]\(\s*javascript\s*:", re.IGNORECASE)


class _XSSProbeParser(HTMLParser):
    """Detect real unescaped ``<script>`` tags, ``on*`` handlers, and ``javascript:`` URIs."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.findings: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower_tag = tag.lower()
        if lower_tag == "script":
            self.findings.append("<script> tag")
        for name, value in attrs:
            lower_name = name.lower()
            if lower_name.startswith("on") and len(lower_name) > 2:
                self.findings.append(f"event handler attribute {lower_name!r} on <{lower_tag}>")
            if lower_name in ("href", "src", "action", "data", "formaction", "xlink:href") and value:
                stripped = value.strip().lower()
                if stripped.startswith("javascript:"):
                    self.findings.append(f"javascript: URI in {lower_name!r} on <{lower_tag}>")


def assert_no_raw_xss(
    text: str,
    *,
    payloads: Sequence[str] = (),
    allow_inline_script: bool = False,
) -> None:
    """Assert that ``text`` (HTML or Markdown) contains no unescaped XSS payloads."""
    lower = text.lower()
    for payload in payloads:
        if payload and payload.lower() in lower:
            raise AssertionError(f"Unescaped XSS payload found in output: {payload!r}")

    parser = _XSSProbeParser()
    parser.feed(text)
    parser.close()

    for finding in parser.findings:
        if allow_inline_script and finding == "<script> tag":
            continue
        raise AssertionError(f"Unescaped XSS construct found in output: {finding}")

    if not allow_inline_script and _RAW_SCRIPT_TAG_RE.search(text):
        raise AssertionError("Unescaped <script> tag found in output")
    if _MD_JS_LINK_RE.search(text):
        raise AssertionError("Unescaped markdown javascript: link found in output")


def assert_no_secret_leak(secret: str, *texts: str, label: str = "token") -> None:
    """Assert ``secret`` does not appear verbatim in any supplied text (never echoes secret)."""
    if not secret:
        return
    for idx, text in enumerate(texts):
        if text and secret in text:
            raise AssertionError(f"Secret {label!r} leaked in text artifact index {idx}")
