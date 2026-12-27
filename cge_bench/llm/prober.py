"""Capability probing for local HF directories, .pt checkpoints, and OpenAI/Ollama APIs."""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cge_bench.schemas import ModelKind, ModelPassport

ARCH_MAP: dict[str, tuple[str, str, str]] = {
    # model_type -> (block_accessor, norm_type, ffn_down_path)
    "llama": ("model.layers", "RMSNorm", "mlp.down_proj"),
    "qwen2": ("model.layers", "RMSNorm", "mlp.down_proj"),
    "qwen3": ("model.layers", "RMSNorm", "mlp.down_proj"),
    "mistral": ("model.layers", "RMSNorm", "mlp.down_proj"),
    "gemma": ("model.layers", "RMSNorm", "mlp.down_proj"),
    "gemma2": ("model.layers", "RMSNorm", "mlp.down_proj"),
    "phi": ("model.layers", "LayerNorm", "mlp.fc2"),
    "phi3": ("model.layers", "RMSNorm", "mlp.down_proj"),
    "smollm": ("model.layers", "RMSNorm", "mlp.down_proj"),
    "internlm2": ("model.layers", "RMSNorm", "feed_forward.w2"),
    "deepseek_v2": ("model.layers", "RMSNorm", "mlp.down_proj"),
    "gpt2": ("transformer.h", "LayerNorm", "mlp.c_proj"),
    "gptj": ("transformer.h", "LayerNorm", "mlp.fc_out"),
    "gpt_neox": ("gpt_neox.layers", "LayerNorm", "mlp.dense_4h_to_h"),
    "opt": ("model.decoder.layers", "LayerNorm", "fc2"),
    "bloom": ("transformer.h", "LayerNorm", "mlp.dense_4h_to_h"),
    "falcon": ("transformer.h", "LayerNorm", "mlp.dense_4h_to_h"),
    "custom_gpt": ("blocks", "LayerNorm", "mlp.c_proj"),
    "custom_blocks": ("blocks", "LayerNorm", "mlp.c_proj"),
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip()).strip("-._")
    return (cleaned[:64] or "model").lower()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _dir_size_mb(path: Path) -> float:
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return round(total / (1024**2), 2)


def detect_arch_profile(cfg: dict[str, Any]) -> tuple[str | None, str | None, str | None, str | None]:
    """Return ``(arch_class, block_accessor, norm_type, ffn_down_path)`` from HF config.json."""
    archs = cfg.get("architectures") or []
    arch_class = str(archs[0]) if isinstance(archs, list) and archs else cfg.get("model_type")
    model_type = str(cfg.get("model_type") or "").lower().strip()
    explicit_ba = cfg.get("block_accessor")
    if isinstance(explicit_ba, str) and explicit_ba.strip():
        return arch_class, explicit_ba.strip(), str(cfg.get("norm_type") or "LayerNorm"), str(cfg.get("ffn_down_path") or "mlp.down_proj")

    if model_type in ARCH_MAP:
        ba, norm, ffn = ARCH_MAP[model_type]
        return arch_class, ba, norm, ffn

    arch_low = str(arch_class or "").lower()
    for key, (ba, norm, ffn) in ARCH_MAP.items():
        if key in arch_low:
            return arch_class, ba, norm, ffn
    if "custom" in model_type or "blocks" in model_type:
        return arch_class, "blocks", "LayerNorm", "mlp.c_proj"

    return arch_class, "model.layers", "RMSNorm", "mlp.down_proj"


def _estimate_params_and_ram(cfg: dict[str, Any], size_mb: float) -> tuple[int | None, float]:
    n_layers = int(cfg.get("num_hidden_layers") or cfg.get("n_layer") or cfg.get("num_layers") or 0)
    hidden = int(cfg.get("hidden_size") or cfg.get("n_embd") or cfg.get("d_model") or 0)
    vocab = int(cfg.get("vocab_size") or 0)
    inter = int(cfg.get("intermediate_size") or cfg.get("n_inner") or (hidden * 4 if hidden else 0))

    params: int | None = None
    if n_layers > 0 and hidden > 0:
        emb = vocab * hidden
        per_layer = (4 * hidden * hidden) + (3 * hidden * inter if inter else 8 * hidden * hidden)
        params = int(emb + n_layers * per_layer)

    # Estimate FP32 CPU RAM (weights + ~35% activations/overhead), min 0.25 GB
    weight_gb = max(size_mb / 1024.0, (params * 4 / (1024**3)) if params else 0.2)
    est_ram = round(max(0.25, weight_gb * 1.35 + 0.2), 2)
    return params, est_ram


def probe_local_model(
    path: Path | str,
    display_name: str | None = None,
    *,
    kind: ModelKind | None = None,
    source_uri: str | None = None,
    model_id: str | None = None,
) -> ModelPassport:
    """Probe a local HF model directory, PyTorch ``.pt``/``.pth`` checkpoint, or ``.gguf`` file."""
    target = Path(path).expanduser().resolve()
    if not target.exists():
        raise FileNotFoundError(f"Model path does not exist: {target}")

    is_dir = target.is_dir()
    name = (display_name or target.name).strip() or target.name

    # Case 1: HuggingFace directory containing config.json
    if is_dir and (target / "config.json").is_file():
        cfg_path = target / "config.json"
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Invalid config.json in {target}: {exc}") from exc
        if not isinstance(cfg, dict):
            raise ValueError(f"config.json must be a JSON object in {target}")

        arch_class, block_accessor, norm_type, ffn_down = detect_arch_profile(cfg)
        num_layers = cfg.get("num_hidden_layers") or cfg.get("n_layer") or cfg.get("num_layers")
        hidden_size = cfg.get("hidden_size") or cfg.get("n_embd") or cfg.get("d_model")
        size_mb = _dir_size_mb(target)
        params, est_ram = _estimate_params_and_ram(cfg, size_mb)
        cfg_sha = _sha256_file(cfg_path)
        mid = model_id or f"hf:{_slugify(name)}-{cfg_sha[:8]}"
        low_name = f"{name} {target.name}".lower()
        is_gm = ("guppylm" in low_name or "morblm" in low_name) and bool(
            (target / "tokenizer.json").is_file() or str(cfg.get("model_type", "")).lower() == "custom_gpt"
        )

        return ModelPassport(
            model_id=mid,
            display_name=name,
            kind=kind or ModelKind.HF_LOCAL,
            source_uri=source_uri or str(target),
            local_path=str(target),
            arch_class=arch_class,
            block_accessor=block_accessor,
            num_layers=int(num_layers) if isinstance(num_layers, (int, float)) else None,
            hidden_size=int(hidden_size) if isinstance(hidden_size, (int, float)) else None,
            norm_type=norm_type,
            ffn_down_path=ffn_down,
            dtype=str(cfg.get("torch_dtype") or "float32"),
            params_count=params,
            size_mb=size_mb,
            est_ram_gb=est_ram,
            supports_hooks=True,
            supports_hidden_states=True,
            supports_logits=True,
            supports_gradients=True,
            supports_generation=True,
            black_box_only=False,
            is_guppy_or_morb=is_gm,
            config_sha256=cfg_sha,
            probe_status="ok",
            registered_at=_now_iso(),
        )

    # Case 2: Local PyTorch checkpoint (.pt / .pth)
    if target.is_file() and target.suffix.lower() in (".pt", ".pth"):
        raw_size = target.stat().st_size
        if raw_size <= 0:
            raise ValueError(f"Empty checkpoint file rejected: {target}")
        try:
            import torch  # type: ignore

            torch.load(str(target), map_location="cpu", weights_only=True)
        except ImportError:
            import zipfile

            if not zipfile.is_zipfile(target):
                with target.open("rb") as fh:
                    head = fh.read(2)
                if not head.startswith(b"\x80"):
                    raise ValueError(f"Invalid PyTorch checkpoint file: {target}")
        except Exception as exc:
            raise ValueError(f"Corrupt or unreadable PyTorch checkpoint {target}: {exc}") from exc

        size_mb = round(raw_size / (1024**2), 2)
        sha = _sha256_file(target)
        low_name = f"{name} {target.name}".lower()
        is_gm = "guppy" in low_name or "morb" in low_name
        mid = model_id or f"pt:{_slugify(target.stem)}-{sha[:8]}"
        return ModelPassport(
            model_id=mid,
            display_name=name,
            kind=kind or ModelKind.LOCAL_CHECKPOINT_PT,
            source_uri=source_uri or str(target),
            local_path=str(target),
            arch_class="custom_gpt" if is_gm else "PyTorchCheckpoint",
            block_accessor="blocks" if is_gm else None,
            num_layers=6 if is_gm else None,
            hidden_size=384 if is_gm else None,
            norm_type="LayerNorm" if is_gm else None,
            ffn_down_path="mlp.c_proj" if is_gm else None,
            dtype="float32",
            params_count=10348032 if is_gm else None,
            size_mb=size_mb,
            est_ram_gb=round(max(0.25, (size_mb / 1024.0) * 1.5 + 0.2), 2),
            supports_hooks=is_gm,
            supports_hidden_states=is_gm,
            supports_logits=is_gm,
            supports_gradients=is_gm,
            supports_generation=is_gm,
            black_box_only=False,
            is_guppy_or_morb=is_gm,
            config_sha256=sha,
            probe_status="ok",
            registered_at=_now_iso(),
        )

    # Case 3: Local GGUF file (black-box / external runtime metadata only)
    if target.is_file() and target.suffix.lower() == ".gguf":
        raw_size = target.stat().st_size
        if raw_size < 4:
            raise ValueError(f"Empty or truncated GGUF file rejected: {target}")
        with target.open("rb") as fh:
            if fh.read(4) != b"GGUF":
                raise ValueError(f"Invalid GGUF magic header: {target}")
        size_mb = round(raw_size / (1024**2), 2)
        sha = _sha256_file(target)
        mid = model_id or f"gguf:{_slugify(target.stem)}-{sha[:8]}"
        return ModelPassport(
            model_id=mid,
            display_name=name,
            kind=ModelKind.BLACK_BOX_API,
            source_uri=source_uri or str(target),
            local_path=str(target),
            arch_class="GGUF",
            dtype="quantized",
            size_mb=size_mb,
            est_ram_gb=round(max(0.5, (size_mb / 1024.0) * 1.3 + 0.3), 2),
            supports_hooks=False,
            supports_hidden_states=False,
            supports_logits=False,
            supports_gradients=False,
            supports_generation=True,
            black_box_only=True,
            config_sha256=sha,
            probe_status="ok",
            registered_at=_now_iso(),
        )

    raise ValueError(
        f"Unsupported model path (expected HF dir with config.json, .pt/.pth, or .gguf): {target}"
    )


def _validate_http_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid API base URL (expected http/https): {base_url!r}")
    return cleaned


def _http_get_json(url: str, headers: dict[str, str], timeout: float = 10.0) -> tuple[int, Any]:
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return resp.status, json.loads(raw)


def probe_api_endpoint(
    base_url: str,
    api_model_name: str,
    api_key: str | None = None,
    display_name: str | None = None,
    timeout: float = 10.0,
) -> ModelPassport:
    """Probe an OpenAI-compatible (``/v1/models``) or Ollama (``/api/tags``) endpoint."""
    url = _validate_http_url(base_url)
    model_name = api_model_name.strip()
    if not model_name:
        raise ValueError("api_model_name must not be empty")

    headers = {"Accept": "application/json", "User-Agent": "cge-bench/0.1"}
    if api_key and api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    probe_status = "ok"
    probe_error: str | None = None
    arch_hint = "api-llm"

    try:
        # Try OpenAI-compatible /v1/models first (avoid double /v1)
        models_url = f"{url}/models" if url.endswith("/v1") else f"{url}/v1/models"
        _status, data = _http_get_json(models_url, headers, timeout=timeout)
        if isinstance(data, dict) and isinstance(data.get("data"), list):
            arch_hint = "openai-compatible"
    except Exception as exc1:
        try:
            tags_url = f"{url}/api/tags"
            _status, data = _http_get_json(tags_url, headers, timeout=timeout)
            if isinstance(data, dict) and isinstance(data.get("models"), list):
                arch_hint = "ollama"
        except Exception as exc2:
            probe_status = "unreachable"
            probe_error = f"OpenAI probe failed ({type(exc1).__name__}); Ollama probe failed ({type(exc2).__name__})"

    # Note: API key is deliberately NEVER stored or echoed in ModelPassport.
    ident = hashlib.sha256(f"{url}|{model_name}".encode("utf-8")).hexdigest()[:8]
    mid = f"api:{_slugify(model_name)}-{ident}"
    return ModelPassport(
        model_id=mid,
        display_name=(display_name or model_name).strip(),
        kind=ModelKind.BLACK_BOX_API,
        source_uri=url,
        api_base_url=url,
        api_model_name=model_name,
        arch_class=arch_hint,
        est_ram_gb=0.1,
        supports_hooks=False,
        supports_hidden_states=False,
        supports_logits=False,
        supports_gradients=False,
        supports_generation=True,
        black_box_only=True,
        is_guppy_or_morb=False,
        probe_status=probe_status,
        probe_error=probe_error,
        registered_at=_now_iso(),
    )
