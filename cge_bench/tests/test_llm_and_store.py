"""Unit tests for cge_bench.llm (hardware, presets, prober, hf_hub, store)."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pytest

pytest.importorskip("pydantic")
pytest.importorskip("psutil")

from cge_bench.llm import (
    CURATED_PRESETS,
    ModelStore,
    detect_arch_profile,
    download_hf_model,
    get_hf_model_info,
    list_presets,
    probe_api_endpoint,
    probe_environment,
    probe_local_model,
    search_hf_models,
)
from cge_bench.llm.hf_hub import validate_repo_id
from cge_bench.schemas import ModelKind

_E2E_DIR = Path(__file__).resolve().parent.parent / "e2e"
if str(_E2E_DIR) not in sys.path:
    sys.path.insert(0, str(_E2E_DIR))


def test_probe_environment_returns_valid_profile() -> None:
    repo_root = Path(__file__).resolve().parent.parent.parent
    env = probe_environment(repo_root=repo_root)
    assert env.cpu_cores >= 1
    assert env.ram_total_gb > 0
    assert env.ram_available_gb > 0
    assert env.disk_free_gb > 0
    assert env.python_version.startswith("3.")
    assert env.repo_version == "v1.29.2"
    assert len(env.repo_commit) >= 7
    assert Path(env.repo_root).resolve() == repo_root.resolve()


def test_list_presets_returns_cpu_friendly_items() -> None:
    presets = list_presets()
    assert len(presets) >= 4
    assert len(presets) == len(CURATED_PRESETS)
    for item in presets:
        assert item["repo_id"]
        assert item["est_ram_gb"] > 0
        assert item["params_label"]


def test_detect_arch_profile_llama_and_gpt2() -> None:
    arch, ba, norm, ffn = detect_arch_profile(
        {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "num_hidden_layers": 4, "hidden_size": 64}
    )
    assert arch == "LlamaForCausalLM"
    assert ba == "model.layers"
    assert norm == "RMSNorm"
    assert ffn == "mlp.down_proj"

    arch2, ba2, norm2, ffn2 = detect_arch_profile(
        {"architectures": ["GPT2LMHeadModel"], "model_type": "gpt2", "n_layer": 3, "n_embd": 48}
    )
    assert arch2 == "GPT2LMHeadModel"
    assert ba2 == "transformer.h"
    assert norm2 == "LayerNorm"
    assert ffn2 == "mlp.c_proj"


def test_probe_local_model_hf_pt_gguf_and_errors(tmp_path: Path) -> None:
    hf_dir = tmp_path / "tiny_llama"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "num_hidden_layers": 2,
                "hidden_size": 32,
                "num_attention_heads": 2,
                "vocab_size": 128,
            }
        ),
        encoding="utf-8",
    )
    (hf_dir / "model.safetensors").write_bytes(b"0" * 1024)
    p = probe_local_model(hf_dir, display_name="Tiny Llama")
    assert p.kind == ModelKind.HF_LOCAL
    assert p.block_accessor == "model.layers"
    assert p.supports_hooks is True
    assert p.supports_hidden_states is True
    assert p.supports_logits is True
    assert p.supports_gradients is True
    assert p.supports_generation is True
    assert p.black_box_only is False
    assert p.config_sha256 and len(p.config_sha256) == 64

    # Corrupt config.json rejected
    bad_dir = tmp_path / "bad_cfg"
    bad_dir.mkdir()
    (bad_dir / "config.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError):
        probe_local_model(bad_dir)

    # Empty dir rejected
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    with pytest.raises(ValueError):
        probe_local_model(empty_dir)

    # Valid .pt checkpoint accepted if torch present
    torch = pytest.importorskip("torch")
    pt_path = tmp_path / "valid.pt"
    torch.save({"layer.weight": torch.zeros(4, 4)}, pt_path)
    p_pt = probe_local_model(pt_path, display_name="Valid PT")
    assert p_pt.kind == ModelKind.LOCAL_CHECKPOINT_PT
    assert p_pt.supports_hooks is False
    assert p_pt.config_sha256 and len(p_pt.config_sha256) == 64

    # Empty and corrupt .pt rejected
    empty_pt = tmp_path / "empty.pt"
    empty_pt.write_bytes(b"")
    with pytest.raises(ValueError):
        probe_local_model(empty_pt)

    corrupt_pt = tmp_path / "corrupt.pt"
    corrupt_pt.write_bytes(b"not-a-torch-archive")
    with pytest.raises(ValueError):
        probe_local_model(corrupt_pt)

    # .gguf header detection
    gguf_path = tmp_path / "tiny.gguf"
    gguf_path.write_bytes(b"GGUF" + b"\x00" * 64)
    p_gguf = probe_local_model(gguf_path, display_name="Tiny GGUF")
    assert p_gguf.black_box_only is True or p_gguf.kind == ModelKind.BLACK_BOX_API or p_gguf.arch_class


def test_validate_repo_id_and_mock_hf_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import mock_servers

    assert validate_repo_id("sshleifer/tiny-gpt2") == "sshleifer/tiny-gpt2"
    for bad in ("", "../etc/passwd", "org/a\\b", "foo;touch /tmp/x", "a/b/c"):
        with pytest.raises(ValueError):
            validate_repo_id(bad)

    with mock_servers.MockHFHubServer() as hub:
        files = {
            "config.json": json.dumps(
                {
                    "architectures": ["LlamaForCausalLM"],
                    "model_type": "llama",
                    "num_hidden_layers": 2,
                    "hidden_size": 32,
                    "vocab_size": 128,
                }
            ).encode("utf-8"),
            "model.safetensors": b"x" * 256,
        }
        hub.add_model("mock-org/unit-dl", files=files, total_size_bytes=sum(len(v) for v in files.values()))
        monkeypatch.setenv("HF_ENDPOINT", hub.base_url)

        results = search_hf_models("tiny", limit=5)
        assert any(r["repo_id"] == "mock-org/tiny-llama-e2e" for r in results)

        info = get_hf_model_info("mock-org/unit-dl")
        assert info["repo_id"] == "mock-org/unit-dl"
        assert info["siblings"]

        events: list[dict] = []
        passport = download_hf_model(
            "mock-org/unit-dl",
            dest_dir=tmp_path / "hf_store",
            progress_cb=events.append,
        )
        assert passport.kind == ModelKind.HF_HUB
        assert passport.block_accessor == "model.layers"
        assert any(ev["phase"] == "completed" for ev in events)

        # Cancellation stops cleanly
        cancel = threading.Event()
        cancel.set()
        with pytest.raises(RuntimeError, match="cancelled"):
            download_hf_model("mock-org/unit-dl", dest_dir=tmp_path / "hf_store2", cancel_event=cancel)


def test_probe_api_endpoint_openai_and_validation() -> None:
    import mock_servers

    for bad_url in ("", "ftp://bad.example/v1", "not-a-url", "http://"):
        with pytest.raises(ValueError):
            probe_api_endpoint(bad_url, "m")

    with mock_servers.MockOpenAIAPIServer() as srv:
        secret = "sk-unit-secret-should-not-persist"
        passport = probe_api_endpoint(srv.base_url, "mock-gpt-tiny", api_key=secret)
        assert passport.kind == ModelKind.BLACK_BOX_API
        assert passport.black_box_only is True
        assert passport.supports_hooks is False
        assert passport.supports_generation is True
        assert secret not in json.dumps(passport.model_dump(mode="json"))


def test_model_store_crud_and_safe_delete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CGE_BENCH_HOME", str(tmp_path / "bench_home"))
    hf_store = tmp_path / "bench_home" / "data" / "hf_store"
    hf_store.mkdir(parents=True, exist_ok=True)
    managed_dir = hf_store / "org__model"
    managed_dir.mkdir()
    (managed_dir / "config.json").write_text(json.dumps({"model_type": "gpt2", "n_layer": 1, "n_embd": 16}), encoding="utf-8")

    external_dir = tmp_path / "user_external_model"
    external_dir.mkdir()
    (external_dir / "config.json").write_text(json.dumps({"model_type": "llama", "num_hidden_layers": 1, "hidden_size": 16}), encoding="utf-8")

    store = ModelStore()
    p_managed = probe_local_model(managed_dir, model_id="m:managed", kind=ModelKind.HF_HUB)
    p_ext = probe_local_model(external_dir, model_id="m:external", kind=ModelKind.HF_LOCAL)

    store.upsert(p_managed)
    store.upsert(p_ext)
    assert len(store.list()) == 2
    assert store.get("m:managed") is not None

    # Deleting external model with remove_files=True must NOT delete user directory outside hf_store
    assert store.delete("m:external", remove_files=True) is True
    assert external_dir.is_dir()

    # Deleting managed model with remove_files=True removes it inside hf_store
    assert store.delete("m:managed", remove_files=True) is True
    assert not managed_dir.exists()
    assert store.delete("m:missing") is False
