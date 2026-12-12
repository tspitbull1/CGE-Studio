import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
import torch

from database.repository import register_model, update_phase_status

DATA_GUPPY = Path.home() / "CGE_DATA" / "models" / "GuppyLM"
WEIGHT_EXTS = {".pt", ".pth", ".bin", ".safetensors"}

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def inspect_weights(weight_path: Path) -> dict:
    info = {"params_count": 0, "tensors_count": 0, "sample_keys": [], "error": None}
    try:
        if weight_path.suffix == ".safetensors":
            from safetensors.torch import load_file
            state = load_file(str(weight_path), device="cpu")
        else:
            ckpt = torch.load(str(weight_path), map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict):
                state = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt.get("model") or ckpt
            else:
                state = {}
        if isinstance(state, dict):
            tensors = {k: v for k, v in state.items() if isinstance(v, torch.Tensor)}
            info["tensors_count"] = len(tensors)
            info["params_count"] = int(sum(t.numel() for t in tensors.values()))
            info["sample_keys"] = list(tensors.keys())[:15]
    except Exception as e:
        info["error"] = str(e)
    return info

def run_phase_0_audit(source_dir_str: str) -> dict:
    update_phase_status(0, "Виконується")
    source_dir = Path(source_dir_str).expanduser().resolve()
    if not source_dir.exists():
        update_phase_status(0, "Помилка")
        raise FileNotFoundError(f"Папку не знайдено: {source_dir}")

    DATA_GUPPY.mkdir(parents=True, exist_ok=True)
    weight_files = [p for p in source_dir.rglob("*") if p.is_file() and p.suffix.lower() in WEIGHT_EXTS]
    py_files = [str(p.relative_to(source_dir)) for p in source_dir.rglob("*.py")]
    json_files = [str(p.relative_to(source_dir)) for p in source_dir.rglob("*.json")]

    hashes = {}
    primary_weight = None
    primary_info = {"params_count": 0, "tensors_count": 0, "sample_keys": []}

    if weight_files:
        # Обираємо найбільший файл ваг як основний чекпоінт
        weight_files.sort(key=lambda p: p.stat().st_size, reverse=True)
        primary_weight = weight_files[0]
        for wf in weight_files:
            hashes[str(wf.relative_to(source_dir))] = sha256_file(wf)

        primary_info = inspect_weights(primary_weight)
        backup_path = DATA_GUPPY / f"GuppyLM_baseline{primary_weight.suffix}"
        if not backup_path.exists():
            shutil.copy2(primary_weight, backup_path)

    manifest = {
        "model_id": "GuppyLM",
        "role": "protected_baseline",
        "audited_at": datetime.now().isoformat(),
        "source_dir": str(source_dir),
        "primary_weight": str(primary_weight) if primary_weight else None,
        "params_count": primary_info["params_count"],
        "tensors_count": primary_info["tensors_count"],
        "sample_keys": primary_info["sample_keys"],
        "weight_files_found": [str(w.relative_to(source_dir)) for w in weight_files],
        "python_files": py_files[:30],
        "json_files": json_files[:30],
        "hashes_sha256": hashes,
    }

    manifest_path = DATA_GUPPY / "GuppyLM_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    hashes_path = DATA_GUPPY / "GuppyLM_hashes.txt"
    hashes_path.write_text(
        "\n".join(f"{h}  {f}" for f, h in hashes.items()) or "Файли ваг не знайдено",
        encoding="utf-8",
    )

    arch_md = DATA_GUPPY / "GuppyLM_architecture.md"
    arch_md.write_text(
        f"# Паспорт GuppyLM (Фаза 0)\n\n"
        f"- **Дата аудиту:** {manifest['audited_at']}\n"
        f"- **Джерело:** `{source_dir}`\n"
        f"- **Основний файл ваг:** `{primary_weight.name if primary_weight else 'Не знайдено'}`\n"
        f"- **Кількість параметрів:** `{primary_info['params_count']:,}`\n"
        f"- **Кількість тензорів:** `{primary_info['tensors_count']}`\n"
        f"- **Файли коду (.py):** {len(py_files)}\n",
        encoding="utf-8",
    )

    primary_hash = hashes.get(str(primary_weight.relative_to(source_dir)), "") if primary_weight else ""
    register_model(
        model_id="GuppyLM",
        role="Еталонна (Захищена)",
        path=str(source_dir),
        sha256=primary_hash,
        params_count=primary_info["params_count"],
        manifest_path=str(manifest_path),
    )

    update_phase_status(0, "Успішно")
    return manifest
