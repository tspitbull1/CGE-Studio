import json
import shutil
from datetime import datetime
from pathlib import Path

from core.model_registry import inspect_weights, sha256_file
from database.repository import register_model, update_phase_status

DATA_MORB = Path.home() / "CGE_DATA" / "models" / "MorbLM"
GUPPY_BEST = Path.home() / "guppylm" / "checkpoints" / "best_model.pt"

def run_phase_5_create_morblm(source_ckpt: str | None = None) -> dict:
    update_phase_status(5, "Виконується")
    src = Path(source_ckpt) if source_ckpt else GUPPY_BEST
    if not src.exists():
        update_phase_status(5, "Помилка")
        raise FileNotFoundError(f"Не знайдено еталонний чекпоінт: {src}")

    DATA_MORB.mkdir(parents=True, exist_ok=True)
    dst = DATA_MORB / "MorbLM_v0.1.pt"
    shutil.copy2(src, dst)

    src_hash = sha256_file(src)
    dst_hash = sha256_file(dst)
    if src_hash != dst_hash:
        update_phase_status(5, "Помилка")
        raise RuntimeError("Помилка перевірки тотожності ваг (SHA-256 не збігається)!")

    info = inspect_weights(dst)
    manifest = {
        "model_id": "MorbLM_v0.1",
        "parent_model": "GuppyLM",
        "parent_checkpoint": str(src),
        "created_at": datetime.now().isoformat(),
        "weight_path": str(dst),
        "sha256": dst_hash,
        "identical_to_parent": True,
        "params_count": info["params_count"],
        "branches": ["MorbLM-A (compatible)", "MorbLM-B (experimental_arch)"],
    }
    manifest_path = DATA_MORB / "MorbLM_v0.1_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    register_model(
        model_id="MorbLM_v0.1",
        role="Експериментальна",
        path=str(dst),
        sha256=dst_hash,
        params_count=info["params_count"],
        manifest_path=str(manifest_path),
    )

    update_phase_status(5, "Успішно")
    return manifest
