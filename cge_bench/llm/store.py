"""Atomic persistent JSON registry for registered LLM ModelPassports."""

from __future__ import annotations

import json
import os
import shutil
import threading
from pathlib import Path

from cge_bench.config import get_models_download_dir, get_models_registry_path
from cge_bench.schemas import ModelPassport


class ModelStore:
    """Thread-safe atomic JSON registry stored under XDG data dir."""

    def __init__(self, registry_path: Path | None = None):
        self.registry_path = registry_path or get_models_registry_path(ensure_parent=False)
        self._lock = threading.RLock()

    def _read_all(self) -> dict[str, ModelPassport]:
        if not self.registry_path.is_file():
            return {}
        try:
            raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        items = raw.get("models", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
        out: dict[str, ModelPassport] = {}
        for item in items:
            try:
                p = ModelPassport.model_validate(item)
                out[p.model_id] = p
            except Exception:
                continue
        return out

    def _write_all(self, models: dict[str, ModelPassport]) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"models": [m.model_dump(mode="json") for m in sorted(models.values(), key=lambda x: x.model_id)]}
        tmp = self.registry_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.registry_path)

    def list(self) -> list[ModelPassport]:
        with self._lock:
            return list(self._read_all().values())

    def get(self, model_id: str) -> ModelPassport | None:
        with self._lock:
            return self._read_all().get(model_id)

    def upsert(self, passport: ModelPassport) -> ModelPassport:
        with self._lock:
            models = self._read_all()
            models[passport.model_id] = passport
            self._write_all(models)
            return passport

    def delete(self, model_id: str, *, remove_files: bool = False) -> bool:
        with self._lock:
            models = self._read_all()
            removed = models.pop(model_id, None)
            if removed is None:
                return False
            self._write_all(models)

        if remove_files and removed.local_path:
            dl_root = get_models_download_dir(ensure=False).resolve()
            target = Path(removed.local_path).resolve()
            if dl_root in target.parents and target.exists():
                if target.is_dir():
                    shutil.rmtree(target)
                else:
                    target.unlink(missing_ok=True)
        return True
