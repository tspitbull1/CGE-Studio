"""Curated CPU-friendly and multi-scale HuggingFace model presets."""

from __future__ import annotations

from typing import Any

CURATED_PRESETS: list[dict[str, Any]] = [
    {
        "repo_id": "sshleifer/tiny-gpt2",
        "display_name": "Tiny GPT-2 (Smoke, ~100K)",
        "arch": "gpt2",
        "params_label": "0.1M",
        "est_ram_gb": 0.2,
        "recommended_cpu": True,
        "tags": ["smoke", "gpt2", "cpu"],
        "description_uk": "Ультра-мала модель для миттєвого smoke-тестування white-box хуків та порівняння.",
        "description_en": "Ultra-small model for instant smoke testing of white-box hooks and comparison UI.",
    },
    {
        "repo_id": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "display_name": "SmolLM2 135M Instruct",
        "arch": "llama",
        "params_label": "135M",
        "est_ram_gb": 0.8,
        "recommended_cpu": True,
        "tags": ["cpu", "instruct", "llama"],
        "description_uk": "Компактна сучасна модель Llama-сімейства, дуже швидка на CPU.",
        "description_en": "Compact Llama-family instruct model, very fast on CPU.",
    },
    {
        "repo_id": "HuggingFaceTB/SmolLM2-360M-Instruct",
        "display_name": "SmolLM2 360M Instruct",
        "arch": "llama",
        "params_label": "360M",
        "est_ram_gb": 1.6,
        "recommended_cpu": True,
        "tags": ["cpu", "instruct", "llama"],
        "description_uk": "Оптимальний баланс якості та швидкості на CPU (16 GB RAM).",
        "description_en": "Balanced quality/speed option for CPU workstations.",
    },
    {
        "repo_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "display_name": "Qwen2.5 0.5B Instruct (CGE Ref)",
        "arch": "qwen2",
        "params_label": "0.5B",
        "est_ram_gb": 2.2,
        "recommended_cpu": True,
        "tags": ["reference", "cpu", "uk/en", "qwen2"],
        "description_uk": "Еталонна незалежна архітектура з експериментів CGE-Studio (GEO/MEM/FGL).",
        "description_en": "Reference independent architecture used across CGE-Studio GEO/MEM/FGL suites.",
    },
    {
        "repo_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "display_name": "TinyLlama 1.1B Chat",
        "arch": "llama",
        "params_label": "1.1B",
        "est_ram_gb": 4.2,
        "recommended_cpu": True,
        "tags": ["cpu", "chat", "llama"],
        "description_uk": "Популярна 1.1B Llama-сумісна модель для порівняння геометрії.",
        "description_en": "Popular 1.1B Llama-compatible chat model for geometry comparison.",
    },
    {
        "repo_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "display_name": "Qwen2.5 1.5B Instruct",
        "arch": "qwen2",
        "params_label": "1.5B",
        "est_ram_gb": 6.0,
        "recommended_cpu": False,
        "tags": ["scale", "uk/en", "qwen2"],
        "description_uk": "Старша шкала Qwen2.5 із кращим читанням контексту та довшими тестами на CPU.",
        "description_en": "Larger Qwen2.5 scale with stronger grounding; heavier on CPU RAM.",
    },
]


def list_presets() -> list[dict[str, Any]]:
    """Return a copy of curated model presets."""
    return [dict(p) for p in CURATED_PRESETS]
