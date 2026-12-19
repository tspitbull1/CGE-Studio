#!/usr/bin/env python3
"""
Stage 18.3 — Whisper (ASR) Noise Robustness Audit for MorbLMCompanionAdapter
Tests Tier-0 routing and Stage 17.3 hybrid conflict detection under realistic
Ukrainian Whisper transcription artifacts (missing/extra punctuation, lowercase,
transliterated identifiers, spoken filler words, and spoken numbers).
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from integrations.morblm_companion_adapter import MorbLMCompanionAdapter


ASR_CASES = [
    # 1. Clean & ASR-noisy numeric conflicts (IWS-01 should catch even if entity name is mangled by Whisper)
    ("asr_numeric_conflict", "параметр зефір ттл сек дорівнює 300", "Факт: ZephyrRT.ttl_sec = 120.", "alert"),
    ("asr_numeric_conflict", "ну там порт сервера 9090 здається...", "Факт: Node.port = 8080.", "alert"),
    ("asr_numeric_conflict", "ем кеш сайз зараз 128 мегабайт", "Факт: Cache.size = 64.", "alert"),
    ("asr_numeric_conflict", "ліміт батчу 0.50,", "Факт: VortexKV.batch_lim = 0.18.", "alert"),

    # 2. ASR-noisy semantic conflicts (lowercase, no punctuation, filler words)
    ("asr_semantic_conflict", "система б керує системою а", "Система А керує системою Б.", "alert"),
    ("asr_semantic_conflict", "ну сервер не активний зараз", "Сервер активний.", "alert"),
    ("asr_semantic_conflict", "доступ до бази не дозволено...", "Доступ до бази дозволено.", "alert"),
    ("asr_semantic_conflict", "модуль ікс блокує модуль ігрек", "Модуль Ігрек блокує модуль Ікс.", "alert"),

    # 3. ASR-noisy open-ended Ukrainian speech -> MUST escalate to Qwen/Lapa (never hijack to iWSP)
    ("asr_open_ended_no_hijack", "ем привіт розкажи щось про пікачу", None, "thinking"),
    ("asr_open_ended_no_hijack", "ну типу сьогодні 19 грудня 2026 яка погода у львові", None, "thinking"),
    ("asr_open_ended_no_hijack", "купи 2 яблука і 3 груші будь ласка", None, "thinking"),
    ("asr_open_ended_no_hijack", "а скільки буде 347 плюс 589 приблизно", None, "thinking"),
    ("asr_open_ended_no_hijack", "які факти ти знаєш про космос питання про марс", None, "thinking"),
    ("asr_open_ended_no_hijack", "версія 1 29 1 вже вийшла чи ще ні", None, "thinking"),

    # 4. Exact numeric fast-path (clean vs trailing Whisper whitespace)
    ("asr_arith_fastpath", "  347 + 589  ", None, "happy"),
    ("asr_arith_fastpath", "1000 - 250", None, "happy"),
]


def main() -> None:
    t0 = time.time()
    repo_ver = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    ad = MorbLMCompanionAdapter(escalate_open_ended=True, lazy_backbone=False)

    by_cat = {}
    total_ok = 0
    details = []

    for cat, asr_text, mem_fact, expected_emo in ASR_CASES:
        res = ad.handle_message(asr_text, memory_fact=mem_fact)
        ok = (res["emotion"] == expected_emo)
        if cat == "asr_open_ended_no_hijack":
            ok = ok and (res["handled"] is False and res["route"] == "escalate_to_llm")
        total_ok += int(ok)

        by_cat.setdefault(cat, {"ok": 0, "n": 0})
        by_cat[cat]["ok"] += int(ok)
        by_cat[cat]["n"] += 1
        details.append({
            "category": cat,
            "asr_text": asr_text,
            "expected_emotion": expected_emo,
            "got_emotion": res["emotion"],
            "route": res["route"],
            "latency_ms": res["latency_ms"],
            "ok": ok,
        })

    per_cat_acc = {k: round(v["ok"] / v["n"], 4) for k, v in by_cat.items()}
    overall_acc = round(total_ok / len(ASR_CASES), 4)
    verdict = "PASS" if (per_cat_acc["asr_open_ended_no_hijack"] == 1.0 and per_cat_acc["asr_numeric_conflict"] == 1.0 and overall_acc >= 0.85) else "PARTIAL"

    report = {
        "repo_version": repo_ver,
        "runtime_version": "MorbLM_Runtime_v1.0",
        "experiment": "Stage 18.3 — Whisper (ASR) Noise Robustness Audit",
        "n_cases": len(ASR_CASES),
        "overall_accuracy": overall_acc,
        "per_category_accuracy": per_cat_acc,
        "overall_verdict": verdict,
        "wall_sec": round(time.time() - t0, 2),
        "details": details,
    }

    out = ROOT / "reports/stage18_3_asr_whisper_robustness.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "verdict": verdict,
        "overall_accuracy": overall_acc,
        "per_category_accuracy": per_cat_acc,
        "wall_sec": report["wall_sec"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
