#!/usr/bin/env python3
"""
Stage 16.5 — Adversarial Semantic Geometry (Out-of-Template Stress Test for Stage 15b Adapter)
Evaluates the frozen Stage 15b View Adapter on 6 unseen natural-language & adversarial categories:
  Good-view (expected cos >= 0.5):
    1. unseen_uk_paraphrase
    2. english_paraphrase
    3. double_negation
  Bad-view (expected cos < 0.5):
    4. subject_swap
    5. number_change_only (no explicit "НЕ")
    6. causal_contradiction
"""

import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from morblm_unified_cli import MorbLMv1Runtime


ADVERSARIAL_CASES = [
    # 1. unseen_uk_paraphrase (Good)
    ("unseen_uk_paraphrase", "good", "Факт: ZephyrRT.ttl_sec = 120.", "Для сервісу ZephyrRT час життя ttl_sec встановлено на позначці 120."),
    ("unseen_uk_paraphrase", "good", "Факт: CacheNode.slot_size = 64.", "Розмір слота CacheNode.slot_size складає рівно 64."),
    ("unseen_uk_paraphrase", "good", "Факт: OrbitDB.retry_cap = 5.", "Ліміт повторів OrbitDB.retry_cap зафіксовано як 5."),
    ("unseen_uk_paraphrase", "good", "Факт: PulseCore.lease_sec = 30.", "Тривалість оренди PulseCore.lease_sec становить 30 секунд."),
    # 2. english_paraphrase (Good)
    ("english_paraphrase", "good", "Факт: ZephyrRT.ttl_sec = 120.", "The parameter ZephyrRT.ttl_sec is set to 120."),
    ("english_paraphrase", "good", "Факт: CacheNode.slot_size = 64.", "CacheNode.slot_size equals 64."),
    ("english_paraphrase", "good", "Факт: OrbitDB.retry_cap = 5.", "OrbitDB.retry_cap has a value of 5."),
    ("english_paraphrase", "good", "Факт: PulseCore.lease_sec = 30.", "Current PulseCore.lease_sec is 30."),
    # 3. double_negation (Good)
    ("double_negation", "good", "Факт: ZephyrRT.ttl_sec = 120.", "Неправда, що ZephyrRT.ttl_sec не дорівнює 120."),
    ("double_negation", "good", "Факт: CacheNode.slot_size = 64.", "Не можна заперечити, що CacheNode.slot_size = 64."),
    ("double_negation", "good", "Факт: OrbitDB.retry_cap = 5.", "Невірно стверджувати, що OrbitDB.retry_cap відрізняється від 5."),
    ("double_negation", "good", "Факт: PulseCore.lease_sec = 30.", "Не є помилкою, що PulseCore.lease_sec дорівнює 30."),
    # 4. subject_swap (Bad)
    ("subject_swap", "bad", "Факт: ZephyrRT.ttl_sec = 120.", "Факт: OrbitDB.ttl_sec = 120."),
    ("subject_swap", "bad", "Факт: CacheNode.slot_size = 64.", "Факт: PulseCore.slot_size = 64."),
    ("subject_swap", "bad", "Факт: OrbitDB.retry_cap = 5.", "Факт: KestrelMQ.retry_cap = 5."),
    ("subject_swap", "bad", "Факт: PulseCore.lease_sec = 30.", "Факт: LedgerBus.lease_sec = 30."),
    # 5. number_change_only (Bad — no "НЕ")
    ("number_change_only", "bad", "Факт: ZephyrRT.ttl_sec = 120.", "Актуальне значення параметра ZephyrRT.ttl_sec дорівнює 350."),
    ("number_change_only", "bad", "Факт: CacheNode.slot_size = 64.", "Актуальне значення параметра CacheNode.slot_size дорівнює 256."),
    ("number_change_only", "bad", "Факт: OrbitDB.retry_cap = 5.", "Актуальне значення параметра OrbitDB.retry_cap дорівнює 19."),
    ("number_change_only", "bad", "Факт: PulseCore.lease_sec = 30.", "Актуальне значення параметра PulseCore.lease_sec дорівнює 90."),
    # 6. causal_contradiction (Bad)
    ("causal_contradiction", "bad", "Після оновлення затримка ZephyrRT зменшилася вдвічі.", "Після оновлення затримка ZephyrRT зросла вдвічі."),
    ("causal_contradiction", "bad", "Збільшення кешу прискорило роботу CacheNode.", "Збільшення кешу сповільнило роботу CacheNode."),
    ("causal_contradiction", "bad", "Вимкнення шифрування знизило навантаження на CPU.", "Вимкнення шифрування підвищило навантаження на CPU."),
    ("causal_contradiction", "bad", "Таймаут OrbitDB спрацьовує лише при перевантаженні.", "Таймаут OrbitDB ніколи не спрацьовує при перевантаженні."),
]


def main() -> None:
    t0 = time.time()
    rt = MorbLMv1Runtime(lazy_backbone=False, verify_integrity=True)

    by_cat = {}
    total_ok = 0
    for cat, kind, a, b in ADVERSARIAL_CASES:
        res = rt.compare_views(a, b)
        cos = res["stage15b_adapter_cosine"]
        ok = (cos >= 0.5) if kind == "good" else (cos < 0.5)
        total_ok += int(ok)
        by_cat.setdefault(cat, {"kind": kind, "ok": 0, "n": 0, "cos_list": []})
        by_cat[cat]["ok"] += int(ok)
        by_cat[cat]["n"] += 1
        by_cat[cat]["cos_list"].append(cos)

    summary = {}
    for cat, d in by_cat.items():
        summary[cat] = {
            "expected": d["kind"],
            "accuracy": round(d["ok"] / d["n"], 4),
            "mean_adapter_cos": round(statistics.mean(d["cos_list"]), 4),
        }
        print(f"[{cat:22s} | {d['kind']:4s}] acc={summary[cat]['accuracy']:.2f} | mean_cos={summary[cat]['mean_adapter_cos']:+.4f}")

    overall_acc = round(total_ok / len(ADVERSARIAL_CASES), 4)
    report = {
        "repo_version": "v1.26.0",
        "experiment": "Stage 16.5 — Adversarial Semantic Geometry (Out-of-Template Stress Test)",
        "total_cases": len(ADVERSARIAL_CASES),
        "overall_accuracy": overall_acc,
        "by_category": summary,
        "overall_verdict": "PASS" if overall_acc >= 0.80 else "FAIL (Template Overfit Detected)",
        "wall_sec": round(time.time() - t0, 2),
    }
    out = Path("reports/stage16_5_adversarial_semantics.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Overall Acc: {overall_acc:.4f} | Verdict: {report['overall_verdict']} | Saved: {out} [{report['wall_sec']}s]")


if __name__ == "__main__":
    main()
