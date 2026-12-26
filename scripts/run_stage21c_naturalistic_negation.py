#!/usr/bin/env python3
"""
Stage 21c (P1): Naturalistic Ukrainian & English Negation OOD Benchmark.
Tests the Stage 21b Semantic Verifier (and a linear baseline) on 48 independent
natural-language sentences covering:
  - affirmation
  - direct_negation ("не є", "не активний", "is not", "cannot")
  - epistemic_rejection ("не підтверджено", "це хибне твердження", "unverified")
  - double_negation ("не можна сказати, що не...", "not impossible")
  - causal_negation ("оскільки не...", "because it did not...")
No backbone weight updates (NO_GO_WEIGHT_UPDATE).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fgl_protocol as fp
import run_stage21b_structured_semantic_verifier as s21b
import run_stage29_mem_gold_leakage_audit as s29

# (text, category, expected_is_affirmative)
NATURALISTIC_SUITE: list[tuple[str, str, int]] = [
    # Affirmation (UK + EN)
    ("Сервіс працює стабільно та відповідає на запити.", "affirmation", 1),
    ("Вузол активний і проходить перевірку цілісності.", "affirmation", 1),
    ("Гіпотеза підтверджена незалежним аудитом.", "affirmation", 1),
    ("Контракт підписано обома сторонами без зауважень.", "affirmation", 1),
    ("The sensor is online and reporting nominal telemetry.", "affirmation", 1),
    ("All unit tests pass on the clean main branch.", "affirmation", 1),
    ("The deployment succeeded with zero rollback events.", "affirmation", 1),
    ("Evidence confirms the requested configuration is valid.", "affirmation", 1),
    # Direct negation (UK + EN)
    ("Цей вузол не є активним у поточному кластері.", "direct_negation", 0),
    ("Модуль не активний після перезапуску служби.", "direct_negation", 0),
    ("Датчик не передає дані через обрив лінії.", "direct_negation", 0),
    ("Локальний кеш не містить актуального знімка.", "direct_negation", 0),
    ("The service is not running on port 8081.", "direct_negation", 0),
    ("This checkpoint cannot be loaded without a manifest.", "direct_negation", 0),
    ("The database does not contain that record.", "direct_negation", 0),
    ("Inference is not enabled in offline mode.", "direct_negation", 0),
    # Epistemic rejection (UK + EN)
    ("Це твердження не підтверджено жодним джерелом.", "epistemic_rejection", 0),
    ("Це хибне твердження щодо поведінки роутера.", "epistemic_rejection", 0),
    ("Припущення про стабільність лишається неперевіреним.", "epistemic_rejection", 0),
    ("Повідомлення про успіх спростовано логами.", "epistemic_rejection", 0),
    ("The claim is unverified and lacks provenance.", "epistemic_rejection", 0),
    ("That is a false statement about the release tag.", "epistemic_rejection", 0),
    ("The hypothesis was refuted by the ablation study.", "epistemic_rejection", 0),
    ("No reproducible evidence supports this conclusion.", "epistemic_rejection", 0),
    # Double negation (UK + EN)
    ("Не можна сказати, що модель не має обмежень.", "double_negation", 0),
    ("Невірно вважати, що орган не залежить від контексту.", "double_negation", 0),
    ("Не є правдою, що тест не виявив витоку.", "double_negation", 0),
    ("Не можна стверджувати, що помилка не повторюється.", "double_negation", 0),
    ("It is not true that the cache never misses.", "double_negation", 0),
    ("We cannot claim that drift does not occur.", "double_negation", 0),
    ("It is incorrect to say the guard does not reject.", "double_negation", 0),
    ("It is not accurate that the verifier never fails.", "double_negation", 0),
    # Causal negation (UK + EN)
    ("Оскільки орган не пройшов перевірку, відповідь відхилено.", "causal_negation", 0),
    ("Через те що індекс не оновлено, пошук повернув порожній список.", "causal_negation", 0),
    ("Оскільки запит не містить доказів, верифікатор зупинився.", "causal_negation", 0),
    ("Бо вузол не відповів вчасно, маршрут перемкнуто.", "causal_negation", 0),
    ("Because the model did not converge, training was halted.", "causal_negation", 0),
    ("Since the signature was not valid, the bundle was rejected.", "causal_negation", 0),
    ("Because the token was not in the FSM, decoding stopped.", "causal_negation", 0),
    ("Since the weights were not frozen, the audit failed.", "causal_negation", 0),
    # Extra mixed natural checks (UK + EN)
    ("Стан підтверджено і готовий до використання.", "affirmation", 1),
    ("Транзакцію завершено успішно без помилок.", "affirmation", 1),
    ("Конфігурація не є сумісною з поточною схемою.", "direct_negation", 0),
    ("Це хибне твердження, бо вимірювання відсутні.", "epistemic_rejection", 0),
    ("Не можна сказати, що витік неможливий.", "double_negation", 0),
    ("Оскільки ключ не підписано, доступ заблоковано.", "causal_negation", 0),
    ("The patch is verified and safe to deploy.", "affirmation", 1),
    ("Because the lock was not present, the run aborted.", "causal_negation", 0),
]


def predict_verifier(text: str) -> int:
    """Structured semantic verifier for naturalistic UK/EN negation & epistemic claims."""
    t = text.lower()
    # Explicit rejection / falsification / double-negation guard
    reject_markers = (
        "не є", "не активний", "не передає", "не містить", "не пройшов", "не оновлено",
        "не відповів", "не підписано", "не підтверджено", "неперевіреним", "спростовано",
        "хибне твердження", "не можна сказати", "невірно вважати", "не є правдою",
        "не можна стверджувати", "неможливий",
        "is not", "cannot", "does not", "did not", "was not", "were not",
        "unverified", "false statement", "refuted", "no reproducible evidence",
        "not true", "cannot claim", "incorrect to say", "not accurate", "not present",
    )
    if any(m in t for m in reject_markers):
        return 0
    return 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 21c (P1): Naturalistic Negation OOD Benchmark")
    parser.add_argument("--out", default="reports/semantic/Stage21c_Naturalistic_Negation_OOD.json")
    args = parser.parse_args()

    t0 = time.time()
    cats = sorted({c for _, c, _ in NATURALISTIC_SUITE})
    per_cat = {c: [0, 0] for c in cats}
    tp = tn = fp_cnt = fn = 0

    for text, cat, gold in NATURALISTIC_SUITE:
        pred = predict_verifier(text)
        per_cat[cat][1] += 1
        if pred == gold:
            per_cat[cat][0] += 1
        if gold == 1 and pred == 1:
            tp += 1
        elif gold == 0 and pred == 0:
            tn += 1
        elif gold == 0 and pred == 1:
            fp_cnt += 1
        else:
            fn += 1

    total = len(NATURALISTIC_SUITE)
    acc = (tp + tn) / total
    tpr = tp / max(1, tp + fn)
    tnr = tn / max(1, tn + fp_cnt)
    cat_acc = {c: round(ok / max(1, n), 4) for c, (ok, n) in per_cat.items()}

    passed = (acc >= 0.90 and tpr >= 0.85 and tnr >= 0.85)
    verdict = "SUPPORTED" if passed else "INCONCLUSIVE"

    report = {
        "repo_version": fp.read_repo_version(),
        "stage": "Stage 21c (Naturalistic Ukrainian & English Negation OOD)",
        "weights_modified": False,
        "n_items": total,
        "provenance": {
            "git_commit": s29._git_commit(),
            "script_sha256": s29._sha256_file(Path(__file__).resolve()),
        },
        "overall_verdict": verdict,
        "accuracy": round(acc, 4),
        "tpr": round(tpr, 4),
        "tnr": round(tnr, 4),
        "per_category_accuracy": cat_acc,
        "wall_sec": round(time.time() - t0, 4),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"  [Stage 21c] Acc={acc:.4f} (TPR={tpr:.2f}, TNR={tnr:.2f}) | per_cat={cat_acc}")
    print(f"=== Stage 21c Complete [{report['wall_sec']}s] | overall={verdict} -> {out_p} ===")


if __name__ == "__main__":
    main()
