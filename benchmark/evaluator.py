import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from database.repository import get_conn, update_phase_status
from models.guppy.loader import generate_reply, load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"

import re

def _score_item(reply: str, expected: str, method: str) -> bool:
    r = reply.lower().strip()
    e = expected.lower().strip()
    if not r:
        return False
    if method == "contains_keyword":
        if len(e) <= 4:
            return re.search(rf"(?<!\w){re.escape(e)}(?!\w)", r) is not None
        return e in r
    # Для діалогових відповідей із eval.jsonl: перетин змістових слів (>=4 букви)
    exp_words = set(re.findall(r"[а-яіїєґa-z0-9]{4,}", e))
    rep_words = set(re.findall(r"[а-яіїєґa-z0-9]{4,}", r))
    if not exp_words:
        return e in r
    overlap = len(exp_words & rep_words) / len(exp_words)
    return overlap >= 0.25

def _repetition_rate(text: str) -> float:
    words = text.lower().split()
    if len(words) < 2:
        return 0.0
    return round(1.0 - (len(set(words)) / len(words)), 4)

def run_baseline_evaluation(ckpt_path: str | None = None, progress_cb=None) -> dict:
    update_phase_status(2, "Виконується")
    if not BENCH_FILE.exists():
        update_phase_status(2, "Помилка")
        raise FileNotFoundError("Спочатку виконайте Фазу 1 (benchmark_v1.jsonl не знайдено)")

    model, config, tokenizer, weight_path = load_guppy(ckpt_path)
    items = [json.loads(line) for line in BENCH_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]

    exp_id = "EXP-BASE-001"
    exp_dir = DATA_DIR / "experiments" / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    results = []
    cat_stats = defaultdict(lambda: {"total": 0, "correct": 0, "empty": 0, "rep_sum": 0.0, "len_sum": 0})
    total_correct = 0
    total_empty = 0
    total_time = 0.0
    total_out_tokens = 0

    for idx, item in enumerate(items, 1):
        gen = generate_reply(model, config, tokenizer, item["prompt"], max_new_tokens=36)
        reply = gen["text"]
        ok = _score_item(reply, item["expected"], item.get("eval_method", "contains_keyword"))
        rep = _repetition_rate(reply)
        is_empty = len(reply) == 0

        total_correct += int(ok)
        total_empty += int(is_empty)
        total_time += gen["elapsed_sec"]
        total_out_tokens += gen["out_tokens"]

        cs = cat_stats[item["category"]]
        cs["total"] += 1
        cs["correct"] += int(ok)
        cs["empty"] += int(is_empty)
        cs["rep_sum"] += rep
        cs["len_sum"] += gen["out_tokens"]

        results.append({
            "id": item["id"],
            "category": item["category"],
            "split": item["split"],
            "prompt": item["prompt"],
            "expected": item["expected"],
            "reply": reply,
            "correct": ok,
            "repetition_rate": rep,
            "out_tokens": gen["out_tokens"],
            "elapsed_sec": round(gen["elapsed_sec"], 4),
        })
        if progress_cb and (idx % 20 == 0 or idx == len(items)):
            progress_cb(idx, len(items))

    with (exp_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(items)
    summary = {
        "exp_id": exp_id,
        "model": "GuppyLM",
        "checkpoint": str(weight_path),
        "evaluated_at": datetime.now().isoformat(),
        "total_items": n,
        "overall_accuracy": round((total_correct / n) * 100, 2) if n else 0.0,
        "empty_rate": round((total_empty / n) * 100, 2) if n else 0.0,
        "avg_tok_per_sec": round(total_out_tokens / total_time, 1) if total_time > 0 else 0.0,
        "total_time_sec": round(total_time, 2),
        "categories": {
            cat: {
                "accuracy": round((s["correct"] / s["total"]) * 100, 2),
                "empty_rate": round((s["empty"] / s["total"]) * 100, 2),
                "avg_repetition": round(s["rep_sum"] / s["total"], 3),
                "avg_out_tokens": round(s["len_sum"] / s["total"], 1),
            }
            for cat, s in cat_stats.items()
        },
    }

    (exp_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# GuppyLM Baseline Report (Фаза 2)",
        "",
        f"- **Дата:** {summary['evaluated_at']}",
        f"- **Чекпоінт:** `{summary['checkpoint']}`",
        f"- **Загальна точність:** **{summary['overall_accuracy']}%** ({total_correct}/{n})",
        f"- **Порожні відповіді:** {summary['empty_rate']}%",
        f"- **Швидкість на CPU:** {summary['avg_tok_per_sec']} tok/s (загалом {summary['total_time_sec']} с)",
        "",
        "## Результати за категоріями",
        "",
        "| Категорія | Точність | Порожні | Повтори | Сер. довжина (ток.) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for cat, m in summary["categories"].items():
        lines.append(f"| {cat} | {m['accuracy']}% | {m['empty_rate']}% | {m['avg_repetition']} | {m['avg_out_tokens']} |")

    report_md = "\n".join(lines) + "\n"
    (exp_dir / "GuppyLM_Baseline_Report.md").write_text(report_md, encoding="utf-8")

    with get_conn() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO experiments
               (exp_id, phase_id, model_name, hypothesis, intervention, status, metrics_json, evidence_status)
               VALUES (?, 2, 'GuppyLM', 'Фіксація контрольного baseline на 240 завданнях', 'none', 'Успішно', ?, 'Спостереження')""",
            (exp_id, json.dumps(summary, ensure_ascii=False)),
        )
        conn.commit()

    update_phase_status(2, "Успішно")
    return summary
