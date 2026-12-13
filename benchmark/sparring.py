import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from benchmark.evaluator import _repetition_rate, _score_item
from database.repository import get_conn
from models.guppy.loader import generate_reply, load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"
GUPPY_CKPT = Path.home() / "guppylm" / "checkpoints" / "best_model.pt"
MORB_CKPT = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"

def _eval_model(ckpt_path: Path, items: list[dict]) -> dict:
    model, config, tokenizer, _ = load_guppy(ckpt_path)
    cat_hits = defaultdict(lambda: [0, 0])
    split_hits = defaultdict(lambda: [0, 0])
    total_ok, total_empty, total_time, total_toks = 0, 0, 0.0, 0
    replies = {}

    for it in items:
        gen = generate_reply(model, config, tokenizer, it["prompt"], max_new_tokens=36)
        rep = gen["text"]
        ok = _score_item(rep, it["expected"], it.get("eval_method", "contains_keyword"))
        total_ok += int(ok)
        total_empty += int(len(rep) == 0)
        total_time += gen["elapsed_sec"]
        total_toks += gen["out_tokens"]

        cat_hits[it["category"]][0] += int(ok)
        cat_hits[it["category"]][1] += 1
        split_hits[it["split"]][0] += int(ok)
        split_hits[it["split"]][1] += 1
        replies[it["id"]] = {"reply": rep, "ok": ok}

    n = len(items)
    return {
        "accuracy": round((total_ok / n) * 100, 2) if n else 0.0,
        "correct": total_ok,
        "total": n,
        "empty_rate": round((total_empty / n) * 100, 2) if n else 0.0,
        "tok_per_sec": round(total_toks / total_time, 1) if total_time > 0 else 0.0,
        "categories": {c: round((v[0] / v[1]) * 100, 2) for c, v in cat_hits.items()},
        "splits": {s: round((v[0] / v[1]) * 100, 2) for s, v in split_hits.items()},
        "replies": replies,
    }

def run_sparring_v02() -> dict:
    if not MORB_CKPT.exists():
        raise FileNotFoundError("MorbLM_v0.2.pt не знайдено. Спочатку виконайте Фазу 9.")

    items = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    g_res = _eval_model(GUPPY_CKPT, items)
    m_res = _eval_model(MORB_CKPT, items)

    improved, regressed = [], []
    for it in items:
        iid = it["id"]
        g_ok = g_res["replies"][iid]["ok"]
        m_ok = m_res["replies"][iid]["ok"]
        if (not g_ok) and m_ok:
            improved.append({"id": iid, "prompt": it["prompt"], "expected": it["expected"], "guppy": g_res["replies"][iid]["reply"], "morb": m_res["replies"][iid]["reply"]})
        elif g_ok and (not m_ok):
            regressed.append({"id": iid, "prompt": it["prompt"], "expected": it["expected"], "guppy": g_res["replies"][iid]["reply"], "morb": m_res["replies"][iid]["reply"]})

    delta_acc = round(m_res["accuracy"] - g_res["accuracy"], 2)
    report_dir = DATA_DIR / "knowledge_base"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "Sparring_Report_v02.md"

    lines = [
        "# ⚔️ Фінальний спаринг: GuppyLM vs MorbLM v0.2",
        "",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Завдань:** {len(items)} (120 diagnostic / 60 validation / 60 held-out)",
        "",
        "## Загальний результат",
        "| Метрика | GuppyLM (еталон) | MorbLM v0.2 | Різниця (Δ) |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Точність (усі 240)** | {g_res['accuracy']}% ({g_res['correct']}) | **{m_res['accuracy']}% ({m_res['correct']})** | **{delta_acc:+.2f} п.п.** |",
        f"| **Held-out (закриті 60)** | {g_res['splits'].get('held_out', 0)}% | **{m_res['splits'].get('held_out', 0)}%** | {m_res['splits'].get('held_out', 0) - g_res['splits'].get('held_out', 0):+.2f} п.п. |",
        f"| **Порожні відповіді** | {g_res['empty_rate']}% | {m_res['empty_rate']}% | {m_res['empty_rate'] - g_res['empty_rate']:+.2f} п.п. |",
        f"| **Швидкість (CPU)** | {g_res['tok_per_sec']} tok/s | {m_res['tok_per_sec']} tok/s | — |",
        "",
        "## За категоріями",
        "| Категорія | GuppyLM | MorbLM v0.2 | Δ |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for c in g_res["categories"]:
        gv, mv = g_res["categories"][c], m_res["categories"][c]
        lines.append(f"| {c} | {gv}% | {mv}% | {mv - gv:+.2f} п.п. |")

    lines += [
        "",
        f"## Парні зміни: покращено **{len(improved)}**, погіршено **{len(regressed)}**",
        "",
    ]
    if improved:
        lines.append("### Приклади, які MorbLM v0.2 виправила:")
        for ex in improved[:5]:
            lines.append(f"- **{ex['id']}** `{ex['prompt']}` → очік.: `{ex['expected']}` | Guppy: `{ex['guppy'][:60]}` | **Morb**: `{ex['morb'][:60]}`")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = {
        "guppy_acc": g_res["accuracy"],
        "morb_acc": m_res["accuracy"],
        "delta_acc": delta_acc,
        "heldout_guppy": g_res["splits"].get("held_out", 0),
        "heldout_morb": m_res["splits"].get("held_out", 0),
        "improved_count": len(improved),
        "regressed_count": len(regressed),
        "report_path": str(report_path),
    }

    with get_conn() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO experiments
               (exp_id, phase_id, model_name, hypothesis, intervention, status, metrics_json, evidence_status)
               VALUES ('EXP-SPAR-001', 9, 'MorbLM_v0.2', 'Фінальний спаринг 240 завдань проти GuppyLM', 'sparring_v02', 'Успішно', ?, ?)""",
            (json.dumps(summary, ensure_ascii=False), "Експериментально підтверджено" if delta_acc >= 0 else "Не підтверджено"),
        )
        conn.commit()
    return summary
