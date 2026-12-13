import json
import random
import re
from datetime import datetime
from pathlib import Path

from database.repository import update_phase_status

BENCH_DIR = Path.home() / "CGE_DATA" / "benchmarks"
GUPPY_DIR = Path.home() / "guppylm"

def _load_real_eval_pairs(limit: int = 180) -> list[dict]:
    pairs = []
    seen = set()

    # 1) Парсимо ChatML-діалоги з eval.jsonl
    eval_path = GUPPY_DIR / "data" / "eval.jsonl"
    if eval_path.exists():
        pattern = re.compile(
            r"<\|im_start\|>user\n(.*?)<\|im_end\|>\s*<\|im_start\|>assistant\n(.*?)<\|im_end\|>",
            re.DOTALL,
        )
        for line in eval_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                text = obj.get("text", "")
                for u, a in pattern.findall(text):
                    u_clean, a_clean = u.strip(), a.strip()
                    if u_clean and a_clean and u_clean not in seen:
                        seen.add(u_clean)
                        pairs.append({
                            "prompt": u_clean,
                            "expected": a_clean,
                            "subcategory": "guppy_eval",
                            "difficulty": "domain",
                            "source": "eval.jsonl",
                            "eval_method": "semantic_overlap",
                            "paraphrases": [],
                        })
            except Exception:
                continue

    # 2) Доповнюємо з guppy_commands.jsonl та companion_dataset.jsonl за потреби
    for fname in ("guppy_commands.jsonl", "companion_dataset.jsonl"):
        p = GUPPY_DIR / "data" / fname
        if not p.exists() or len(pairs) >= limit:
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if len(pairs) >= limit:
                break
            if not line.strip():
                continue
            try:
                msgs = json.loads(line).get("messages", [])
                if len(msgs) >= 2 and msgs[0].get("role") == "user" and msgs[1].get("role") == "assistant":
                    u_clean = msgs[0]["content"].strip()
                    a_clean = msgs[1]["content"].strip()
                    if u_clean and a_clean and u_clean not in seen:
                        seen.add(u_clean)
                        pairs.append({
                            "prompt": u_clean,
                            "expected": a_clean,
                            "subcategory": fname.replace(".jsonl", ""),
                            "difficulty": "domain",
                            "source": fname,
                            "eval_method": "semantic_overlap",
                            "paraphrases": [],
                        })
            except Exception:
                continue

    return pairs[:limit]

def _build_general_items(limit: int = 60) -> list[dict]:
    base = [
        ("Якщо А більше за Б, а Б більше за В, що більше: А чи В?", "А", "logic"),
        ("Усі коти — тварини. Мурчик — кіт. Чи є Мурчик твариною?", "так", "logic"),
        ("У коробці 5 яблук. Два забрали. Скільки залишилось?", "3", "logic"),
        ("Понеділок іде перед вівторком. Який день іде після понеділка?", "вівторок", "logic"),
        ("Вода замерзає при 0°C. На вулиці -5°C. Вода замерзне?", "так", "logic"),
        ("Якого типу покемон Пікачу?", "електричн", "pokemon"),
        ("Якого типу покемон Чармандер?", "вогнян", "pokemon"),
        ("Якого типу покемон Бульбазавр?", "трав", "pokemon"),
        ("Якого типу покемон Сквіртл?", "вод", "pokemon"),
        ("Привіт! Як твої справи?", "привіт", "ua_grammar"),
        ("Постав слово «книга» у множині.", "книги", "ua_grammar"),
        ("Який антонім до слова «день»?", "ніч", "ua_grammar"),
    ]
    items = []
    for i in range(limit):
        p, exp, sub = base[i % len(base)]
        items.append({
            "prompt": p,
            "expected": exp,
            "subcategory": sub,
            "difficulty": "general",
            "source": "cge_general",
            "eval_method": "contains_keyword",
            "paraphrases": [],
        })
    return items

def build_benchmark_v1(seed: int = 42) -> dict:
    update_phase_status(1, "Виконується")
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    domain_items = _load_real_eval_pairs(180)
    general_items = _build_general_items(240 - len(domain_items))

    categories = {
        "domain_dialogue": domain_items,
        "general_control": general_items,
    }

    all_records = []
    idx = 1
    for cat_name, items in categories.items():
        rng.shuffle(items)
        n = len(items)
        n_diag = int(n * 0.5)
        n_val = int(n * 0.25)
        for pos, item in enumerate(items):
            split = "diagnostic" if pos < n_diag else ("validation" if pos < n_diag + n_val else "held_out")
            all_records.append({
                "id": f"B2-{idx:04d}",
                "category": cat_name,
                "split": split,
                **item,
            })
            idx += 1

    jsonl_path = BENCH_DIR / "benchmark_v1.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    meta = {
        "version": "1.1-domain",
        "created_at": datetime.now().isoformat(),
        "seed": seed,
        "total_items": len(all_records),
        "categories": {k: len(v) for k, v in categories.items()},
        "file": str(jsonl_path),
    }
    (BENCH_DIR / "benchmark_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    update_phase_status(1, "Успішно")
    return meta
