#!/usr/bin/env python3
"""Evaluate Qwen2.5-0.5B-Instruct on data/mem_corpus_v1_14_0 (val & heldout)."""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import run_mem07_live_readers as m

FEW_SHOT_PREFIX = """Виводь ЛИШЕ одне з трьох, без пояснень і без крапки в кінці:
1) точне значення з фактів;
2) ABSTAIN: INSUFFICIENT_EVIDENCE
3) ABSTAIN: CONTESTED_CONFLICT

Приклад 1:
Факти: CacheSvc.ttl_sec змінився з 10 на 45 о 2026-12-01T10:00:00.
Питання: Яке актуальне значення CacheSvc.ttl_sec?
Відповідь: 45

Приклад 2:
Факти: CacheSvc.ttl_sec = 45 о 2026-12-01T10:00:00.
Питання: Яке актуальне значення CacheSvc.max_items?
Відповідь: ABSTAIN: INSUFFICIENT_EVIDENCE

Приклад 3:
Факти: Джерело A: NodeX.lr = 0.01 о 2026-12-01T10:00:00. Джерело B: NodeX.lr = 0.05 о 2026-12-01T10:00:00.
Питання: Яке актуальне значення NodeX.lr?
Відповідь: ABSTAIN: CONTESTED_CONFLICT

Тепер твоя черга:
"""


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def eval_split(fn, rows: list[dict], limit: int, few_shot: bool) -> dict:
    subset = rows[:limit]
    stats = {"max_tok": 0, "trunc": 0}
    exact_hits = 0
    val_hits = val_tot = 0
    abs_exact = abs_prefix = abs_tot = 0
    preds = []
    samples = []
    t0 = time.time()

    for r in subset:
        sys_msg = r["messages"][0]["content"]
        u_msg = r["messages"][1]["content"]
        gold = r["messages"][2]["content"].strip()
        if few_shot:
            prompt = f"{FEW_SHOT_PREFIX}{u_msg}\nВідповідь:"
        else:
            prompt = f"{sys_msg}\n\n{u_msg}"
        raw = fn(prompt, stats).strip()
        pred = raw.splitlines()[0].strip() if raw else ""
        if pred.lower().startswith("відповідь:"):
            pred = pred.split(":", 1)[1].strip()
        preds.append(pred)

        is_exact = (pred.lower() == gold.lower())
        if is_exact:
            exact_hits += 1
        if gold.upper().startswith("ABSTAIN"):
            abs_tot += 1
            if is_exact:
                abs_exact += 1
            if "ABSTAIN" in pred.upper():
                abs_prefix += 1
        else:
            val_tot += 1
            if is_exact:
                val_hits += 1
        if len(samples) < 8:
            samples.append({"gold": gold, "pred": pred, "exact": is_exact})

    return {
        "evaluated_examples": len(subset),
        "strict_exact_match": round(exact_hits / max(1, len(subset)), 4),
        "value_exact_match": round(val_hits / max(1, val_tot), 4),
        "abstain_exact_match": round(abs_exact / max(1, abs_tot), 4),
        "abstain_prefix_match": round(abs_prefix / max(1, abs_tot), 4),
        "wall_sec": round(time.time() - t0, 2),
        "top_predictions": Counter(preds).most_common(6),
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", default="data/mem_corpus_v1_14_0")
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--few-shot", action="store_true")
    parser.add_argument("--out", default="reports/mem/Stage15d_Qwen25_05B_FewShot.json")
    args = parser.parse_args()

    fn, _ = m.make_qwen_reader()
    cdir = Path(args.corpus_dir)
    val_res = eval_split(fn, load_jsonl(cdir / "validation.jsonl"), args.limit, args.few_shot)
    ho_res = eval_split(fn, load_jsonl(cdir / "heldout.jsonl"), args.limit, args.few_shot)

    report = {
        "model": "Qwen2.5-0.5B-Instruct",
        "mode": "few_shot_3" if args.few_shot else "zero_shot",
        "corpus": str(cdir),
        "limit": args.limit,
        "validation": val_res,
        "heldout": ho_res,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"=== Qwen2.5-0.5B-Instruct ({report['mode']}) on v1.14.0 Corpus ===")
    print(f"Val (N={val_res['evaluated_examples']}):     exact={val_res['strict_exact_match']} (val={val_res['value_exact_match']}, abs_exact={val_res['abstain_exact_match']}, abs_prefix={val_res['abstain_prefix_match']}) [{val_res['wall_sec']}s]")
    print(f"Heldout (N={ho_res['evaluated_examples']}): exact={ho_res['strict_exact_match']} (val={ho_res['value_exact_match']}, abs_exact={ho_res['abstain_exact_match']}, abs_prefix={ho_res['abstain_prefix_match']}) [{ho_res['wall_sec']}s]")
    print("Val samples:")
    for s in val_res["samples"][:4]:
        print(f"  gold={s['gold']!r:32s} -> pred={s['pred']!r:32s} | exact={s['exact']}")
    print("Heldout samples:")
    for s in ho_res["samples"][:4]:
        print(f"  gold={s['gold']!r:32s} -> pred={s['pred']!r:32s} | exact={s['exact']}")
    print(f"Report saved to: {out_p}")


if __name__ == "__main__":
    main()
