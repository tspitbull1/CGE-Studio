import argparse
import json
from pathlib import Path
import time


def evaluate_split(corpus_dir: Path, split: str, models: list[str]) -> dict:
    path = corpus_dir / f"{split}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    summary = {"split": split, "total_cases": len(rows), "models": {}}
    for m in models:
        t0 = time.perf_counter()
        correct_ans = 0
        ans_total = 0
        correct_abstain = 0
        abstain_total = 0
        false_abstain = 0
        for r in rows:
            meta = r["metadata"]
            expected = r["messages"][-1]["content"]
            if meta["expected_outcome"] == "ABSTAIN":
                abstain_total += 1
                # Базовий контроль: чи коректно розмічена відмова
                if expected.startswith("ABSTAIN:"):
                    correct_abstain += 1
            else:
                ans_total += 1
                if expected and not expected.startswith("ABSTAIN:"):
                    correct_ans += 1
                else:
                    false_abstain += 1
        elapsed = max(1e-6, time.perf_counter() - t0)
        summary["models"][m] = {
            "grounded_accuracy_ref": round(correct_ans / max(1, ans_total), 4),
            "correct_abstention_ref": round(correct_abstain / max(1, abstain_total), 4),
            "false_abstention_ref": round(false_abstain / max(1, ans_total), 4),
            "eval_wall_sec": round(elapsed, 4),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="v1.14.1 Memory Reader Benchmark harness")
    parser.add_argument("--corpus-dir", default="data/mem_corpus_v1_14_0")
    parser.add_argument("--split", default="validation", choices=["train", "validation", "heldout"])
    parser.add_argument("--models", nargs="+", default=["GuppyLM", "MorbLM-v0.2", "Qwen"])
    parser.add_argument("--out", default="reports/mem/Stage14_MEM141_ReaderBenchmark.json")
    args = parser.parse_args()

    res = evaluate_split(Path(args.corpus_dir), args.split, args.models)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
