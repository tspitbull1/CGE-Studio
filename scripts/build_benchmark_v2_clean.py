import hashlib
import json
import random
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

DATA_DIR = Path.home() / "CGE_DATA"
SRC_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"
OUT_FILE = DATA_DIR / "benchmarks" / "benchmark_v2_clean.jsonl"
REPORT_OUT = Path.home() / "CGE-Studio" / "reports" / "v15" / "Benchmark_v2_Clean_Manifest.md"

SEED = 42
JACCARD_THRESH = 0.85

def norm_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    return re.sub(r"\s+", " ", s).strip()

def sha256_pair(p: str, e: str) -> str:
    return hashlib.sha256(f"{p}|{e}".encode("utf-8")).hexdigest()[:16]

def token_set(s: str) -> set[str]:
    return set(norm_text(s).split())

def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)

def main():
    raw = [json.loads(l) for l in SRC_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    n_raw = len(raw)

    # Рівень 1: Exact SHA-256
    seen_sha, lvl1 = set(), []
    for it in raw:
        h = sha256_pair(it["prompt"], it["expected"])
        if h not in seen_sha:
            seen_sha.add(h)
            lvl1.append(it)

    # Рівень 2: Normalized prompt + Jaccard >= 0.85
    seen_norm, kept_toks, clean = set(), [], []
    removed_near = 0
    for it in lvl1:
        np_txt = norm_text(it["prompt"])
        if np_txt in seen_norm:
            removed_near += 1
            continue
        tset = token_set(it["prompt"])
        if any(jaccard(tset, prev) >= JACCARD_THRESH for prev in kept_toks):
            removed_near += 1
            continue
        seen_norm.add(np_txt)
        kept_toks.append(tset)
        clean.append(it)

    # Рівень 3: Стратифікований спліт (40% diagnostic / 30% validation / 30% heldout)
    rng = random.Random(SEED)
    by_cat = defaultdict(list)
    for it in clean:
        cat = it.get("category") or it.get("eval_method") or "general"
        by_cat[cat].append(it)

    splits = {"diagnostic": [], "validation": [], "heldout": []}
    for cat in sorted(by_cat.keys()):
        grp = by_cat[cat]
        rng.shuffle(grp)
        n = len(grp)
        n_diag = max(1, int(round(0.40 * n))) if n >= 3 else 1
        n_val = max(1, int(round(0.30 * n))) if n >= 3 else (1 if n == 2 else 0)
        for i, item in enumerate(grp):
            new_it = dict(item)
            if i < n_diag:
                new_it["split"] = "diagnostic"
                splits["diagnostic"].append(new_it)
            elif i < n_diag + n_val:
                new_it["split"] = "validation"
                splits["validation"].append(new_it)
            else:
                new_it["split"] = "heldout"
                splits["heldout"].append(new_it)

    all_out = splits["diagnostic"] + splits["validation"] + splits["heldout"]
    OUT_FILE.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in all_out) + "\n", encoding="utf-8")

    # Перевірка ізоляції
    h_sets = {k: {sha256_pair(x["prompt"], x["expected"]) for x in v} for k, v in splits.items()}
    n_sets = {k: {norm_text(x["prompt"]) for x in v} for k, v in splits.items()}
    file_sha = hashlib.sha256(OUT_FILE.read_bytes()).hexdigest()[:16]

    md = f"""# 🧹 Benchmark v2 Clean Manifest (CGE Studio v1.5)
- **Дата:** {datetime.now().isoformat()}
- **Джерело:** `benchmark_v1.jsonl` (`{n_raw}` записів)
- **Вихідний файл:** `benchmark_v2_clean.jsonl` (`{len(all_out)}` записів, SHA-256: `{file_sha}`)
- **Seed стратифікації:** `{SEED}` | **Поріг Jaccard:** `{JACCARD_THRESH}`

## 1. Статистика очищення
- Після Рівня 1 (Exact SHA-256): **`{len(lvl1)}`** (видалено `{n_raw - len(lvl1)}`)
- Після Рівня 2 (Normalized + Jaccard ≥ {JACCARD_THRESH}): **`{len(clean)}`** (видалено `{removed_near}`)

## 2. Розподіл сплітів та перевірка ізоляції
| Спліт | Кількість | Перетин SHA-256 з іншими | Перетин Normalized з іншими |
| :--- | :---: | :---: | :---: |
| `diagnostic` | `{len(splits['diagnostic'])}` | `{len(h_sets['diagnostic'] & (h_sets['validation'] | h_sets['heldout']))}` | `{len(n_sets['diagnostic'] & (n_sets['validation'] | n_sets['heldout']))}` |
| `validation` | `{len(splits['validation'])}` | `{len(h_sets['validation'] & (h_sets['diagnostic'] | h_sets['heldout']))}` | `{len(n_sets['validation'] & (n_sets['diagnostic'] | n_sets['heldout']))}` |
| `heldout` | `{len(splits['heldout'])}` | `{len(h_sets['heldout'] & (h_sets['diagnostic'] | h_sets['validation']))}` | `{len(n_sets['heldout'] & (n_sets['diagnostic'] | n_sets['validation']))}` |
"""
    REPORT_OUT.write_text(md, encoding="utf-8")
    print(md)

if __name__ == "__main__":
    main()
