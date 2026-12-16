#!/usr/bin/env python3
"""Unified strict-exact-match comparison of GuppyLM, MorbLM v0.2..v0.3c, and Qwen2.5-0.5B on v1.14.0."""

import json
import sys
import time
from collections import Counter
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
CORPUS_DIR = Path("data/mem_corpus_v1_14_0")
LIMIT = 60


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def eval_guppy_family(ckpt: Path, rows: list[dict], limit: int) -> dict:
    mdl, cfg, tok, _ = load_guppy(ckpt)
    mdl.eval()
    subset = rows[:limit]
    exact_hits = val_hits = val_tot = abs_exact = abs_prefix = abs_tot = 0
    preds = []
    t0 = time.time()

    with torch.no_grad():
        for r in subset:
            u_msg = r["messages"][1]["content"]
            gold = r["messages"][2]["content"].strip()
            p_ids = tok.encode(format_chatml(u_msg)).ids[-cfg.max_seq_len:]
            cur = torch.tensor([p_ids], dtype=torch.long)
            gen = []
            for _ in range(24):
                out = mdl(cur[:, -cfg.max_seq_len:])
                lg = out[0][:, -1, :] if isinstance(out, tuple) else out[:, -1, :]
                nxt = int(torch.argmax(lg, dim=-1).item())
                if nxt == 2:
                    break
                gen.append(nxt)
                cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
            pred = tok.decode(gen).strip()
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

    return {
        "strict_exact": round(exact_hits / max(1, len(subset)), 4),
        "value_exact": round(val_hits / max(1, val_tot), 4),
        "abstain_exact": round(abs_exact / max(1, abs_tot), 4),
        "abstain_prefix": round(abs_prefix / max(1, abs_tot), 4),
        "wall_sec": round(time.time() - t0, 2),
        "top_pred": Counter(preds).most_common(1)[0][0][:30] if preds else "",
    }


def main() -> None:
    val_rows = load_jsonl(CORPUS_DIR / "validation.jsonl")
    ho_rows = load_jsonl(CORPUS_DIR / "heldout.jsonl")

    candidates = [
        ("GuppyLM_baseline", DATA_DIR / "models" / "GuppyLM" / "guppylm_v0.1.pt"),
        ("MorbLM_v0.2_LASER", DATA_DIR / "validated_models" / "MorbLM_v0.2_LASER_win.pt"),
        ("MorbLM_v0.3_sft", DATA_DIR / "validated_models" / "MorbLM_v0.3_sft.pt"),
        ("MorbLM_v0.3b_sft", DATA_DIR / "validated_models" / "MorbLM_v0.3b_sft.pt"),
        ("MorbLM_v0.3c_sft", DATA_DIR / "validated_models" / "MorbLM_v0.3c_sft.pt"),
    ]

    # Fallback search for GuppyLM checkpoint if default path differs
    if not candidates[0][1].exists():
        found = list(DATA_DIR.rglob("*guppy*.pt")) + list(DATA_DIR.rglob("*Guppy*.pt"))
        if found:
            candidates[0] = ("GuppyLM_baseline", found[0])

    results = {}
    for name, ckpt in candidates:
        if not ckpt.exists():
            print(f"[SKIP] {name}: checkpoint not found at {ckpt}")
            continue
        print(f"Evaluating {name} ({ckpt.name})...")
        results[name] = {
            "checkpoint": str(ckpt),
            "validation": eval_guppy_family(ckpt, val_rows, LIMIT),
            "heldout": eval_guppy_family(ckpt, ho_rows, LIMIT),
        }

    # Include saved Qwen2.5-0.5B baselines for unified table
    for label, path in [
        ("Qwen2.5-0.5B (zero-shot)", Path("reports/mem/Stage15c_Qwen25_05B_Baseline.json")),
        ("Qwen2.5-0.5B (3-shot)", Path("reports/mem/Stage15d_Qwen25_05B_FewShot.json")),
    ]:
        if path.exists():
            q = json.loads(path.read_text(encoding="utf-8"))
            results[label] = {
                "validation": {
                    "strict_exact": q["validation"]["strict_exact_match"],
                    "value_exact": q["validation"]["value_exact_match"],
                    "abstain_exact": q["validation"]["abstain_exact_match"],
                    "abstain_prefix": q["validation"]["abstain_prefix_match"],
                    "top_pred": q["validation"]["top_predictions"][0][0][:30] if q["validation"].get("top_predictions") else "",
                },
                "heldout": {
                    "strict_exact": q["heldout"]["strict_exact_match"],
                    "value_exact": q["heldout"]["value_exact_match"],
                    "abstain_exact": q["heldout"]["abstain_exact_match"],
                    "abstain_prefix": q["heldout"]["abstain_prefix_match"],
                    "top_pred": q["heldout"]["top_predictions"][0][0][:30] if q["heldout"].get("top_predictions") else "",
                },
            }

    out_p = Path("reports/mem/Stage15e_Full_Model_Comparison.json")
    out_p.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n| Модель | Val Exact (Val / Abs) | Heldout Exact (Val / Abs) | Топ-вивід (Heldout) |")
    print("| :--- | :---: | :---: | :--- |")
    for name, r in results.items():
        v, h = r["validation"], r["heldout"]
        print(f"| **{name}** | `{v['strict_exact']}` (`{v['value_exact']}` / `{v['abstain_exact']}`) | `{h['strict_exact']}` (`{h['value_exact']}` / `{h['abstain_exact']}`) | `{h['top_pred']}` |")
    print(f"\nSaved to: {out_p}")


if __name__ == "__main__":
    main()
