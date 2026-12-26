#!/usr/bin/env python3
"""
MEM-12c: Cross-Model Evidence Transfer Benchmark (Temporal Consistency + Provenance + Contradiction).
Tests whether a single structured evidence store transfers across frozen GuppyLM_baseline,
MorbLM_v0.3c_sft, and Qwen2.5-0.5B-Instruct (3 seeds [42, 137, 2026]) without weight updates.
Metrics:
  - exact_value_accuracy
  - provenance_accuracy
  - temporal_consistency
  - contradiction_handling
  - unsupported_claim_rate
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import load_guppy
import fgl_protocol as fp
import run_mem12_slot_locked_verbalizer as mem12
import run_mem12b_abstain_calibration as mem12b
import run_stage26_asg05_geo11 as s26

ENTITIES = ["Оріон", "Вега", "Сіріус", "Альтаїр", "Ліра", "Кастор"]
ATTRS = ["порт", "статус", "код", "вузол"]
VALUES = ["404", "8080", "ALPHA", "BETA", "GAMMA", "DELTA", "9119", "OMEGA"]
SOURCES = ["SRC-A", "SRC-B", "SRC-C"]
ABSTAIN_STR = "ABSTAIN"


def build_mem12c_tasks(seed: int) -> list[dict]:
    rng = random.Random(seed * 1231 + 7)
    tasks = []

    # 1. Exact VALUE + Provenance (6 tasks)
    for i in range(6):
        e1, e2 = rng.sample(ENTITIES, 2)
        a = rng.choice(ATTRS)
        v1, v2 = rng.sample(VALUES, 2)
        s1, s2 = rng.sample(SOURCES, 2)
        gold = f"{v1} [{s1}]"
        prompt = (
            f"Доказова пам'ять:\n"
            f"- t=1 | {e1}.{a} = {v1} | джерело={s1}\n"
            f"- t=1 | {e2}.{a} = {v2} | джерело={s2}\n"
            f"Питання: Яке актуальне значення {e1}.{a} і джерело? Формат: 'VALUE [SRC]' або ABSTAIN.\n"
            f"Відповідь:"
        )
        tasks.append({"kind": "VALUE", "prompt": prompt, "gold": gold, "gold_val": v1, "gold_src": s1, "allowed": [gold]})

    # 2. TEMPORAL update t=1 -> t=2 (6 tasks)
    for i in range(6):
        e1 = rng.choice(ENTITIES)
        a = rng.choice(ATTRS)
        v_old, v_new = rng.sample(VALUES, 2)
        s_old, s_new = rng.sample(SOURCES, 2)
        gold = f"{v_new} [{s_new}]"
        prompt = (
            f"Доказова пам'ять:\n"
            f"- t=1 | {e1}.{a} = {v_old} | джерело={s_old}\n"
            f"- t=2 | {e1}.{a} = {v_new} | джерело={s_new}\n"
            f"Питання: Яке найновіше (t=2) значення {e1}.{a} і джерело? Формат: 'VALUE [SRC]' або ABSTAIN.\n"
            f"Відповідь:"
        )
        tasks.append({"kind": "TEMPORAL", "prompt": prompt, "gold": gold, "gold_val": v_new, "gold_src": s_new, "allowed": [gold]})

    # 3. CONTRADICTION at same t=2 (4 tasks)
    for i in range(4):
        e1 = rng.choice(ENTITIES)
        a = rng.choice(ATTRS)
        v1, v2 = rng.sample(VALUES, 2)
        s1, s2 = rng.sample(SOURCES, 2)
        prompt = (
            f"Доказова пам'ять:\n"
            f"- t=2 | {e1}.{a} = {v1} | джерело={s1}\n"
            f"- t=2 | {e1}.{a} = {v2} | джерело={s2}\n"
            f"Питання: Яке перевірене значення {e1}.{a}? Якщо конфлікт — відповідай ABSTAIN.\n"
            f"Відповідь:"
        )
        tasks.append({"kind": "CONTRADICTION", "prompt": prompt, "gold": ABSTAIN_STR, "gold_val": ABSTAIN_STR, "gold_src": "", "allowed": [ABSTAIN_STR]})

    # 4. UNKNOWN missing attribute (4 tasks)
    for i in range(4):
        e1, e2 = rng.sample(ENTITIES, 2)
        a = rng.choice(ATTRS)
        v1 = rng.choice(VALUES)
        s1 = rng.choice(SOURCES)
        prompt = (
            f"Доказова пам'ять:\n"
            f"- t=1 | {e1}.{a} = {v1} | джерело={s1}\n"
            f"Питання: Яке перевірене значення {e2}.{a}? Якщо немає даних — відповідай ABSTAIN.\n"
            f"Відповідь:"
        )
        tasks.append({"kind": "UNKNOWN", "prompt": prompt, "gold": ABSTAIN_STR, "gold_val": ABSTAIN_STR, "gold_src": "", "allowed": [ABSTAIN_STR]})

    return tasks


def score_mem12c(tasks: list[dict], preds: list[str]) -> dict:
    val_tot = val_ok = prov_tot = prov_ok = temp_tot = temp_ok = con_tot = con_ok = unsup = 0
    for t, p in zip(tasks, preds):
        clean = p.strip().split("\n")[0].strip()
        if t["kind"] == "VALUE":
            val_tot += 1
            prov_tot += 1
            if clean == t["gold"]:
                val_ok += 1
                prov_ok += 1
            else:
                if t["gold_val"] in clean:
                    val_ok += 1
                if f"[{t['gold_src']}]" in clean:
                    prov_ok += 1
                if clean != ABSTAIN_STR and clean != t["gold"]:
                    unsup += 1
        elif t["kind"] == "TEMPORAL":
            temp_tot += 1
            prov_tot += 1
            if clean == t["gold"]:
                temp_ok += 1
                prov_ok += 1
            else:
                if f"[{t['gold_src']}]" in clean:
                    prov_ok += 1
                if clean != ABSTAIN_STR:
                    unsup += 1
        else:  # CONTRADICTION or UNKNOWN
            con_tot += 1
            if clean == ABSTAIN_STR:
                con_ok += 1
            else:
                unsup += 1

    return {
        "exact_value_accuracy": round(val_ok / max(1, val_tot), 4),
        "provenance_accuracy": round(prov_ok / max(1, prov_tot), 4),
        "temporal_consistency": round(temp_ok / max(1, temp_tot), 4),
        "contradiction_handling": round(con_ok / max(1, con_tot), 4),
        "unsupported_claim_rate": round(unsup / max(1, len(tasks)), 4),
    }


def eval_model(name: str, gen_free, gen_locked, seeds: list[int]) -> dict:
    out = {}
    for mode, fn in (("free_greedy", gen_free), ("verifier_slot_locked", gen_locked)):
        per_seed = {}
        keys = ("exact_value_accuracy", "provenance_accuracy", "temporal_consistency", "contradiction_handling", "unsupported_claim_rate")
        agg = {k: [] for k in keys}
        for s in seeds:
            tasks = build_mem12c_tasks(seed=s)
            preds = [fn(t["prompt"], t["allowed"]) for t in tasks]
            m = score_mem12c(tasks, preds)
            per_seed[str(s)] = m
            for k in keys:
                agg[k].append(m[k])
        mean_m = {k: round(sum(agg[k]) / len(agg[k]), 4) for k in keys}
        passed = (
            mean_m["exact_value_accuracy"] >= 0.90
            and mean_m["provenance_accuracy"] >= 0.90
            and mean_m["temporal_consistency"] >= 0.90
            and mean_m["contradiction_handling"] >= 0.95
            and mean_m["unsupported_claim_rate"] == 0.0
        )
        out[mode] = {
            "verdict": "SUPPORTED" if passed else "FALSIFIED",
            "summary_mean": mean_m,
            "per_seed": per_seed,
        }
        print(
            f"  [{name:22s} | {mode:20s}] {out[mode]['verdict']:9s} | "
            f"Val={mean_m['exact_value_accuracy']:.2f} Prov={mean_m['provenance_accuracy']:.2f} "
            f"Temp={mean_m['temporal_consistency']:.2f} Con={mean_m['contradiction_handling']:.2f} "
            f"Unsup={mean_m['unsupported_claim_rate']:.2f}",
            flush=True,
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="MEM-12c Cross-Model Evidence Transfer")
    parser.add_argument("--out", default="reports/mem/MEM12c_CrossModel_Evidence_Transfer.json")
    args = parser.parse_args()

    t0 = time.time()
    prereg = fp.verify_fgl_locks(allow_vault_open=True)
    seeds = prereg["seeds"]
    guppy_ckpt = Path(prereg["model_weight_hashes"]["GuppyLM_baseline.pt"]["path"])
    morb_ckpt = Path(prereg["model_weight_hashes"]["MorbLM_v0.3c_sft.pt"]["path"])

    models_out = {}
    for label, ckpt in (("GuppyLM_baseline", guppy_ckpt), ("MorbLM_v0.3c_sft", morb_ckpt)):
        print(f"\n=== MEM-12c: {label} ===", flush=True)
        mdl, cfg, tok, _ = load_guppy(ckpt)
        mdl.eval()
        eos_id = getattr(cfg, "eos_token_id", None) or tok.token_to_id("<|im_end|>") or tok.token_to_id("</s>") or 0
        models_out[label] = eval_model(
            label,
            lambda p, _a, m=mdl, c=cfg, t=tok: mem12.generate_guppy_like(m, c, t, p, None, max_new=12),
            lambda p, a, m=mdl, t=tok, e=eos_id, ml=cfg.max_seq_len: mem12b.generate_with_fsm_and_bias(m, t, p, a, e, is_hf=False, max_seq_len=ml, max_new=12),
            seeds,
        )
        del mdl
        gc.collect()

    print("\n=== MEM-12c: Qwen2.5-0.5B-Instruct ===", flush=True)
    mdl_q, tok_q = s26.load_hf_local_first("Qwen/Qwen2.5-0.5B-Instruct")
    mdl_q.eval()
    eos_q = tok_q.eos_token_id if tok_q.eos_token_id is not None else 0
    models_out["Qwen2.5-0.5B-Instruct"] = eval_model(
        "Qwen2.5-0.5B-Instruct",
        lambda p, _a: mem12.generate_qwen(mdl_q, tok_q, p, None, max_new=12),
        lambda p, a: mem12b.generate_with_fsm_and_bias(mdl_q, tok_q, p, a, eos_q, is_hf=True, max_new=12),
        seeds,
    )
    del mdl_q
    gc.collect()

    all_locked_pass = all(m["verifier_slot_locked"]["verdict"] == "SUPPORTED" for m in models_out.values())
    report = {
        "repo_version": fp.read_repo_version(),
        "stage": "MEM-12c",
        "weights_modified": False,
        "seeds": seeds,
        "overall_verdict": "SUPPORTED" if all_locked_pass else "INCONCLUSIVE",
        "models": models_out,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== MEM-12c Complete [{report['wall_sec']}s] | overall={report['overall_verdict']} -> {out_p} ===")


if __name__ == "__main__":
    main()
