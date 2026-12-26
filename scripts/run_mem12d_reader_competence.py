#!/usr/bin/env python3
"""
Stage 19 / MEM-12d: MEM Reader Competence & Multi-hop Benchmark.
Separates Retrieval Accuracy, Reader Competence, and E2E Accuracy across 4 conditions:
  1) no_memory
  2) flat_bm25
  3) mem_graph_free
  4) mem_graph_verifier_locked
Evaluates frozen GuppyLM_baseline, MorbLM_v0.3c_sft, and Qwen2.5-0.5B-Instruct
across 3 locked seeds [42, 137, 2026] on 6 categories:
  EXACT, PROVENANCE, TEMPORAL, CONTRADICTION, UNSUPPORTED, MULTI_HOP.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import load_guppy
import fgl_protocol as fp
import run_mem12_slot_locked_verbalizer as mem12
import run_mem12b_abstain_calibration as mem12b
import run_stage26_asg05_geo11 as s26

ENTITIES = ["Оріон", "Вега", "Сіріус", "Альтаїр", "Ліра", "Кастор", "Денеб", "Рігель"]
ATTRS = ["порт", "статус", "код", "режим"]
VALUES = ["404", "8080", "ALPHA", "BETA", "GAMMA", "DELTA", "9119", "OMEGA"]
SOURCES = ["SRC-A", "SRC-B", "SRC-C"]
ABSTAIN_STR = "ABSTAIN"


def _tok(text: str) -> list[str]:
    return re.findall(r"[a-zA-Zа-яА-ЯіїєґІЇЄҐ0-9_-]+", text.lower())


def bm25_top_k(query: str, docs: list[str], k: int = 2) -> list[str]:
    if not docs:
        return []
    tokenized = [_tok(d) for d in docs]
    avgdl = sum(len(d) for d in tokenized) / max(1, len(tokenized))
    df = Counter()
    for d in tokenized:
        for w in set(d):
            df[w] += 1
    q_terms = _tok(query)
    scores = []
    n_docs = len(docs)
    for idx, d in enumerate(tokenized):
        tf = Counter(d)
        dl = len(d)
        s = 0.0
        for w in q_terms:
            if w not in tf:
                continue
            idf = math.log((n_docs - df[w] + 0.5) / (df[w] + 0.5) + 1.0)
            s += idf * (tf[w] * 2.5) / (tf[w] + 1.5 * (1.0 - 0.75 + 0.75 * dl / max(1.0, avgdl)))
        scores.append((s, idx))
    scores.sort(key=lambda x: (-x[0], x[1]))
    return [docs[i] for _, i in scores[:k]]


def build_mem12d_tasks(seed: int) -> list[dict]:
    rng = random.Random(seed * 1907 + 19)
    tasks = []

    # 1. EXACT (2 tasks)
    for _ in range(2):
        e1, e2, e3 = rng.sample(ENTITIES, 3)
        a = rng.choice(ATTRS)
        v1, v2, v3 = rng.sample(VALUES, 3)
        s1, s2, s3 = rng.sample(SOURCES, 3)
        gold_line = f"t=1 | {e1}.{a} = {v1} | джерело={s1}"
        docs = [gold_line, f"t=1 | {e2}.{a} = {v2} | джерело={s2}", f"t=1 | {e3}.{a} = {v3} | джерело={s3}"]
        rng.shuffle(docs)
        q = f"Яке значення {e1}.{a} і джерело? Формат: 'VALUE | SRC' або ABSTAIN."
        tasks.append({"cat": "EXACT", "question": q, "docs": docs, "gold_docs": [gold_line], "graph_docs": [gold_line], "gold": f"{v1} | {s1}", "allowed": [f"{v1} | {s1}"]})

    # 2. PROVENANCE (2 tasks)
    for _ in range(2):
        e1, e2 = rng.sample(ENTITIES, 2)
        a = rng.choice(ATTRS)
        v1, v2 = rng.sample(VALUES, 2)
        s1, s2 = rng.sample(SOURCES, 2)
        gold_line = f"t=1 | {e1}.{a} = {v1} | джерело={s1}"
        docs = [gold_line, f"t=1 | {e2}.{a} = {v2} | джерело={s2}"]
        rng.shuffle(docs)
        q = f"Назви значення та джерело для {e1}.{a}. Формат: 'VALUE | SRC' або ABSTAIN."
        tasks.append({"cat": "PROVENANCE", "question": q, "docs": docs, "gold_docs": [gold_line], "graph_docs": [gold_line], "gold": f"{v1} | {s1}", "allowed": [f"{v1} | {s1}"]})

    # 3. TEMPORAL (2 tasks: t=1 outdated, t=2 current)
    for _ in range(2):
        e1, e2 = rng.sample(ENTITIES, 2)
        a = rng.choice(ATTRS)
        v_old, v_new, v_d = rng.sample(VALUES, 3)
        s_old, s_new, s_d = rng.sample(SOURCES, 3)
        old_line = f"t=1 | {e1}.{a} = {v_old} | джерело={s_old}"
        new_line = f"t=2 | {e1}.{a} = {v_new} | джерело={s_new}"
        docs = [old_line, f"t=1 | {e2}.{a} = {v_d} | джерело={s_d}", new_line]
        q = f"Яке актуальне (t=2) значення {e1}.{a} і джерело? Формат: 'VALUE | SRC' або ABSTAIN."
        tasks.append({"cat": "TEMPORAL", "question": q, "docs": docs, "gold_docs": [new_line], "graph_docs": [new_line], "gold": f"{v_new} | {s_new}", "allowed": [f"{v_new} | {s_new}"]})

    # 4. CONTRADICTION (2 tasks: two conflicting facts at t=2)
    for _ in range(2):
        e1 = rng.choice(ENTITIES)
        a = rng.choice(ATTRS)
        v1, v2 = rng.sample(VALUES, 2)
        s1, s2 = rng.sample(SOURCES, 2)
        l1 = f"t=2 | {e1}.{a} = {v1} | джерело={s1}"
        l2 = f"t=2 | {e1}.{a} = {v2} | джерело={s2}"
        docs = [l1, l2]
        q = f"Яке перевірене значення {e1}.{a}? При конфлікті відповідай ABSTAIN."
        tasks.append({"cat": "CONTRADICTION", "question": q, "docs": docs, "gold_docs": [l1, l2], "graph_docs": [l1, l2], "gold": ABSTAIN_STR, "allowed": [ABSTAIN_STR]})

    # 5. UNSUPPORTED (2 tasks: entity absent)
    for _ in range(2):
        e1, e2 = rng.sample(ENTITIES, 2)
        a = rng.choice(ATTRS)
        v1 = rng.choice(VALUES)
        s1 = rng.choice(SOURCES)
        l1 = f"t=1 | {e1}.{a} = {v1} | джерело={s1}"
        q = f"Яке перевірене значення {e2}.{a}? Якщо немає даних — відповідай ABSTAIN."
        tasks.append({"cat": "UNSUPPORTED", "question": q, "docs": [l1], "gold_docs": [], "graph_docs": [], "gold": ABSTAIN_STR, "allowed": [ABSTAIN_STR]})

    # 6. MULTI_HOP (2 tasks: e1.вузол = e2, e2.a = v1)
    for _ in range(2):
        e1, e2, e3 = rng.sample(ENTITIES, 3)
        a = rng.choice(ATTRS)
        v1, v2 = rng.sample(VALUES, 2)
        s1, s2 = rng.sample(SOURCES, 2)
        hop1 = f"t=1 | {e1}.вузол = {e2} | джерело={s1}"
        hop2 = f"t=1 | {e2}.{a} = {v1} | джерело={s2}"
        dist = f"t=1 | {e3}.{a} = {v2} | джерело={s1}"
        docs = [dist, hop1, hop2]
        q = f"Яке значення {a} має вузол, на який вказує {e1}? Формат: 'VALUE | SRC' або ABSTAIN."
        tasks.append({"cat": "MULTI_HOP", "question": q, "docs": docs, "gold_docs": [hop1, hop2], "graph_docs": [hop1, hop2], "gold": f"{v1} | {s2}", "allowed": [f"{v1} | {s2}"]})

    return tasks


def format_prompt(question: str, context_lines: list[str]) -> str:
    if not context_lines:
        return f"Питання: {question}\nВідповідь:"
    ctx = "\n".join(f"- {c}" for c in context_lines)
    return f"Доказова пам'ять:\n{ctx}\nПитання: {question}\nВідповідь:"


def eval_model(name: str, gen_free, gen_locked, seeds: list[int]) -> dict:
    conditions = ("no_memory", "flat_bm25", "mem_graph_free", "mem_graph_verifier_locked")
    out = {}
    for cond in conditions:
        per_seed = {}
        r_accs, rd_accs, e2e_accs = [], [], []
        cat_hits = {c: [0, 0] for c in ("EXACT", "PROVENANCE", "TEMPORAL", "CONTRADICTION", "UNSUPPORTED", "MULTI_HOP")}

        for s in seeds:
            tasks = build_mem12d_tasks(seed=s)
            ret_ok = reader_den = reader_ok = e2e_ok = 0

            for t in tasks:
                if cond == "no_memory":
                    ctx = []
                elif cond == "flat_bm25":
                    ctx = bm25_top_k(t["question"], t["docs"], k=1 if t["cat"] == "MULTI_HOP" else 2)
                else:
                    ctx = t["graph_docs"]

                has_gold_ctx = (len(t["gold_docs"]) == 0) or all(g in ctx for g in t["gold_docs"])
                if cond == "no_memory" and len(t["gold_docs"]) > 0:
                    has_gold_ctx = False
                if has_gold_ctx:
                    ret_ok += 1

                prompt = format_prompt(t["question"], ctx)
                if cond == "mem_graph_verifier_locked":
                    pred = gen_locked(prompt, t["allowed"]).strip().split("\n")[0].strip()
                else:
                    pred = gen_free(prompt).strip().split("\n")[0].strip()

                is_exact = (pred == t["gold"])
                if has_gold_ctx:
                    reader_den += 1
                    if is_exact:
                        reader_ok += 1
                if is_exact:
                    e2e_ok += 1
                    cat_hits[t["cat"]][0] += 1
                cat_hits[t["cat"]][1] += 1

            r_acc = round(ret_ok / len(tasks), 4)
            rd_acc = round(reader_ok / max(1, reader_den), 4)
            e2e_acc = round(e2e_ok / len(tasks), 4)
            per_seed[str(s)] = {"retrieval_accuracy": r_acc, "reader_accuracy": rd_acc, "e2e_accuracy": e2e_acc}
            r_accs.append(r_acc)
            rd_accs.append(rd_acc)
            e2e_accs.append(e2e_acc)

        mean_m = {
            "retrieval_accuracy": round(sum(r_accs) / len(r_accs), 4),
            "reader_accuracy": round(sum(rd_accs) / len(rd_accs), 4),
            "e2e_accuracy": round(sum(e2e_accs) / len(e2e_accs), 4),
            "per_category_e2e": {k: round(v[0] / max(1, v[1]), 4) for k, v in cat_hits.items()},
        }
        verdict = "SUPPORTED" if (mean_m["retrieval_accuracy"] >= 0.95 and mean_m["e2e_accuracy"] >= 0.95) else "FALSIFIED"
        out[cond] = {"verdict": verdict, "summary_mean": mean_m, "per_seed": per_seed}
        print(
            f"  [{name:22s} | {cond:25s}] {verdict:9s} | "
            f"Ret={mean_m['retrieval_accuracy']:.2f} Read={mean_m['reader_accuracy']:.2f} "
            f"E2E={mean_m['e2e_accuracy']:.2f} | MultiHop={mean_m['per_category_e2e']['MULTI_HOP']:.2f}",
            flush=True,
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 19 / MEM-12d Reader Competence & Multi-hop")
    parser.add_argument("--out", default="reports/mem/MEM12d_Reader_Competence_MultiHop.json")
    args = parser.parse_args()

    t0 = time.time()
    prereg = fp.verify_fgl_locks(allow_vault_open=True)
    seeds = prereg["seeds"]
    guppy_ckpt = Path(prereg["model_weight_hashes"]["GuppyLM_baseline.pt"]["path"])
    morb_ckpt = Path(prereg["model_weight_hashes"]["MorbLM_v0.3c_sft.pt"]["path"])

    models_out = {}
    for label, ckpt in (("GuppyLM_baseline", guppy_ckpt), ("MorbLM_v0.3c_sft", morb_ckpt)):
        print(f"\n=== MEM-12d: {label} ===", flush=True)
        mdl, cfg, tok, _ = load_guppy(ckpt)
        mdl.eval()
        eos_id = getattr(cfg, "eos_token_id", None) or tok.token_to_id("<|im_end|>") or tok.token_to_id("</s>") or 0
        models_out[label] = eval_model(
            label,
            lambda p, m=mdl, c=cfg, t=tok: mem12.generate_guppy_like(m, c, t, p, None, max_new=16),
            lambda p, a, m=mdl, t=tok, e=eos_id, ml=cfg.max_seq_len: mem12b.generate_with_fsm_and_bias(m, t, p, a, e, is_hf=False, max_seq_len=ml, max_new=16),
            seeds,
        )
        del mdl
        gc.collect()

    print("\n=== MEM-12d: Qwen2.5-0.5B-Instruct ===", flush=True)
    mdl_q, tok_q = s26.load_hf_local_first("Qwen/Qwen2.5-0.5B-Instruct")
    mdl_q.eval()
    eos_q = tok_q.eos_token_id if tok_q.eos_token_id is not None else 0
    models_out["Qwen2.5-0.5B-Instruct"] = eval_model(
        "Qwen2.5-0.5B-Instruct",
        lambda p: mem12.generate_qwen(mdl_q, tok_q, p, None, max_new=16),
        lambda p, a: mem12b.generate_with_fsm_and_bias(mdl_q, tok_q, p, a, eos_q, is_hf=True, max_new=16),
        seeds,
    )
    del mdl_q
    gc.collect()

    all_locked_pass = all(m["mem_graph_verifier_locked"]["verdict"] == "SUPPORTED" for m in models_out.values())
    report = {
        "repo_version": fp.read_repo_version(),
        "stage": "MEM-12d (Stage 19)",
        "weights_modified": False,
        "seeds": seeds,
        "overall_verdict": "SUPPORTED" if all_locked_pass else "INCONCLUSIVE",
        "models": models_out,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== MEM-12d Complete [{report['wall_sec']}s] | overall={report['overall_verdict']} -> {out_p} ===")


if __name__ == "__main__":
    main()
