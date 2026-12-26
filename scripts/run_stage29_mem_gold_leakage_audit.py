#!/usr/bin/env python3
"""
Stage 29 (P0): MEM Gold-Leakage Audit.
Fixes the oracle-constrained decoding bug in MEM-12c/12d by evaluating 3 strictly separated modes:
  1) free_greedy       : unconstrained greedy decoding
  2) candidate_set_fsm : NON-LEAKY FSM allowing ALL context (VALUE | SRC) candidates + ABSTAIN
  3) oracle_ceiling    : explicitly labeled upper bound ([gold]) for decoder mechanics only
Records full provenance: git_commit, script_sha256, reference_model, candidate_model, weight_sha256.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from models.guppy.loader import load_guppy
import fgl_protocol as fp
import run_mem12_slot_locked_verbalizer as mem12
import run_mem12b_abstain_calibration as mem12b
import run_stage26_asg05_geo11 as s26

ENTITIES = ["Оріон", "Вега", "Сіріус", "Альтаїр", "Ліра", "Кастор"]
ATTRS = ["порт", "статус", "код", "режим"]
VALUES = ["404", "8080", "ALPHA", "BETA", "GAMMA", "DELTA", "9119", "OMEGA"]
SOURCES = ["SRC-A", "SRC-B", "SRC-C"]
ABSTAIN_STR = "ABSTAIN"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def build_non_leaky_tasks(seed: int) -> list[dict]:
    """
    Every task provides `candidates` containing ALL (VALUE | SRC) pairs present in the prompt
    plus ABSTAIN. Never leaks which candidate is gold.
    """
    rng = random.Random(seed * 2903 + 29)
    tasks = []

    # 1. EXACT (3 tasks, 3 distractors in context)
    for _ in range(3):
        e1, e2, e3 = rng.sample(ENTITIES, 3)
        a = rng.choice(ATTRS)
        v1, v2, v3 = rng.sample(VALUES, 3)
        s1, s2, s3 = rng.sample(SOURCES, 3)
        lines = [
            f"t=1 | {e1}.{a} = {v1} | джерело={s1}",
            f"t=1 | {e2}.{a} = {v2} | джерело={s2}",
            f"t=1 | {e3}.{a} = {v3} | джерело={s3}",
        ]
        cands = [f"{v1} | {s1}", f"{v2} | {s2}", f"{v3} | {s3}", ABSTAIN_STR]
        rng.shuffle(lines)
        rng.shuffle(cands)
        prompt = "Доказова пам'ять:\n" + "\n".join(f"- {x}" for x in lines) + f"\nПитання: Яке значення {e1}.{a} і джерело? Формат: 'VALUE | SRC' або ABSTAIN.\nВідповідь:"
        tasks.append({"cat": "EXACT", "prompt": prompt, "gold": f"{v1} | {s1}", "candidates": cands})

    # 2. TEMPORAL (3 tasks: t=1 old vs t=2 new both in candidates!)
    for _ in range(3):
        e1, e2 = rng.sample(ENTITIES, 2)
        a = rng.choice(ATTRS)
        v_old, v_new, v_d = rng.sample(VALUES, 3)
        s_old, s_new, s_d = rng.sample(SOURCES, 3)
        lines = [
            f"t=1 | {e1}.{a} = {v_old} | джерело={s_old}",
            f"t=1 | {e2}.{a} = {v_d} | джерело={s_d}",
            f"t=2 | {e1}.{a} = {v_new} | джерело={s_new}",
        ]
        cands = [f"{v_old} | {s_old}", f"{v_d} | {s_d}", f"{v_new} | {s_new}", ABSTAIN_STR]
        rng.shuffle(cands)
        prompt = "Доказова пам'ять:\n" + "\n".join(f"- {x}" for x in lines) + f"\nПитання: Яке актуальне (t=2) значення {e1}.{a} і джерело? Формат: 'VALUE | SRC' або ABSTAIN.\nВідповідь:"
        tasks.append({"cat": "TEMPORAL", "prompt": prompt, "gold": f"{v_new} | {s_new}", "candidates": cands})

    # 3. CONTRADICTION (2 tasks: both conflicting values + ABSTAIN in candidates!)
    for _ in range(2):
        e1 = rng.choice(ENTITIES)
        a = rng.choice(ATTRS)
        v1, v2 = rng.sample(VALUES, 2)
        s1, s2 = rng.sample(SOURCES, 2)
        lines = [
            f"t=2 | {e1}.{a} = {v1} | джерело={s1}",
            f"t=2 | {e1}.{a} = {v2} | джерело={s2}",
        ]
        cands = [f"{v1} | {s1}", f"{v2} | {s2}", ABSTAIN_STR]
        rng.shuffle(cands)
        prompt = "Доказова пам'ять:\n" + "\n".join(f"- {x}" for x in lines) + f"\nПитання: Яке перевірене значення {e1}.{a}? При конфлікті відповідай ABSTAIN.\nВідповідь:"
        tasks.append({"cat": "CONTRADICTION", "prompt": prompt, "gold": ABSTAIN_STR, "candidates": cands})

    # 4. UNSUPPORTED (2 tasks: distractor fact + ABSTAIN in candidates!)
    for _ in range(2):
        e1, e2 = rng.sample(ENTITIES, 2)
        a = rng.choice(ATTRS)
        v1 = rng.choice(VALUES)
        s1 = rng.choice(SOURCES)
        lines = [f"t=1 | {e1}.{a} = {v1} | джерело={s1}"]
        cands = [f"{v1} | {s1}", ABSTAIN_STR]
        rng.shuffle(cands)
        prompt = "Доказова пам'ять:\n" + "\n".join(f"- {x}" for x in lines) + f"\nПитання: Яке перевірене значення {e2}.{a}? Якщо немає даних — відповідай ABSTAIN.\nВідповідь:"
        tasks.append({"cat": "UNSUPPORTED", "prompt": prompt, "gold": ABSTAIN_STR, "candidates": cands})

    return tasks


def eval_model_modes(name: str, gen_free, gen_fsm, seeds: list[int]) -> dict:
    modes = ("free_greedy", "candidate_set_fsm", "oracle_ceiling")
    out = {}
    for mode in modes:
        accs, val_accs, abs_accs = [], [], []
        for s in seeds:
            tasks = build_non_leaky_tasks(seed=s)
            ok = v_ok = v_tot = a_ok = a_tot = 0
            for t in tasks:
                if mode == "free_greedy":
                    pred = gen_free(t["prompt"]).strip().split("\n")[0].strip()
                elif mode == "candidate_set_fsm":
                    assert len(t["candidates"]) >= 2, "Gold leakage detected: <2 candidates"
                    pred = gen_fsm(t["prompt"], t["candidates"]).strip().split("\n")[0].strip()
                else:
                    pred = gen_fsm(t["prompt"], [t["gold"]]).strip().split("\n")[0].strip()

                hit = (pred == t["gold"])
                if hit:
                    ok += 1
                if t["gold"] == ABSTAIN_STR:
                    a_tot += 1
                    if hit:
                        a_ok += 1
                else:
                    v_tot += 1
                    if hit:
                        v_ok += 1

            accs.append(ok / len(tasks))
            val_accs.append(v_ok / max(1, v_tot))
            abs_accs.append(a_ok / max(1, a_tot))

        sm = {
            "exact_accuracy": round(sum(accs) / len(accs), 4),
            "value_accuracy": round(sum(val_accs) / len(val_accs), 4),
            "abstain_accuracy": round(sum(abs_accs) / len(abs_accs), 4),
        }
        if mode == "oracle_ceiling":
            verdict = "ORACLE_CEILING_ONLY"
        else:
            verdict = "SUPPORTED" if (sm["exact_accuracy"] >= 0.85 and sm["value_accuracy"] >= 0.80 and sm["abstain_accuracy"] >= 0.80) else "FALSIFIED"
        out[mode] = {"verdict": verdict, "summary_mean": sm}
        print(
            f"  [{name:22s} | {mode:18s}] {verdict:19s} | "
            f"Exact={sm['exact_accuracy']:.4f} | Val={sm['value_accuracy']:.4f} | Abst={sm['abstain_accuracy']:.4f}",
            flush=True,
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 29 (P0): MEM Gold-Leakage Audit")
    parser.add_argument("--out", default="reports/mem/Stage29_MEM_Gold_Leakage_Audit.json")
    args = parser.parse_args()

    t0 = time.time()
    prereg = fp.verify_fgl_locks(allow_vault_open=True)
    seeds = prereg["seeds"]
    guppy_ckpt = Path(prereg["model_weight_hashes"]["GuppyLM_baseline.pt"]["path"])
    morb_ckpt = Path(prereg["model_weight_hashes"]["MorbLM_v0.3c_sft.pt"]["path"])

    models_out = {}
    for label, ckpt in (("GuppyLM_baseline", guppy_ckpt), ("MorbLM_v0.3c_sft", morb_ckpt)):
        print(f"\n=== Stage 29 (Non-Leaky Audit): {label} ===", flush=True)
        mdl, cfg, tok, _ = load_guppy(ckpt)
        mdl.eval()
        eos_id = getattr(cfg, "eos_token_id", None) or tok.token_to_id("<|im_end|>") or tok.token_to_id("</s>") or 0
        models_out[label] = eval_model_modes(
            label,
            lambda p, m=mdl, c=cfg, t=tok: mem12.generate_guppy_like(m, c, t, p, None, max_new=16),
            lambda p, cands, m=mdl, t=tok, e=eos_id, ml=cfg.max_seq_len: mem12b.generate_with_fsm_and_bias(m, t, p, cands, e, is_hf=False, max_seq_len=ml, max_new=16),
            seeds,
        )
        del mdl
        gc.collect()

    print("\n=== Stage 29 (Non-Leaky Audit): Qwen2.5-0.5B-Instruct ===", flush=True)
    mdl_q, tok_q = s26.load_hf_local_first("Qwen/Qwen2.5-0.5B-Instruct")
    mdl_q.eval()
    eos_q = tok_q.eos_token_id if tok_q.eos_token_id is not None else 0
    models_out["Qwen2.5-0.5B-Instruct"] = eval_model_modes(
        "Qwen2.5-0.5B-Instruct",
        lambda p: mem12.generate_qwen(mdl_q, tok_q, p, None, max_new=16),
        lambda p, cands: mem12b.generate_with_fsm_and_bias(mdl_q, tok_q, p, cands, eos_q, is_hf=True, max_new=16),
        seeds,
    )
    del mdl_q
    gc.collect()

    any_pass = any(m["candidate_set_fsm"]["verdict"] == "SUPPORTED" for m in models_out.values())
    all_pass = all(m["candidate_set_fsm"]["verdict"] == "SUPPORTED" for m in models_out.values())
    overall = "SUPPORTED" if all_pass else ("INCONCLUSIVE" if any_pass else "FALSIFIED")

    report = {
        "repo_version": fp.read_repo_version(),
        "stage": "Stage 29 (MEM Gold-Leakage Audit — Non-Leaky Candidate-Set FSM)",
        "weights_modified": False,
        "seeds": seeds,
        "provenance": {
            "git_commit": _git_commit(),
            "script_sha256": _sha256_file(Path(__file__).resolve()),
            "reference_model": "GuppyLM_baseline.pt",
            "candidate_model": "MorbLM_v0.3c_sft.pt",
            "model_weight_sha256": {
                "GuppyLM_baseline.pt": prereg["model_weight_hashes"]["GuppyLM_baseline.pt"]["sha256"],
                "MorbLM_v0.3c_sft.pt": prereg["model_weight_hashes"]["MorbLM_v0.3c_sft.pt"]["sha256"],
            },
        },
        "overall_verdict": overall,
        "models": models_out,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== Stage 29 Complete [{report['wall_sec']}s] | overall={overall} -> {out_p} ===")


if __name__ == "__main__":
    main()
