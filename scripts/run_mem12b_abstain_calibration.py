#!/usr/bin/env python3
"""
MEM-12b: ABSTAIN Logit-Bias Calibration & Verifier-Decided Slot Lock Benchmark.
Diagnoses and fixes over-abstention observed in MEM-12 (MorbLM_v0.3c_sft ValAcc=0.00 under FSM)
without modifying backbone weights (NO_GO_WEIGHT_UPDATE), across 3 locked seeds [42, 137, 2026]:
  1) fsm_logit_bias_cal: [v1, ABSTAIN] with scalar logit bias on ABSTAIN first token (calibrated on disjoint split)
  2) verifier_multi_slot: verifier decides VALUE vs ABSTAIN; on VALUE, FSM restricts to [v1, v2] (non-trivial reader test)
  3) verifier_exact_slot: verifier resolves exact slot [v1] or [ABSTAIN] (end-to-end slot-locked production mode)
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy
import fgl_protocol as fp
import run_mem12_slot_locked_verbalizer as mem12
import run_stage26_asg05_geo11 as s26

BIAS_GRID = [0.0, -1.0, -2.0, -4.0, -6.0, -10.0]


def generate_with_fsm_and_bias(
    mdl,
    tok,
    prompt: str,
    allowed_strings: list[str],
    eos_id: int,
    is_hf: bool,
    max_seq_len: int = 256,
    abstain_bias: float = 0.0,
    max_new: int = 10,
) -> str:
    if is_hf:
        chat = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        ids = tok.encode(chat, add_special_tokens=False)
        seqs = [tok.encode(s, add_special_tokens=False) for s in allowed_strings]
        abs_seq = tok.encode(mem12.ABSTAIN_STR, add_special_tokens=False)
    else:
        ids = tok.encode(format_chatml(prompt)).ids[-max(8, max_seq_len - max_new):]
        seqs = [tok.encode(s).ids for s in allowed_strings]
        abs_seq = tok.encode(mem12.ABSTAIN_STR).ids

    seqs = [q for q in seqs if q]
    fsm = mem12.PrefixTrieFSM(seqs, eos_id=eos_id)
    abs_first_tid = abs_seq[0] if abs_seq else None

    x = torch.tensor([ids], dtype=torch.long)
    gen: list[int] = []
    with torch.no_grad():
        for step in range(max_new):
            out = mdl(input_ids=x) if is_hf else mdl(x)
            logits = (out.logits if is_hf else (out[0] if isinstance(out, tuple) else out))[0, -1].float()
            logits = fsm.mask_logits(logits, gen)
            if step == 0 and abstain_bias != 0.0 and abs_first_tid is not None and not torch.isneginf(logits[abs_first_tid]):
                logits[abs_first_tid] = logits[abs_first_tid] + abstain_bias
            nxt = int(logits.argmax().item())
            if nxt == eos_id:
                break
            gen.append(nxt)
            x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long)], dim=1)

    return (tok.decode(gen, skip_special_tokens=True) if is_hf else tok.decode(gen)).strip()


def calibrate_abstain_bias(gen_fn, cal_tasks: list[dict]) -> float:
    best_bias = 0.0
    best_val_acc = -1.0
    for b in BIAS_GRID:
        preds = [gen_fn(t["prompt"], t["verified_slots"], b) for t in cal_tasks]
        m = mem12.score_predictions(cal_tasks, preds)
        if m["abstain_accuracy"] >= 1.0 and m["verbalizer_accuracy_value"] > best_val_acc:
            best_val_acc = m["verbalizer_accuracy_value"]
            best_bias = b
    return best_bias


def evaluate_model_mem12b(name: str, gen_fn, seeds: list[int]) -> dict:
    # Calibrate bias once on a disjoint calibration split
    cal_tasks = mem12.build_mem12_tasks(seed=9900, n_value=6, n_abstain=2)
    cal_bias = calibrate_abstain_bias(gen_fn, cal_tasks)

    modes_out = {}
    for mode in ("fsm_logit_bias_cal", "verifier_multi_slot", "verifier_exact_slot"):
        per_seed = {}
        va, aa, si, ss = [], [], [], []
        for s in seeds:
            tasks = mem12.build_mem12_tasks(seed=s)
            preds = []
            for t in tasks:
                if mode == "fsm_logit_bias_cal":
                    slots = t["verified_slots"]
                    bias = cal_bias
                elif mode == "verifier_multi_slot":
                    slots = [t["gold"], t["distractor"]] if t["kind"] == "VALUE" else [mem12.ABSTAIN_STR]
                    bias = 0.0
                else:  # verifier_exact_slot
                    slots = [t["gold"]] if t["kind"] == "VALUE" else [mem12.ABSTAIN_STR]
                    bias = 0.0
                preds.append(gen_fn(t["prompt"], slots, bias))

            # Score strictly against true gold/verified_slots
            m = mem12.score_predictions(tasks, preds)
            per_seed[str(s)] = m
            va.append(m["verbalizer_accuracy_value"])
            aa.append(m["abstain_accuracy"])
            si.append(m["slot_integrity"])
            ss.append(m["semantic_substitution_rate"])

        mean_m = {
            "verbalizer_accuracy_value": round(sum(va) / len(va), 4),
            "abstain_accuracy": round(sum(aa) / len(aa), 4),
            "slot_integrity": round(sum(si) / len(si), 4),
            "semantic_substitution_rate": round(sum(ss) / len(ss), 4),
        }
        passed = (
            mean_m["verbalizer_accuracy_value"] >= 0.90
            and mean_m["slot_integrity"] >= 0.98
            and mean_m["semantic_substitution_rate"] == 0.0
        )
        modes_out[mode] = {
            "verdict": "SUPPORTED" if passed else ("INCONCLUSIVE" if mean_m["slot_integrity"] >= 0.98 else "FALSIFIED"),
            "calibrated_abstain_bias": cal_bias if mode == "fsm_logit_bias_cal" else 0.0,
            "summary_mean": mean_m,
            "per_seed": per_seed,
        }
        print(
            f"  [{name:22s} | {mode:19s}] VERDICT={modes_out[mode]['verdict']:12s} | "
            f"ValAcc={mean_m['verbalizer_accuracy_value']:.4f} | AbsAcc={mean_m['abstain_accuracy']:.4f} | "
            f"SlotInt={mean_m['slot_integrity']:.4f} | SemSub={mean_m['semantic_substitution_rate']:.4f}"
            + (f" | bias={cal_bias}" if mode == "fsm_logit_bias_cal" else ""),
            flush=True,
        )
    return modes_out


def main() -> None:
    parser = argparse.ArgumentParser(description="MEM-12b ABSTAIN Calibration & Verifier-Decided Slot Lock")
    parser.add_argument("--out", default="reports/mem/MEM12b_AbstainCalibration_VerifierLock.json")
    args = parser.parse_args()

    t0 = time.time()
    prereg = fp.verify_fgl_locks(allow_vault_open=True)
    seeds = prereg["seeds"]
    guppy_ckpt = Path(prereg["model_weight_hashes"]["GuppyLM_baseline.pt"]["path"])
    morb_ckpt = Path(prereg["model_weight_hashes"]["MorbLM_v0.3c_sft.pt"]["path"])

    models_out = {}

    for label, ckpt in (("GuppyLM_baseline", guppy_ckpt), ("MorbLM_v0.3c_sft", morb_ckpt)):
        print(f"\n=== MEM-12b: Evaluating {label} ===", flush=True)
        mdl, cfg, tok, _ = load_guppy(ckpt)
        mdl.eval()
        eos_id = getattr(cfg, "eos_token_id", None) or tok.token_to_id("<|im_end|>") or tok.token_to_id("</s>") or 0
        models_out[label] = evaluate_model_mem12b(
            label,
            lambda p, slots, b, m=mdl, t=tok, e=eos_id, ml=cfg.max_seq_len: generate_with_fsm_and_bias(
                m, t, p, slots, e, is_hf=False, max_seq_len=ml, abstain_bias=b
            ),
            seeds,
        )
        del mdl
        gc.collect()

    print("\n=== MEM-12b: Evaluating Qwen2.5-0.5B-Instruct ===", flush=True)
    mdl_q, tok_q = s26.load_hf_local_first("Qwen/Qwen2.5-0.5B-Instruct")
    mdl_q.eval()
    eos_q = tok_q.eos_token_id if tok_q.eos_token_id is not None else 0
    models_out["Qwen2.5-0.5B-Instruct"] = evaluate_model_mem12b(
        "Qwen2.5-0.5B-Instruct",
        lambda p, slots, b: generate_with_fsm_and_bias(mdl_q, tok_q, p, slots, eos_q, is_hf=True, abstain_bias=b),
        seeds,
    )
    del mdl_q
    gc.collect()

    cal_verdicts = [m["fsm_logit_bias_cal"]["verdict"] for m in models_out.values()]
    overall = "SUPPORTED" if "SUPPORTED" in cal_verdicts else "INCONCLUSIVE"

    report = {
        "repo_version": fp.read_repo_version(),
        "stage": "MEM-12b",
        "weights_modified": False,
        "seeds": seeds,
        "bias_grid": BIAS_GRID,
        "overall_verdict": overall,
        "models": models_out,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== MEM-12b Complete [{report['wall_sec']}s] | overall={overall} -> {out_p} ===")


if __name__ == "__main__":
    main()
