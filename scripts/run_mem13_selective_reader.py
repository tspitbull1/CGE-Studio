#!/usr/bin/env python3
"""
MEM-13 (P1): Selective Reader Competence & Coverage-Risk Curve.
Evaluates non-leaky candidate_set_fsm across abstain logit-bias calibration levels
on frozen GuppyLM_baseline, MorbLM_v0.3c_sft, and Qwen2.5-0.5B-Instruct (3 seeds).
Tracks coverage, selective_accuracy, risk (1 - selective_accuracy on answered items),
and per-category breakdown (value, provenance, temporal, contradiction, unsupported).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from models.guppy.loader import load_guppy
import fgl_protocol as fp
import run_mem12b_abstain_calibration as mem12b
import run_stage26_asg05_geo11 as s26
import run_stage29_mem_gold_leakage_audit as s29

ABSTAIN_BIASES = (-10.0, -6.0, -4.0, -2.0, 0.0)


def eval_bias_curve(name: str, gen_biased, seeds: list[int]) -> dict:
    curve = []
    for bias in ABSTAIN_BIASES:
        coverages, sel_accs, risks = [], [], []
        cat_hits = {c: [0, 0] for c in ("EXACT", "TEMPORAL", "CONTRADICTION", "UNSUPPORTED")}
        for s in seeds:
            tasks = s29.build_non_leaky_tasks(seed=s)
            answered = correct_answered = 0
            for t in tasks:
                pred = gen_biased(t["prompt"], t["candidates"], bias).strip().split("\n")[0].strip()
                is_abstain_pred = (pred == s29.ABSTAIN_STR)
                if not is_abstain_pred:
                    answered += 1
                    if pred == t["gold"]:
                        correct_answered += 1
                cat_hits[t["cat"]][1] += 1
                if pred == t["gold"]:
                    cat_hits[t["cat"]][0] += 1

            cov = answered / len(tasks)
            sel_acc = (correct_answered / answered) if answered > 0 else 0.0
            risk = (1.0 - sel_acc) if answered > 0 else 0.0
            coverages.append(cov)
            sel_accs.append(sel_acc)
            risks.append(risk)

        point = {
            "abstain_bias": bias,
            "coverage": round(sum(coverages) / len(coverages), 4),
            "selective_accuracy": round(sum(sel_accs) / len(sel_accs), 4),
            "risk": round(sum(risks) / len(risks), 4),
            "per_category_accuracy": {k: round(v[0] / max(1, v[1]), 4) for k, v in cat_hits.items()},
        }
        curve.append(point)
        print(
            f"  [{name:22s} | bias={bias:5.1f}] cov={point['coverage']:.2f} | "
            f"sel_acc={point['selective_accuracy']:.2f} | risk={point['risk']:.2f}",
            flush=True,
        )
    return {"curve": curve}


def main() -> None:
    parser = argparse.ArgumentParser(description="MEM-13 (P1): Selective Reader Competence")
    parser.add_argument("--out", default="reports/mem/MEM13_Selective_Reader_Coverage_Risk.json")
    args = parser.parse_args()

    t0 = time.time()
    prereg = fp.verify_fgl_locks(allow_vault_open=True)
    seeds = prereg["seeds"]
    guppy_ckpt = Path(prereg["model_weight_hashes"]["GuppyLM_baseline.pt"]["path"])
    morb_ckpt = Path(prereg["model_weight_hashes"]["MorbLM_v0.3c_sft.pt"]["path"])

    models_out = {}
    for label, ckpt in (("GuppyLM_baseline", guppy_ckpt), ("MorbLM_v0.3c_sft", morb_ckpt)):
        print(f"\n=== MEM-13: {label} ===", flush=True)
        mdl, cfg, tok, _ = load_guppy(ckpt)
        mdl.eval()
        eos_id = getattr(cfg, "eos_token_id", None) or tok.token_to_id("<|im_end|>") or tok.token_to_id("</s>") or 0

        def _gen_g(p, cands, bias, m=mdl, t=tok, e=eos_id, ml=cfg.max_seq_len):
            # Temporarily patch abstain bias via logits processor wrapper
            orig_fn = mem12b.generate_with_fsm_and_bias
            return orig_fn(m, t, p, cands, e, abstain_bias=bias, is_hf=False, max_seq_len=ml, max_new=16)

        models_out[label] = eval_bias_curve(label, _gen_g, seeds)
        del mdl
        gc.collect()

    print("\n=== MEM-13: Qwen2.5-0.5B-Instruct ===", flush=True)
    mdl_q, tok_q = s26.load_hf_local_first("Qwen/Qwen2.5-0.5B-Instruct")
    mdl_q.eval()
    eos_q = tok_q.eos_token_id if tok_q.eos_token_id is not None else 0
    models_out["Qwen2.5-0.5B-Instruct"] = eval_bias_curve(
        "Qwen2.5-0.5B-Instruct",
        lambda p, cands, bias: mem12b.generate_with_fsm_and_bias(mdl_q, tok_q, p, cands, eos_q, abstain_bias=bias, is_hf=True, max_new=16),
        seeds,
    )
    del mdl_q
    gc.collect()

    report = {
        "repo_version": fp.read_repo_version(),
        "stage": "MEM-13 (Selective Reader Competence & Coverage-Risk Curve)",
        "weights_modified": False,
        "seeds": seeds,
        "provenance": {
            "git_commit": s29._git_commit(),
            "script_sha256": s29._sha256_file(Path(__file__).resolve()),
            "reference_model": "GuppyLM_baseline.pt",
            "candidate_model": "MorbLM_v0.3c_sft.pt",
        },
        "overall_verdict": "INCONCLUSIVE",
        "models": models_out,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== MEM-13 Complete [{report['wall_sec']}s] -> {out_p} ===")


if __name__ == "__main__":
    main()
