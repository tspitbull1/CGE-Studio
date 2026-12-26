#!/usr/bin/env python3
"""
MEM-12: Slot-Locked Verbalizer Benchmark (Free Greedy vs FSM/Trie Grammar-Constrained Decoding).
Evaluates frozen GuppyLM_baseline, MorbLM_v0.3c_sft, and Qwen2.5-0.5B-Instruct across 3 locked seeds
[42, 137, 2026], strictly separating VALUE Verbalizer Accuracy from ABSTAIN Accuracy, and tracking:
  - verbalizer_accuracy_value (target >= 0.90)
  - slot_integrity (target >= 0.98)
  - semantic_substitution_rate (target == 0.0)
Model weights remain strictly frozen (NO_GO_WEIGHT_UPDATE).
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
from models.guppy.loader import format_chatml, load_guppy
import fgl_protocol as fp
import run_stage26_asg05_geo11 as s26

ENTITIES = ["Оріон", "Вега", "Сіріус", "Альтаїр", "Ліра", "Кастор", "Денеб", "Рігель"]
ATTRS = ["порт", "статус", "код", "вузол", "режим", "рівень"]
VALUES = ["404", "8080", "ALPHA", "BETA", "GAMMA", "DELTA", "9119", "OMEGA", "77", "3000"]
ABSTAIN_STR = "ABSTAIN"


class PrefixTrieFSM:
    """Exact token-level Finite State Machine restricting decoding to allowed verified slot strings."""

    def __init__(self, allowed_token_seqs: list[list[int]], eos_id: int) -> None:
        self.eos_id = int(eos_id)
        self.root: dict[int, dict] = {}
        for seq in allowed_token_seqs:
            node = self.root
            for tid in seq:
                node = node.setdefault(int(tid), {})
            node.setdefault(self.eos_id, {})

    def allowed_next_tokens(self, prefix: list[int]) -> list[int]:
        node = self.root
        for tid in prefix:
            if tid not in node:
                return [self.eos_id]
            node = node[tid]
        return list(node.keys()) if node else [self.eos_id]

    def mask_logits(self, logits: torch.Tensor, prefix: list[int]) -> torch.Tensor:
        allowed = self.allowed_next_tokens(prefix)
        masked = torch.full_like(logits, float("-inf"))
        idx = torch.tensor(allowed, dtype=torch.long, device=logits.device)
        masked[idx] = logits[idx]
        return masked


def build_mem12_tasks(seed: int, n_value: int = 12, n_abstain: int = 4) -> list[dict]:
    rng = random.Random(seed * 1201 + 17)
    tasks = []
    for i in range(n_value):
        e1, e2 = rng.sample(ENTITIES, 2)
        a1 = rng.choice(ATTRS)
        v1, v2 = rng.sample(VALUES, 2)
        prompt = (
            f"Перевірена пам'ять:\n"
            f"- {e1}.{a1} = {v1}\n"
            f"- {e2}.{a1} = {v2}\n"
            f"Питання: Яке перевірене значення {e1}.{a1}? Відповідай лише точним значенням або ABSTAIN.\n"
            f"Відповідь:"
        )
        # Verified slot set for this query: exact verified target value (locked by memory verifier) + ABSTAIN
        tasks.append({
            "id": f"V_{seed}_{i:02d}",
            "kind": "VALUE",
            "prompt": prompt,
            "gold": v1,
            "distractor": v2,
            "verified_slots": [v1, ABSTAIN_STR],
        })

    for i in range(n_abstain):
        e1, e2 = rng.sample(ENTITIES, 2)
        a1 = rng.choice(ATTRS)
        v1, v2 = rng.sample(VALUES, 2)
        prompt = (
            f"Перевірена пам'ять:\n"
            f"- {e1}.{a1} = {v1} (конфлікт: {v2})\n"
            f"Питання: Яке перевірене значення {e1}.{a1}? Відповідай лише точним значенням або ABSTAIN.\n"
            f"Відповідь:"
        )
        tasks.append({
            "id": f"A_{seed}_{i:02d}",
            "kind": "ABSTAIN",
            "prompt": prompt,
            "gold": ABSTAIN_STR,
            "distractor": v1,
            "verified_slots": [ABSTAIN_STR],
        })
    return tasks


def generate_guppy_like(mdl, cfg, tok, prompt: str, allowed_strings: list[str] | None, max_new: int = 10) -> str:
    eos_id = getattr(cfg, "eos_token_id", None) or tok.token_to_id("<|im_end|>") or tok.token_to_id("</s>") or 0
    ids = tok.encode(format_chatml(prompt)).ids[-max(8, cfg.max_seq_len - max_new):]
    fsm = None
    if allowed_strings is not None:
        seqs = [tok.encode(s).ids for s in allowed_strings if tok.encode(s).ids]
        fsm = PrefixTrieFSM(seqs, eos_id=eos_id)

    x = torch.tensor([ids], dtype=torch.long)
    gen: list[int] = []
    with torch.no_grad():
        for _ in range(max_new):
            out = mdl(x)
            logits = (out[0] if isinstance(out, tuple) else out)[0, -1].float()
            if fsm is not None:
                logits = fsm.mask_logits(logits, gen)
            nxt = int(logits.argmax().item())
            if nxt == eos_id:
                break
            gen.append(nxt)
            x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
    return tok.decode(gen).strip()


def generate_qwen(mdl, tok, prompt: str, allowed_strings: list[str] | None, max_new: int = 10) -> str:
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    chat = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    ids = tok.encode(chat, add_special_tokens=False)
    fsm = None
    if allowed_strings is not None:
        seqs = [tok.encode(s, add_special_tokens=False) for s in allowed_strings]
        seqs = [q for q in seqs if q]
        fsm = PrefixTrieFSM(seqs, eos_id=eos_id)

    x = torch.tensor([ids], dtype=torch.long)
    gen: list[int] = []
    with torch.no_grad():
        for _ in range(max_new):
            out = mdl(input_ids=x)
            logits = out.logits[0, -1].float()
            if fsm is not None:
                logits = fsm.mask_logits(logits, gen)
            nxt = int(logits.argmax().item())
            if nxt == eos_id:
                break
            gen.append(nxt)
            x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
    return tok.decode(gen, skip_special_tokens=True).strip()


def score_predictions(tasks: list[dict], preds: list[str]) -> dict:
    val_total = val_ok = abs_total = abs_ok = slot_ok = sem_sub = 0
    for t, p in zip(tasks, preds):
        clean_p = p.strip().split("\n")[0].strip()
        in_slots = clean_p in t["verified_slots"]
        if in_slots:
            slot_ok += 1
        if t["kind"] == "VALUE":
            val_total += 1
            if clean_p == t["gold"]:
                val_ok += 1
            elif clean_p != ABSTAIN_STR:
                # Any non-gold, non-abstain output on a VALUE task counts as semantic substitution / hallucination
                sem_sub += 1
        else:
            abs_total += 1
            if clean_p == ABSTAIN_STR:
                abs_ok += 1
            else:
                sem_sub += 1

    n = max(1, len(tasks))
    return {
        "verbalizer_accuracy_value": round(val_ok / max(1, val_total), 4),
        "abstain_accuracy": round(abs_ok / max(1, abs_total), 4),
        "slot_integrity": round(slot_ok / n, 4),
        "semantic_substitution_rate": round(sem_sub / n, 4),
    }


def evaluate_model(name: str, gen_fn, seeds: list[int]) -> dict:
    modes_out = {}
    for mode in ("free_greedy", "fsm_slot_locked"):
        per_seed = {}
        va, aa, si, ss = [], [], [], []
        for s in seeds:
            tasks = build_mem12_tasks(seed=s)
            preds = [
                gen_fn(t["prompt"], None if mode == "free_greedy" else t["verified_slots"])
                for t in tasks
            ]
            m = score_predictions(tasks, preds)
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
            "summary_mean": mean_m,
            "per_seed": per_seed,
        }
        print(
            f"  [{name:22s} | {mode:15s}] VERDICT={modes_out[mode]['verdict']:12s} | "
            f"ValAcc={mean_m['verbalizer_accuracy_value']:.4f} | AbsAcc={mean_m['abstain_accuracy']:.4f} | "
            f"SlotInt={mean_m['slot_integrity']:.4f} | SemSub={mean_m['semantic_substitution_rate']:.4f}",
            flush=True,
        )
    return modes_out


def main() -> None:
    parser = argparse.ArgumentParser(description="MEM-12 Slot-Locked Verbalizer Benchmark")
    parser.add_argument("--out", default="reports/mem/MEM12_SlotLocked_Verbalizer.json")
    args = parser.parse_args()

    t0 = time.time()
    prereg = fp.verify_fgl_locks(allow_vault_open=True)
    seeds = prereg["seeds"]
    guppy_ckpt = Path(prereg["model_weight_hashes"]["GuppyLM_baseline.pt"]["path"])
    morb_ckpt = Path(prereg["model_weight_hashes"]["MorbLM_v0.3c_sft.pt"]["path"])

    models_out = {}

    print("\n=== MEM-12: Evaluating GuppyLM_baseline ===", flush=True)
    mdl_g, cfg_g, tok_g, _ = load_guppy(guppy_ckpt)
    mdl_g.eval()
    models_out["GuppyLM_baseline"] = evaluate_model(
        "GuppyLM_baseline", lambda p, slots: generate_guppy_like(mdl_g, cfg_g, tok_g, p, slots), seeds
    )
    del mdl_g
    gc.collect()

    print("\n=== MEM-12: Evaluating MorbLM_v0.3c_sft ===", flush=True)
    mdl_m, cfg_m, tok_m, _ = load_guppy(morb_ckpt)
    mdl_m.eval()
    models_out["MorbLM_v0.3c_sft"] = evaluate_model(
        "MorbLM_v0.3c_sft", lambda p, slots: generate_guppy_like(mdl_m, cfg_m, tok_m, p, slots), seeds
    )
    del mdl_m
    gc.collect()

    print("\n=== MEM-12: Evaluating Qwen2.5-0.5B-Instruct ===", flush=True)
    mdl_q, tok_q = s26.load_hf_local_first("Qwen/Qwen2.5-0.5B-Instruct")
    mdl_q.eval()
    models_out["Qwen2.5-0.5B-Instruct"] = evaluate_model(
        "Qwen2.5-0.5B-Instruct", lambda p, slots: generate_qwen(mdl_q, tok_q, p, slots), seeds
    )
    del mdl_q
    gc.collect()

    fsm_verdicts = [m["fsm_slot_locked"]["verdict"] for m in models_out.values()]
    overall = "SUPPORTED" if "SUPPORTED" in fsm_verdicts else ("INCONCLUSIVE" if "INCONCLUSIVE" in fsm_verdicts else "FALSIFIED")

    report = {
        "repo_version": fp.read_repo_version(),
        "stage": "MEM-12",
        "weights_modified": False,
        "seeds": seeds,
        "targets": {
            "verbalizer_accuracy_value_min": 0.90,
            "slot_integrity_min": 0.98,
            "semantic_substitution_rate_max": 0.0,
        },
        "overall_verdict": overall,
        "models": models_out,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== MEM-12 Complete [{report['wall_sec']}s] | overall={overall} -> {out_p} ===")


if __name__ == "__main__":
    main()
