#!/usr/bin/env python3
"""
v1.19 Reader Baseline & Prompt Audit (Batched CPU-Optimized):
1. Preserves original system prompt (sys_msg) across all modes.
2. Generates per-sample disjoint random demo numbers (zero overlap with test facts/gold).
3. Tests demo-order permutation sensitivity.
4. Tests non-numeric format control demonstrations.
5. Runs counterfactual demo-swap leakage test (d1 -> d2 on identical test facts).
6. Compares batched greedy autoregressive generation vs batched log-prob constrained candidate extraction.
"""

import argparse
import json
import random
import re
import time
from collections import Counter
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NUM_POOL = [
    "17", "23", "37", "41", "53", "67", "73", "83", "89", "97",
    "0.03", "0.07", "0.13", "0.19", "0.31", "0.43", "0.61", "0.83",
]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def extract_numbers(text: str) -> set[str]:
    return {m.lower() for m in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", text, flags=re.IGNORECASE)}


def extract_fact_candidates(u_msg: str) -> list[str]:
    facts_part = u_msg.split("Питання:", 1)[0]
    no_ts = re.sub(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", " ", facts_part)
    cands = []
    for m in re.finditer(r"(?:=|на)\s*([A-Za-z0-9_.\-]+)", no_ts):
        tok = m.group(1).rstrip(".,;:")
        if tok and tok not in cands:
            cands.append(tok)
    for m in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", no_ts, flags=re.IGNORECASE):
        if m not in cands:
            cands.append(m)
    for ab in ("ABSTAIN: INSUFFICIENT_EVIDENCE", "ABSTAIN: CONTESTED_CONFLICT"):
        if ab not in cands:
            cands.append(ab)
    return cands


def sample_disjoint_numbers(forbidden: set[str], rng: random.Random, k: int = 4) -> list[str]:
    avail = [x for x in NUM_POOL if x.lower() not in forbidden]
    if len(avail) < k:
        avail = [str(x) for x in range(101, 250) if str(x) not in forbidden]
    return rng.sample(avail, k)


def build_demo_block(mode: str, nums: list[str], rng: random.Random) -> str:
    if mode == "non_numeric_3shot":
        demos = [
            ("Факти: AuthSvc.region змінився з eu-west-1 на us-east-1 о 2026-12-01T10:00:00.\nПитання: Яке актуальне значення AuthSvc.region?", "us-east-1"),
            ("Факти: AuthSvc.region = us-east-1 о 2026-12-01T10:00:00.\nПитання: Яке актуальне значення AuthSvc.tls_mode?", "ABSTAIN: INSUFFICIENT_EVIDENCE"),
            ("Факти: WorkerPool.mode змінився з sync на async о 2026-12-01T10:00:00.\nПитання: Яке актуальне значення WorkerPool.mode?", "async"),
        ]
    else:
        n1_old, n1_new, n2_old, n2_new = nums[:4]
        demos = [
            (f"Факти: CacheSvc.ttl_sec змінився з {n1_old} на {n1_new} о 2026-12-01T10:00:00.\nПитання: Яке актуальне значення CacheSvc.ttl_sec?", n1_new),
            (f"Факти: CacheSvc.ttl_sec = {n1_new} о 2026-12-01T10:00:00.\nПитання: Яке актуальне значення CacheSvc.max_items?", "ABSTAIN: INSUFFICIENT_EVIDENCE"),
            (f"Факти: NodeX.lr змінився з {n2_old} на {n2_new} о 2026-12-01T10:00:00.\nПитання: Яке актуальне значення NodeX.lr?", n2_new),
        ]
    if mode == "permuted_3shot":
        rng.shuffle(demos)
    parts = [f"Приклад {i + 1}:\n{q}\nВідповідь: {a}" for i, (q, a) in enumerate(demos)]
    return "\n\n".join(parts)


def format_chat_prompt(tok, sys_msg: str, user_body: str) -> str:
    strict_sys = (
        f"{sys_msg}\n"
        "Формат відповіді: виведи ЛИШЕ точне значення з фактів або код відмови "
        "(ABSTAIN: INSUFFICIENT_EVIDENCE або ABSTAIN: CONTESTED_CONFLICT), без пояснень і без крапки в кінці."
    )
    msgs = [
        {"role": "system", "content": strict_sys},
        {"role": "user", "content": user_body},
    ]
    if hasattr(tok, "apply_chat_template"):
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return f"{strict_sys}\n\n{user_body}\nВідповідь:"


def clean_prediction(raw: str) -> str:
    pred = raw.splitlines()[0].strip() if raw else ""
    if pred.lower().startswith("відповідь:"):
        pred = pred.split(":", 1)[1].strip()
    return pred.rstrip(".") if pred.endswith(".") and not pred.upper().startswith("ABSTAIN") else pred


def greedy_predict_batch(mdl, tok, prompts: list[str], batch_size: int = 8, max_new: int = 24) -> list[str]:
    orig_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    results = []
    try:
        with torch.no_grad():
            for i in range(0, len(prompts), batch_size):
                chunk = prompts[i : i + batch_size]
                enc = tok(chunk, return_tensors="pt", padding=True)
                in_len = enc["input_ids"].shape[1]
                out = mdl.generate(
                    **enc,
                    max_new_tokens=max_new,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
                for row in out:
                    raw = tok.decode(row[in_len:], skip_special_tokens=True).strip()
                    results.append(clean_prediction(raw))
    finally:
        tok.padding_side = orig_side
    return results


def score_candidates_batched(mdl, tok, prompt: str, candidates: list[str]) -> str:
    p_ids = tok.encode(prompt, add_special_tokens=False)
    valid = [(c, tok.encode(c, add_special_tokens=False)) for c in candidates]
    valid = [(c, ids) for c, ids in valid if ids]
    if not valid:
        return candidates[0]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    seqs = [p_ids + ids for _, ids in valid]
    max_len = max(len(s) for s in seqs)
    batch_ids = torch.tensor([s + [pad_id] * (max_len - len(s)) for s in seqs], dtype=torch.long)
    attn_mask = torch.tensor([[1] * len(s) + [0] * (max_len - len(s)) for s in seqs], dtype=torch.long)
    best_cand, best_score = valid[0][0], -1e18
    with torch.no_grad():
        logits = mdl(input_ids=batch_ids, attention_mask=attn_mask).logits
        log_probs = torch.log_softmax(logits, dim=-1)
        for k, (cand, c_ids) in enumerate(valid):
            tok_lps = [float(log_probs[k, len(p_ids) - 1 + j, c_ids[j]].item()) for j in range(len(c_ids))]
            score = sum(tok_lps) / len(tok_lps)
            if score > best_score:
                best_score = score
                best_cand = cand
    return best_cand


def eval_mode(mdl, tok, rows: list[dict], mode: str, batch_size: int = 8, seed: int = 42) -> dict:
    rng = random.Random(seed)
    t0 = time.time()
    prompts, demo_nums_list, golds, u_msgs = [], [], [], []

    for r in rows:
        sys_msg = r["messages"][0]["content"]
        u_msg = r["messages"][1]["content"]
        gold = r["messages"][2]["content"].strip()
        forbidden = extract_numbers(u_msg) | extract_numbers(gold)
        demo_nums = sample_disjoint_numbers(forbidden, rng, k=4)

        if mode == "zero_shot_sys":
            user_body = f"{u_msg}\nВідповідь:"
        else:
            demos = build_demo_block(mode, demo_nums, rng)
            user_body = f"{demos}\n\nТепер твоя черга:\n{u_msg}\nВідповідь:"

        prompts.append(format_chat_prompt(tok, sys_msg, user_body))
        demo_nums_list.append(demo_nums)
        golds.append(gold)
        u_msgs.append(u_msg)

    if mode == "constrained_candidate":
        preds = [
            score_candidates_batched(mdl, tok, pr, extract_fact_candidates(um))
            for pr, um in zip(prompts, u_msgs)
        ]
    else:
        preds = greedy_predict_batch(mdl, tok, prompts, batch_size=batch_size)

    exact = val_hit = val_tot = abs_hit = abs_pref = abs_tot = leak_hits = 0
    for pred, gold, demo_nums in zip(preds, golds, demo_nums_list):
        if mode in ("disjoint_3shot", "permuted_3shot") and pred.lower() in {x.lower() for x in demo_nums}:
            leak_hits += 1
        is_exact = (pred.lower() == gold.lower())
        if is_exact:
            exact += 1
        if gold.upper().startswith("ABSTAIN"):
            abs_tot += 1
            if is_exact:
                abs_hit += 1
            if "ABSTAIN" in pred.upper():
                abs_pref += 1
        else:
            val_tot += 1
            if is_exact:
                val_hit += 1

    return {
        "strict_exact": round(exact / max(1, len(rows)), 4),
        "value_exact": round(val_hit / max(1, val_tot), 4),
        "abstain_exact": round(abs_hit / max(1, abs_tot), 4),
        "abstain_prefix": round(abs_pref / max(1, abs_tot), 4),
        "demo_leakage_rate": round(leak_hits / max(1, len(rows)), 4) if mode in ("disjoint_3shot", "permuted_3shot") else None,
        "wall_sec": round(time.time() - t0, 2),
        "top_pred": Counter(preds).most_common(2),
    }


def eval_counterfactual_swap(mdl, tok, rows: list[dict], batch_size: int = 8, seed: int = 123) -> dict:
    rng = random.Random(seed)
    val_rows = [r for r in rows if not r["messages"][2]["content"].strip().upper().startswith("ABSTAIN")]
    prompts_a, prompts_b, meta = [], [], []

    for r in val_rows:
        sys_msg = r["messages"][0]["content"]
        u_msg = r["messages"][1]["content"]
        gold = r["messages"][2]["content"].strip()
        forbidden = extract_numbers(u_msg) | extract_numbers(gold)
        nums_a = sample_disjoint_numbers(forbidden, rng, k=4)
        nums_b = sample_disjoint_numbers(forbidden | set(nums_a), rng, k=4)

        prompts_a.append(format_chat_prompt(tok, sys_msg, f"{build_demo_block('disjoint_3shot', nums_a, rng)}\n\nТепер твоя черга:\n{u_msg}\nВідповідь:"))
        prompts_b.append(format_chat_prompt(tok, sys_msg, f"{build_demo_block('disjoint_3shot', nums_b, rng)}\n\nТепер твоя черга:\n{u_msg}\nВідповідь:"))
        meta.append((gold, nums_a, nums_b))

    preds_a = greedy_predict_batch(mdl, tok, prompts_a, batch_size=batch_size)
    preds_b = greedy_predict_batch(mdl, tok, prompts_b, batch_size=batch_size)

    flips = leaked_a = leaked_b = 0
    examples = []
    for (gold, nums_a, nums_b), pred_a, pred_b in zip(meta, preds_a, preds_b):
        if pred_a != pred_b:
            flips += 1
        if pred_a.lower() in {x.lower() for x in nums_a}:
            leaked_a += 1
        if pred_b.lower() in {x.lower() for x in nums_b}:
            leaked_b += 1
        if len(examples) < 5:
            examples.append({
                "gold": gold,
                "demo_a_ans": [nums_a[1], nums_a[3]],
                "pred_a": pred_a,
                "demo_b_ans": [nums_b[1], nums_b[3]],
                "pred_b": pred_b,
            })

    n = max(1, len(val_rows))
    return {
        "value_cases": len(val_rows),
        "prediction_flip_rate": round(flips / n, 4),
        "leak_rate_run_a": round(leaked_a / n, 4),
        "leak_rate_run_b": round(leaked_b / n, 4),
        "samples": examples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="v1.19 Reader Baseline & Prompt Audit")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--corpus-dir", default="data/mem_corpus_v1_14_0")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out", default="reports/mem/Stage19_MEM190_ReaderPromptAudit.json")
    args = parser.parse_args()

    t_start = time.time()
    print(f"Loading {args.model}...")
    tok = AutoTokenizer.from_pretrained(args.model)
    mdl = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    mdl.eval()

    cdir = Path(args.corpus_dir)
    val_rows = load_jsonl(cdir / "validation.jsonl")[:args.limit]
    ho_rows = load_jsonl(cdir / "heldout.jsonl")[:args.limit]

    modes = [
        "zero_shot_sys",
        "disjoint_3shot",
        "permuted_3shot",
        "non_numeric_3shot",
        "constrained_candidate",
    ]

    report = {
        "version": "v1.19.0",
        "model": args.model,
        "limit": args.limit,
        "batch_size": args.batch_size,
        "validation": {},
        "heldout": {},
    }

    for m_name in modes:
        print(f"Running mode: {m_name}...")
        report["validation"][m_name] = eval_mode(mdl, tok, val_rows, m_name, batch_size=args.batch_size, seed=42)
        report["heldout"][m_name] = eval_mode(mdl, tok, ho_rows, m_name, batch_size=args.batch_size, seed=99)

    print("Running counterfactual demo-swap leakage test...")
    report["counterfactual_swap_val"] = eval_counterfactual_swap(mdl, tok, val_rows, batch_size=args.batch_size, seed=123)
    report["counterfactual_swap_heldout"] = eval_counterfactual_swap(mdl, tok, ho_rows, batch_size=args.batch_size, seed=456)
    report["wall_sec"] = round(time.time() - t_start, 2)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== v1.19 Reader Prompt Audit Summary ({args.model}) [{report['wall_sec']}s] ===")
    print("| Режим (`sys_msg` збережено) | Val Exact (`Val / Abs`) | Heldout Exact (`Val / Abs`) | Demo Leak (Val / HO) |")
    print("| :--- | :---: | :---: | :---: |")
    for m_name in modes:
        v = report["validation"][m_name]
        h = report["heldout"][m_name]
        leak_str = f"`{v['demo_leakage_rate']}` / `{h['demo_leakage_rate']}`" if v["demo_leakage_rate"] is not None else "—"
        print(f"| **{m_name}** | `{v['strict_exact']}` (`{v['value_exact']}` / `{v['abstain_exact']}`) | `{h['strict_exact']}` (`{h['value_exact']}` / `{h['abstain_exact']}`) | {leak_str} |")

    cf_v = report["counterfactual_swap_val"]
    cf_h = report["counterfactual_swap_heldout"]
    print(f"\nCounterfactual Demo-Swap (VALUE cases): Val flip={cf_v['prediction_flip_rate']} (leakA={cf_v['leak_rate_run_a']}, leakB={cf_v['leak_rate_run_b']}) | Heldout flip={cf_h['prediction_flip_rate']} (leakA={cf_h['leak_rate_run_a']}, leakB={cf_h['leak_rate_run_b']})")
    print(f"Report saved to: {out_p}")


if __name__ == "__main__":
    main()
