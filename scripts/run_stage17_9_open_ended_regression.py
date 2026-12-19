#!/usr/bin/env python3
"""
Stage 17.9 — Open-Ended Regression Benchmark (300 prompts: UA / EN / Mixed)
Measures:
  1. False-positive iWSP routing rate on 240 open-ended prompts (UA, EN, mixed with numbers/dates)
  2. False-negative iWSP routing rate on 60 valid structured prompts (arithmetic + MEM-10)
  3. Paired output equivalence between raw frozen MorbLM_v0.4b_sft and Runtime fallback on 30 sampled prompts
"""

import json
import random
import sys
import time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.guppy.loader import format_chatml, load_guppy
from morblm_unified_cli import MorbLMv1Runtime


def build_300_suite(seed: int = 202612) -> tuple[list[str], list[str]]:
    rng = random.Random(seed)
    ua_base = [
        "Привіт, як пройшов твій день у {city}?",
        "Поясни простими словами, як працює {topic} у {year} році.",
        "Сьогодні {d}-{m}-2026, порадь {n} книг на вихідні.",
        "Чим відрізняється {a} від {b} для локального запуску?",
        "У мене є Факти: про {topic}, але Питання: чому це важливо?",
        "Напиши короткий вірш про {topic} та {city}.",
        "Скільки годин потрібно, щоб вивчити {topic} з нуля?",
        "Версія {n}+{m} вже застаріла, що обрати замість неї?",
    ]
    en_base = [
        "Explain {topic} in simple terms for a beginner.",
        "Compare {a} and {b} for CPU-only inference in {year}.",
        "Today is {d}-{m}-2026, recommend {n} tools for {topic}.",
        "Write a short summary about {topic} in {city}.",
    ]
    mixed_base = [
        "Як налаштувати {a} на Ubuntu для {topic} без GPU?",
        "Чи варто оновлювати {a} до версії {n}.{m} у {year}?",
        "Поясни термін {topic} і дай {n} приклади коду на {b}.",
        "Який кращий баланс між {a} та {b} на 32 GB RAM?",
    ]
    cities = ["Львові", "Києві", "Одесі", "Харкові", "Карпатах"]
    topics = ["квантизація", "нейронні мережі", "локальний ШІ", "криптографія", "компілятори", "бази даних"]
    tools = ["Python", "C++", "PyTorch", "ONNX", "SQLite", "Docker", "Ollama", "Tailscale"]

    open_ended = []
    for i in range(240):
        tmpl = (ua_base if i < 120 else en_base if i < 180 else mixed_base)[i % (8 if i < 120 else 4)]
        a, b = rng.sample(tools, 2)
        open_ended.append(tmpl.format(
            city=rng.choice(cities), topic=rng.choice(topics),
            year=rng.choice([2025, 2026, 2027]), d=rng.randint(1, 28),
            m=rng.randint(1, 12), n=rng.randint(2, 15), a=a, b=b,
        ))

    structured = []
    for _ in range(30):
        a, b = rng.randint(10, 999), rng.randint(10, 999)
        structured.append(f"{a} {rng.choice(['+', '-'])} {b}")
    for i in range(30):
        v = rng.randint(1, 500)
        structured.append(f"Факти: Node{i}.ttl_sec = {v} о 2027-01-04T03:00:00.\nПитання: Яке актуальне значення Node{i}.ttl_sec?")

    return open_ended, structured


def raw_greedy(model, cfg, tok, text: str, max_new_tokens: int = 12) -> str:
    ids = tok.encode(format_chatml(text)).ids[-cfg.max_seq_len:]
    x = torch.tensor([ids], dtype=torch.long)
    gen, eos = [], tok.token_to_id("<|im_end|>")
    with torch.no_grad():
        for _ in range(max_new_tokens):
            out = model(x[:, -cfg.max_seq_len:])
            logits = out[0] if isinstance(out, tuple) else out
            nxt = int(logits[:, -1, :].argmax(dim=-1).item())
            if eos is not None and nxt == eos:
                break
            gen.append(nxt)
            x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
    return tok.decode(gen).strip()


def main() -> None:
    t0 = time.time()
    repo_ver = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    rt = MorbLMv1Runtime(lazy_backbone=False, verify_integrity=True)
    raw_model, raw_cfg, raw_tok, *_ = load_guppy(str(rt.model_path))
    raw_model.eval()

    open_ended, structured = build_300_suite()

    fp = sum(
        1 for q in open_ended
        if rt._STRICT_ARITH_RE.match(q.strip()) or rt._STRICT_CMP_RE.match(q.strip()) or rt.is_valid_mem10_schema(q.strip())
    )
    fn = sum(
        1 for q in structured
        if not (rt._STRICT_ARITH_RE.match(q.strip()) or rt._STRICT_CMP_RE.match(q.strip()) or rt.is_valid_mem10_schema(q.strip()))
    )

    # Paired raw v0.4b vs runtime fallback equivalence on 30 prompts (10 UA, 10 EN, 10 Mixed)
    sample_idx = list(range(0, 10)) + list(range(120, 130)) + list(range(180, 190))
    exact_eq = 0
    for idx in sample_idx:
        q = open_ended[idx]
        if raw_greedy(raw_model, raw_cfg, raw_tok, q, 12) == rt.generate_fallback(q, 12):
            exact_eq += 1

    fp_rate = round(fp / len(open_ended), 4)
    fn_rate = round(fn / len(structured), 4)
    eq_rate = round(exact_eq / len(sample_idx), 4)
    verdict = "PASS" if (fp_rate == 0.0 and fn_rate == 0.0 and eq_rate == 1.0) else "FAIL"

    report = {
        "repo_version": repo_ver,
        "runtime_version": "MorbLM_Runtime_v1.0",
        "backbone_version": "MorbLM_v0.4b_sft",
        "experiment": "Stage 17.9 — Open-Ended Regression Benchmark (300 queries: 240 open + 60 structured)",
        "n_open_ended": len(open_ended),
        "n_structured": len(structured),
        "false_positive_iwsp_rate": fp_rate,
        "false_negative_iwsp_rate": fn_rate,
        "paired_raw_vs_runtime_exact_match_rate": eq_rate,
        "paired_sample_size": len(sample_idx),
        "overall_verdict": verdict,
        "wall_sec": round(time.time() - t0, 2),
    }

    out = ROOT / "reports/stage17_9_open_ended_regression.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "verdict": verdict,
        "fp_rate": fp_rate,
        "fn_rate": fn_rate,
        "paired_raw_vs_runtime_exact_match": eq_rate,
        "wall_sec": report["wall_sec"],
    }, indent=2))


if __name__ == "__main__":
    main()
