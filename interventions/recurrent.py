import json
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from database.repository import get_conn, update_phase_status
from models.guppy.loader import format_chatml, load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"

def _eval_recurrent(model, config, tokenizer, prompts: list[str], extra_passes: int, keep_norm: bool) -> dict:
    last_block = model.blocks[-1]
    in_extra = {"active": False}

    def _hook(_mod, _inp, out):
        if in_extra["active"] or extra_passes <= 0:
            return out
        in_extra["active"] = True
        try:
            h = out[0] if isinstance(out, tuple) else out
            orig_norm = h.norm(dim=-1, keepdim=True)
            cur = h
            for _ in range(extra_passes):
                nxt = last_block(cur)
                cur = nxt[0] if isinstance(nxt, tuple) else nxt
                if keep_norm:
                    cur = cur * (orig_norm / (cur.norm(dim=-1, keepdim=True) + 1e-6))
            return (cur,) + out[1:] if isinstance(out, tuple) else cur
        finally:
            in_extra["active"] = False

    handle = last_block.register_forward_hook(_hook)
    losses = []
    try:
        with torch.no_grad():
            for p in prompts:
                ids = tokenizer.encode(format_chatml(p)).ids[: config.max_seq_len]
                if len(ids) < 3:
                    continue
                x = torch.tensor([ids[:-1]], dtype=torch.long)
                y = torch.tensor([ids[1:]], dtype=torch.long)
                logits = model(x)
                if isinstance(logits, tuple):
                    logits = logits[0]
                losses.append(float(F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)).item()))
    finally:
        handle.remove()

    return {"avg_loss": round(float(np.mean(losses)) if losses else 0.0, 4)}

def run_phase_4_iterative(ckpt_path: str | None = None) -> dict:
    update_phase_status(4, "Виконується")
    model, config, tokenizer, _ = load_guppy(ckpt_path)
    items = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    prompts = [it["prompt"] for it in items if it.get("split") == "diagnostic"][:25]

    runs = {
        "R1_standard": _eval_recurrent(model, config, tokenizer, prompts, extra_passes=0, keep_norm=False),
        "R2_1extra_raw": _eval_recurrent(model, config, tokenizer, prompts, extra_passes=1, keep_norm=False),
        "R2_1extra_norm": _eval_recurrent(model, config, tokenizer, prompts, extra_passes=1, keep_norm=True),
        "R3_2extra_norm": _eval_recurrent(model, config, tokenizer, prompts, extra_passes=2, keep_norm=True),
    }

    exp_id = "EXP-ITER-001"
    exp_dir = DATA_DIR / "experiments" / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    summary = {"exp_id": exp_id, "tested_at": datetime.now().isoformat(), "prompts_used": len(prompts), "runs": runs}
    (exp_dir / "iterative_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    base_l = runs["R1_standard"]["avg_loss"]
    lines = [
        "# Iterative Computation Report (Фаза 4)",
        "",
        "| Режим | Avg Loss | Δ vs R1 |",
        "| :--- | :---: | :---: |",
    ]
    for name, r in runs.items():
        lines.append(f"| {name} | {r['avg_loss']} | {r['avg_loss'] - base_l:+.4f} |")
    (exp_dir / "Iterative_Computation_Report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    with get_conn() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO experiments
               (exp_id, phase_id, model_name, hypothesis, intervention, status, metrics_json, evidence_status)
               VALUES (?, 4, 'GuppyLM', 'Перевірка повторного проходу через останній блок зі збереженням норми', 'recurrent_inference', 'Успішно', ?, 'Спостереження')""",
            (exp_id, json.dumps(summary, ensure_ascii=False)),
        )
        conn.commit()

    update_phase_status(4, "Успішно")
    return summary
