import json
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from core.model_registry import sha256_file
from database.repository import get_conn, register_model, update_phase_status
from models.guppy.loader import format_chatml, load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"
MORB_V1 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.1.pt"
MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"

def _eval_assistant_only_loss(model, config, tokenizer, items: list[dict]) -> float:
    losses = []
    with torch.no_grad():
        for it in items:
            prefix = format_chatml(it["prompt"])
            full = prefix + it["expected"] + "<|im_end|>"
            p_ids = tokenizer.encode(prefix).ids
            f_ids = tokenizer.encode(full).ids[: config.max_seq_len]
            if len(f_ids) <= len(p_ids) + 1:
                continue
            x = torch.tensor([f_ids[:-1]], dtype=torch.long)
            y = torch.tensor([f_ids[1:]], dtype=torch.long)
            logits = model(x)
            if isinstance(logits, tuple):
                logits = logits[0]
            # Рахуємо loss ВИКЛЮЧНО на токенах відповіді асистента
            start = max(0, len(p_ids) - 1)
            ans_logits = logits[:, start:, :].contiguous()
            ans_targets = y[:, start:].contiguous()
            if ans_targets.numel() == 0:
                continue
            loss = F.cross_entropy(ans_logits.view(-1, ans_logits.size(-1)), ans_targets.view(-1))
            losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else 0.0

def run_phase_9_optimize() -> dict:
    update_phase_status(9, "Виконується")
    if not MORB_V1.exists():
        update_phase_status(9, "Помилка")
        raise FileNotFoundError("MorbLM_v0.1.pt не знайдено.")

    model, config, tokenizer, _ = load_guppy(MORB_V1)
    ckpt = torch.load(str(MORB_V1), map_location="cpu", weights_only=False)

    items = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_items = [it for it in items if it.get("split") == "validation"][:40]
    held_items = [it for it in items if it.get("split") == "held_out"][:40]

    base_val = _eval_assistant_only_loss(model, config, tokenizer, val_items)
    base_held = _eval_assistant_only_loss(model, config, tokenizer, held_items)

    applied_edits = []
    current_val = base_val

    for layer_idx in range(len(model.blocks) - 1, -1, -1):
        w = model.blocks[layer_idx].ffn.down.weight
        orig = w.data.clone()
        U, S, Vh = torch.linalg.svd(orig.float(), full_matrices=False)

        best_ratio = None
        best_l = current_val
        for ratio in (0.90, 0.80, 0.70, 0.50):
            k = max(1, int(len(S) * ratio))
            w.data.copy_(((U[:, :k] * S[:k]) @ Vh[:k, :]).to(orig.dtype))
            lv = _eval_assistant_only_loss(model, config, tokenizer, val_items)
            if lv < best_l - 0.002:
                best_l = lv
                best_ratio = ratio

        if best_ratio is not None:
            k = max(1, int(len(S) * best_ratio))
            w.data.copy_(((U[:, :k] * S[:k]) @ Vh[:k, :]).to(orig.dtype))
            applied_edits.append({
                "layer": layer_idx,
                "method": "LASER_ffn_down_assistant_loss",
                "keep_ratio": best_ratio,
                "val_loss_after": round(best_l, 4),
            })
            current_val = best_l
        else:
            w.data.copy_(orig)

    new_held = _eval_assistant_only_loss(model, config, tokenizer, held_items)
    accepted = (len(applied_edits) > 0) and (current_val < base_val) and (new_held <= base_held)

    exp_id = "EXP-OPT-002"
    exp_dir = DATA_DIR / "experiments" / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    new_hash = ""
    if accepted:
        ckpt["model_state_dict"] = model.state_dict()
        torch.save(ckpt, str(MORB_V2))
        new_hash = sha256_file(MORB_V2)
        register_model(
            model_id="MorbLM_v0.2",
            role="Підтверджена (assistant-only loss)",
            path=str(MORB_V2),
            sha256=new_hash,
            params_count=sum(p.numel() for p in model.parameters()),
            manifest_path=str(exp_dir / "opt_summary.json"),
        )

    summary = {
        "exp_id": exp_id,
        "optimized_at": datetime.now().isoformat(),
        "accepted": accepted,
        "promoted_model": "MorbLM_v0.2" if accepted else "rollback_to_v0.1",
        "val_loss_before": round(base_val, 4),
        "val_loss_after": round(current_val, 4),
        "heldout_loss_before": round(base_held, 4),
        "heldout_loss_after": round(new_held, 4),
        "applied_edits": applied_edits,
        "sha256_v02": new_hash,
    }
    (exp_dir / "opt_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    ev = "Експериментально підтверджено" if accepted else "Не підтверджено"
    with get_conn() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO experiments
               (exp_id, phase_id, model_name, hypothesis, intervention, status, metrics_json, evidence_status)
               VALUES (?, 9, 'MorbLM_v0.2', 'Пошарова LASER-оптимізація за assistant-only loss', 'auto_laser_assistant_loss', 'Успішно', ?, ?)""",
            (exp_id, json.dumps(summary, ensure_ascii=False), ev),
        )
        conn.commit()

    update_phase_status(9, "Успішно")
    return summary
