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

def _effective_rank(mat: np.ndarray) -> float:
    # mat: [N, D]
    mat = mat - mat.mean(axis=0, keepdims=True)
    s = np.linalg.svd(mat, compute_uv=False)
    s = s[s > 1e-9]
    if len(s) == 0:
        return 0.0
    p = s / s.sum()
    entropy = -np.sum(p * np.log(p + 1e-12))
    return float(np.exp(entropy))

def _eval_avg_loss(model, config, tokenizer, prompts: list[str]) -> float:
    losses = []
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
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
            losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else 0.0

def run_phase_3_diagnostics(ckpt_path: str | None = None) -> dict:
    update_phase_status(3, "Виконується")
    model, config, tokenizer, weight_path = load_guppy(ckpt_path)

    items = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    diag_prompts = [it["prompt"] for it in items if it.get("split") == "diagnostic"][:40]

    # Збір активацій по всіх блоках через forward hooks
    layer_acts = {i: [] for i in range(len(model.blocks))}
    hooks = []

    def make_hook(idx):
        def _hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            # беремо останній токен [D]
            layer_acts[idx].append(t[0, -1, :].detach().cpu().float().numpy())
        return _hook

    for i, blk in enumerate(model.blocks):
        hooks.append(blk.register_forward_hook(make_hook(i)))

    with torch.no_grad():
        for p in diag_prompts:
            ids = tokenizer.encode(format_chatml(p)).ids[: config.max_seq_len]
            if not ids:
                continue
            x = torch.tensor([ids], dtype=torch.long)
            _ = model(x)

    for h in hooks:
        h.remove()

    layer_stats = {}
    for i, vecs in layer_acts.items():
        mat = np.stack(vecs, axis=0)
        norms = np.linalg.norm(mat, axis=1)
        # середня попарна косинусна схожість (індикатор злипання простору)
        normed = mat / (norms[:, None] + 1e-9)
        sim_mat = normed @ normed.T
        n = sim_mat.shape[0]
        avg_cos = float((sim_mat.sum() - n) / max(n * (n - 1), 1))
        layer_stats[f"block_{i}"] = {
            "mean_norm": round(float(norms.mean()), 3),
            "std_norm": round(float(norms.std()), 3),
            "effective_rank": round(_effective_rank(mat), 2),
            "avg_cosine_sim": round(avg_cos, 4),
        }

    # Тест LASER (SVD-очищення останнього MLP ffn.down без навчання)
    base_loss = _eval_avg_loss(model, config, tokenizer, diag_prompts[:20])
    target_w = model.blocks[-1].ffn.down.weight
    orig_w = target_w.data.clone()

    laser_results = {}
    U, S, Vh = torch.linalg.svd(orig_w.float(), full_matrices=False)
    for keep_ratio in (0.75, 0.50, 0.25):
        k = max(1, int(len(S) * keep_ratio))
        approx = (U[:, :k] * S[:k]) @ Vh[:k, :]
        target_w.data.copy_(approx.to(orig_w.dtype))
        l_val = _eval_avg_loss(model, config, tokenizer, diag_prompts[:20])
        laser_results[f"keep_{int(keep_ratio*100)}pct"] = {
            "loss": round(l_val, 4),
            "delta_vs_base": round(l_val - base_loss, 4),
        }
    target_w.data.copy_(orig_w)

    exp_id = "EXP-DIAG-001"
    exp_dir = DATA_DIR / "experiments" / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "exp_id": exp_id,
        "audited_at": datetime.now().isoformat(),
        "prompts_used": len(diag_prompts),
        "base_loss_20": round(base_loss, 4),
        "layers": layer_stats,
        "laser_last_ffn_down": laser_results,
    }
    (exp_dir / "geometry_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# GuppyLM Geometry Report (Фаза 3)",
        "",
        f"- **Дата:** {summary['audited_at']}",
        f"- **Базовий loss (20 фраз):** `{summary['base_loss_20']}`",
        "",
        "## Геометрія шарів",
        "| Шар | Сер. норма | Std норми | Ефективний ранг | Сер. Cosine Sim |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for k, v in layer_stats.items():
        lines.append(f"| {k} | {v['mean_norm']} | {v['std_norm']} | {v['effective_rank']} | {v['avg_cosine_sim']} |")

    lines += ["", "## Тест LASER (SVD останнього FFN без навчання)", "| Збережено компонент | Loss | Зміна (Δ) |", "| :--- | :---: | :---: |"]
    for k, v in laser_results.items():
        lines.append(f"| {k} | {v['loss']} | {v['delta_vs_base']:+.4f} |")

    (exp_dir / "GuppyLM_Geometry_Report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    with get_conn() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO experiments
               (exp_id, phase_id, model_name, hypothesis, intervention, status, metrics_json, evidence_status)
               VALUES (?, 3, 'GuppyLM', 'Діагностика норм, ефективного рангу та LASER', 'diagnostic_laser', 'Успішно', ?, 'Спостереження')""",
            (exp_id, json.dumps(summary, ensure_ascii=False)),
        )
        conn.commit()

    update_phase_status(3, "Успішно")
    return summary
