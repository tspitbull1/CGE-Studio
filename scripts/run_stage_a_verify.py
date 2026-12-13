import json
import sys
from datetime import datetime
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark.evaluator import _score_item
from causal.counterfactual import make_orthogonal_rotation_hook, sample_random_directions
from causal.metrics import compute_geometric_distance, compute_gls
from causal.stats import bootstrap_delta_ci, holm_bonferroni, mcnemar_exact_p
from causal.vault import seal_heldout_vault
from database.v13_repo import init_v13_db, log_causal_run, upsert_hypothesis
from donors.alignment import _linear_cka
from models.guppy.loader import generate_reply, load_guppy
from research.geometric_intelligence import capture_all_blocks

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"
MORB_V2 = DATA_DIR / "validated_models" / "MorbLM_v0.2_LASER_win.pt"
if not MORB_V2.exists():
    MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"

def eval_items(model, config, tokenizer, items: list[dict], hook_fn=None):
    hd = model.blocks[-1].register_forward_hook(hook_fn) if hook_fn is not None else None
    flags, preds = [], []
    try:
        for it in items:
            rep = generate_reply(model, config, tokenizer, it["prompt"], max_new_tokens=36)["text"]
            ok = int(_score_item(rep, it["expected"], it.get("eval_method", "contains_keyword")))
            flags.append(ok)
            preds.append((it["id"], it["split"], ok))
    finally:
        if hd is not None:
            hd.remove()
    acc = round((sum(flags) / len(items)) * 100, 2) if items else 0.0
    return acc, flags, preds

def main():
    init_v13_db()
    vault_meta = seal_heldout_vault()
    print(f"🔒 HeldOutVault запечатано: {vault_meta['count']} завдань | SHA-256: {vault_meta['sha256'][:16]}... | {vault_meta['mode']}")

    hyp_id = "HYP-V13-001"
    upsert_hypothesis(hyp_id, "StageA_Verification", "Target -θ vs Opposite +θ vs 5 Random Rotations (block_5)", "GuppyLM/MorbLM", "Target > max(Random, Opposite, Base)", "В роботі")

    items = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    diag_prompts = [it["prompt"] for it in items if it.get("split") == "diagnostic"][:24]
    val_items = [it for it in items if it.get("split") == "validation"]

    model, cfg, tok, _ = load_guppy(MORB_V2)
    last_idx = len(model.blocks) - 1
    acts_base = capture_all_blocks(model, cfg, tok, diag_prompts)[last_idx]
    mean_dir = torch.tensor(acts_base.mean(axis=0), dtype=torch.float32)
    mean_dir = mean_dir / (mean_dir.norm() + 1e-8)

    print(f"📊 Базова оцінка MorbLM v0.2 на всіх {len(val_items)} validation завданнях...")
    base_acc, base_flags, _ = eval_items(model, cfg, tok, val_items, None)
    base_ok = max(sum(base_flags), 1)
    print(f"  ✓ Baseline (v0.2, θ=0.00): {base_acc}% ({sum(base_flags)}/{len(val_items)})")

    rand_dirs = sample_random_directions(cfg.d_model, k=5, base_seed=100)
    tests = [
        ("target_-0.04", "target", mean_dir, -0.04),
        ("target_-0.08", "target", mean_dir, -0.08),
        ("opposite_+0.04", "opposite", mean_dir, +0.04),
        ("opposite_+0.08", "opposite", mean_dir, +0.08),
    ] + [(f"random_{i+1}_0.08", "random", rd, -0.08) for i, rd in enumerate(rand_dirs)]

    rows, p_vals = [], []
    for name, ctype, direction, theta in tests:
        hk = make_orthogonal_rotation_hook(direction, theta)
        acc, flags, preds = eval_items(model, cfg, tok, val_items, hk)
        acts_mod = capture_all_blocks(model, cfg, tok, diag_prompts, [(model.blocks[-1], hk)])[last_idx]

        d_g = compute_geometric_distance(acts_base, acts_mod)
        cka = round(_linear_cka(acts_base, acts_mod), 5)
        p_val, fixed, forgotten = mcnemar_exact_p(base_flags, flags)
        ci_l, ci_h = bootstrap_delta_ci(base_flags, flags)
        gls = compute_gls((acc - base_acc) / 100.0, forgotten / base_ok, d_g)

        rows.append({
            "run_id": f"RUN-STGA-{name}", "hyp_id": hyp_id, "model_arch": "MorbLM_v0.2",
            "layer_idx": last_idx, "method": "OrthogonalAngularSteering", "control_type": ctype,
            "param_val": theta, "val_acc": acc, "val_acc_delta": round(acc - base_acc, 2),
            "forget_rate": round(forgotten / base_ok, 4), "d_g": d_g, "cka": cka, "gls_score": gls,
            "mcnemar_p": p_val, "ci_low": ci_l, "ci_high": ci_h, "passed_fdr": 0,
            "_fixed": fixed, "_forgotten": forgotten, "_preds": preds,
        })
        p_vals.append(p_val)

    for r, ok_fdr in zip(rows, holm_bonferroni(p_vals, alpha=0.05)):
        r["passed_fdr"] = int(ok_fdr)
        log_causal_run({k: v for k, v in r.items() if not k.startswith("_")}, r["_preds"])

    best_target = max([r for r in rows if r["control_type"] == "target"], key=lambda x: x["val_acc"])
    best_random = max([r for r in rows if r["control_type"] == "random"], key=lambda x: x["val_acc"])
    best_opp = max([r for r in rows if r["control_type"] == "opposite"], key=lambda x: x["val_acc"])

    if best_target["val_acc"] > max(best_random["val_acc"], best_opp["val_acc"], base_acc):
        verdict = "Підтверджена локально"
    elif best_target["val_acc"] <= base_acc:
        verdict = "Спростована"
    else:
        verdict = "Невизначена"

    upsert_hypothesis(hyp_id, "StageA_Verification", "Target -θ vs Opposite +θ vs 5 Random Rotations (block_5)", "GuppyLM/MorbLM", "Target > max(Random, Opposite, Base)", verdict)

    lines = [
        "# 🧪 Звіт верифікації Етапу A (CGE Studio v1.3 — Causal Core)",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Baseline (MorbLM v0.2, 60 validation):** `{base_acc}%`",
        f"- **HeldOutVault:** запечатано (`{vault_meta['count']}` завдань, `chmod 0400`, SHA-256 `{vault_meta['sha256'][:16]}...`)",
        f"- **Статус гіпотези `{hyp_id}`:** **`{verdict}`**",
        "",
        "| Варіант | Тип | Val Acc | Δ (п.п.) | Fixed/Forg | D_g | CKA | GLS | McNemar p | 95% CI |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['run_id'].replace('RUN-STGA-', '')}` | {r['control_type']} | {r['val_acc']}% | {r['val_acc_delta']:+.2f} "
            f"| +{r['_fixed']}/-{r['_forgotten']} | {r['d_g']:.4f} | {r['cka']} | **{r['gls_score']}** | {r['mcnemar_p']} | [{r['ci_low']:+.1f}, {r['ci_high']:+.1f}] |"
        )

    out_p = DATA_DIR / "knowledge_base" / "StageA_Verification_Report.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out_p.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
