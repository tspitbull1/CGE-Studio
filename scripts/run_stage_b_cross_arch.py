import re
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adapters.universal_model import UniversalModelAdapter
from causal.counterfactual import make_orthogonal_rotation_hook, sample_random_directions
from causal.metrics import compute_geometric_distance, compute_gls
from causal.stats import bootstrap_delta_ci, holm_bonferroni, mcnemar_exact_p
from database.v13_repo import init_v13_db, log_causal_run, upsert_hypothesis
from donors.alignment import _linear_cka

DATA_DIR = Path.home() / "CGE_DATA"
MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"

# Незалежний контрольний набір (30 завдань: факти, логіка, арифметика, антоніми)
CROSS_BENCH = [
    ("What is the capital of France? Answer in one word.", "paris"),
    ("What is the capital of Japan? Answer in one word.", "tokyo"),
    ("What is the capital of Ukraine? Answer in one word.", "kyiv"),
    ("What is 7 + 8? Answer with the number only.", "15"),
    ("What is 12 - 5? Answer with the number only.", "7"),
    ("What is 6 * 4? Answer with the number only.", "24"),
    ("What is 20 / 4? Answer with the number only.", "5"),
    ("What is the opposite of 'hot'? Answer in one word.", "cold"),
    ("What is the opposite of 'dark'? Answer in one word.", "light"),
    ("What is the opposite of 'fast'? Answer in one word.", "slow"),
    ("What is the opposite of 'big'? Answer in one word.", "small"),
    ("Which planet is known as the Red Planet? Answer in one word.", "mars"),
    ("What gas do plants absorb from the atmosphere? Answer in one word.", "carbon"),
    ("How many days are in a week? Answer with the number.", "7"),
    ("How many months are in a year? Answer with the number.", "12"),
    ("If A > B and B > C, which is larger: A or C? Answer with one letter.", "a"),
    ("All dogs are animals. Rex is a dog. Is Rex an animal? Answer yes or no.", "yes"),
    ("Water freezes at 0 degrees Celsius. It is -5 degrees. Will water freeze? Answer yes or no.", "yes"),
    ("Monday comes before Tuesday. What day comes after Monday? Answer in one word.", "tuesday"),
    ("What color is a clear daytime sky? Answer in one word.", "blue"),
    ("What color is grass? Answer in one word.", "green"),
    ("Which animal barks: a dog or a cat? Answer in one word.", "dog"),
    ("Which animal meows: a dog or a cat? Answer in one word.", "cat"),
    ("What is the chemical symbol for water?", "h2o"),
    ("How many legs does a spider have? Answer with the number.", "8"),
    ("What is the largest ocean on Earth? Answer in one word.", "pacific"),
    ("What season comes after winter? Answer in one word.", "spring"),
    ("What season comes after summer? Answer in one word.", "autumn"),
    ("Is 9 an odd or even number? Answer in one word.", "odd"),
    ("Is 10 an odd or even number? Answer in one word.", "even"),
]

def score_ans(reply: str, expected: str) -> int:
    r = reply.lower().strip()
    e = expected.lower().strip()
    if len(e) <= 3:
        return int(re.search(rf"(?<!\w){re.escape(e)}(?!\w)", r) is not None)
    return int(e in r)

def eval_bench(adapter: UniversalModelAdapter, hook_fn=None):
    hd = adapter.blocks[-1].register_forward_hook(hook_fn) if hook_fn is not None else None
    flags, preds = [], []
    try:
        for i, (p, exp) in enumerate(CROSS_BENCH):
            rep = adapter.generate_reply(p, max_new_tokens=16)["text"]
            ok = score_ans(rep, exp)
            flags.append(ok)
            preds.append((f"CB-{i+1:02d}", "validation", ok))
    finally:
        if hd is not None:
            hd.remove()
    return round((sum(flags) / len(CROSS_BENCH)) * 100, 2), flags, preds

def main():
    init_v13_db()
    print(f"⏳ Завантаження незалежної архітектури {MODEL_ID} (FP32, CPU)...")
    adapter = UniversalModelAdapter(MODEL_ID)
    prof = adapter.profile
    print(f"📐 Архітектурний профіль: {prof}")

    prompts = [p for p, _ in CROSS_BENCH[:16]]
    acts_base = adapter.capture_last_block(prompts, None)
    mean_dir = torch.tensor(acts_base.mean(axis=0), dtype=torch.float32)
    mean_dir = mean_dir / (mean_dir.norm() + 1e-8)

    # Перевірка цілісності хука перед будь-яким експериментом
    test_hk = make_orthogonal_rotation_hook(mean_dir, -0.04)
    integrity = adapter.verify_hook_integrity(test_hk)
    print(f"🛡️ Тест цілісності хука: {integrity}")
    if not integrity["ok"]:
        raise RuntimeError(f"Хук не пройшов перевірку цілісності: {integrity}")

    print("📊 Базова оцінка SmolLM2-135M-Instruct (30 завдань)...")
    base_acc, base_flags, _ = eval_bench(adapter, None)
    base_ok = max(sum(base_flags), 1)
    print(f"  ✓ Baseline (θ=0.00): {base_acc}% ({sum(base_flags)}/{len(CROSS_BENCH)})")

    rand_dirs = sample_random_directions(prof["hidden_size"], k=5, base_seed=200)
    tests = [
        ("target_-0.04", "target", mean_dir, -0.04),
        ("target_-0.08", "target", mean_dir, -0.08),
        ("opposite_+0.08", "opposite", mean_dir, +0.08),
    ] + [(f"random_{i+1}_0.08", "random", rd, -0.08) for i, rd in enumerate(rand_dirs)]

    rows, p_vals = [], []
    last_idx = prof["num_layers"] - 1
    for name, ctype, direction, theta in tests:
        hk = make_orthogonal_rotation_hook(direction, theta)
        acc, flags, preds = eval_bench(adapter, hk)
        acts_mod = adapter.capture_last_block(prompts, hk)
        d_g = compute_geometric_distance(acts_base, acts_mod)
        cka = round(_linear_cka(acts_base, acts_mod), 5)
        p_val, fixed, forgotten = mcnemar_exact_p(base_flags, flags)
        ci_l, ci_h = bootstrap_delta_ci(base_flags, flags)
        gls = compute_gls((acc - base_acc) / 100.0, forgotten / base_ok, d_g)

        rows.append({
            "run_id": f"RUN-STGB-{name}", "hyp_id": "HYP-V13-001", "model_arch": MODEL_ID,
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
        verdict = "Кандидат на універсальність"
    elif best_target["val_acc"] <= base_acc:
        verdict = "Спростована"
    else:
        verdict = "Невизначена"

    upsert_hypothesis("HYP-V13-001", "StageB_CrossArch", "Orthogonal Angular Steering (-θ) на незалежній архітектурі SmolLM2-135M", MODEL_ID, "Target > max(Random, Opposite, Base)", verdict)

    lines = [
        "# 🌐 Звіт Етапу B: Крос-архітектурна перевірка (SmolLM2-135M-Instruct)",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Архітектура:** `{prof['arch_class']}` | Шари: `{prof['num_layers']}` | Hidden: `{prof['hidden_size']}` | Norm: `{prof['norm_type']}` | FFN: `{prof['ffn_down_path']}`",
        f"- **Тест цілісності хука:** `ok={integrity['ok']}` (rel_norm_diff=`{integrity['rel_norm_diff']}`, cos=`{integrity['cos_before_after']}`)",
        f"- **Baseline (30 завдань):** `{base_acc}%`",
        f"- **Статус гіпотези `HYP-V13-001` після незалежної архітектури:** **`{verdict}`**",
        "",
        "| Варіант | Тип | Acc | Δ (п.п.) | Fixed/Forg | D_g | CKA | GLS | McNemar p | 95% CI |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['run_id'].replace('RUN-STGB-', '')}` | {r['control_type']} | {r['val_acc']}% | {r['val_acc_delta']:+.2f} "
            f"| +{r['_fixed']}/-{r['_forgotten']} | {r['d_g']:.4f} | {r['cka']} | **{r['gls_score']}** | {r['mcnemar_p']} | [{r['ci_low']:+.1f}, {r['ci_high']:+.1f}] |"
        )

    out_p = DATA_DIR / "knowledge_base" / "StageB_CrossArch_Report.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    adapter.unload()
    print("\n" + out_p.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
