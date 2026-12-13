import json
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark.evaluator import _score_item
from causal.counterfactual import sample_random_directions
from causal.local_intervention import compute_lcr, make_additive_local_hook
from causal.stats import bootstrap_delta_ci, mcnemar_exact_p
from database.v13_repo import init_v13_db, upsert_hypothesis
from models.guppy.loader import format_chatml, generate_reply, load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"
MORB_V2 = DATA_DIR / "validated_models" / "MorbLM_v0.2_LASER_win.pt"
if not MORB_V2.exists():
    MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"

NEAR_MISS_IDS = ["B2-0098", "B2-0101", "B2-0102", "B2-0109", "B2-0118"]
LAYER_IDX = 3
TARGET_KL = 0.004

def _calibrate_alpha(eval_kl_fn, direction: torch.Tensor, target_kl: float = TARGET_KL, sign: float = 1.0, hi_init: float = 1.8) -> tuple[float, dict]:
    lo, hi = 0.0, hi_init
    best_a, best_st = 0.0, {"mean": 0.0, "p90": 0.0, "max": 0.0}
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        st = eval_kl_fn(direction, sign * mid)
        if abs(st["mean"] - target_kl) < abs(best_st["mean"] - target_kl):
            best_a, best_st = sign * mid, st
        if st["mean"] < target_kl:
            lo = mid
        else:
            hi = mid
    return round(best_a, 5), best_st

def main():
    init_v13_db()
    # Оновлюємо обмежене формулювання HYP-V13-006 і реєструємо HYP-V13-007
    upsert_hypothesis(
        "HYP-V13-006", "StageB4_2A_Bounded",
        "Для MorbLM v0.2 на 5 відібраних near-miss прикладах індивідуальні Hidden-space Jacobian напрямки (KL≈0.004) виправили 4/5 без деградації 32 правильних відповідей. Переносимість ще не встановлена.",
        "GuppyLM/MorbLM",
        "Обмежено 5 відібраними прикладами; не доводить узагальнення.",
        "Підтверджена локально",
    )
    upsert_hypothesis(
        "HYP-V13-007", "StageB4_2B_CrossTask",
        "Leave-one-out та pooled Hidden-space Jacobian напрямки (L3/6) переносяться на невидимі near-miss приклади краще за 10 випадкових matched-KL контролів без деградації правильних.",
        "GuppyLM/MorbLM",
        "Якщо LOO/pooled не перевершують 10 випадкових контролів або погіршують правильні — гіпотеза спростовується.",
        "В роботі",
    )

    print("🔬 [B.4.2-B] Запуск Leave-One-Out + 10 Random Controls + Independent Near-Miss Validation...")
    items = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_items = [it for it in items if it.get("split") == "validation"]
    diag_items = [it for it in items if it.get("split") == "diagnostic"]
    id_to_idx = {it["id"]: i for i, it in enumerate(val_items)}

    model, cfg, tok, _ = load_guppy(MORB_V2)
    for p in model.parameters():
        p.requires_grad_(False)

    # 1. Базові логіти й відповіді на validation (60)
    val_ids = [tok.encode(format_chatml(it["prompt"])).ids[: cfg.max_seq_len] for it in val_items]
    base_logits, base_flags = [], []
    with torch.no_grad():
        for ids, it in zip(val_ids, val_items):
            out = model(torch.tensor([ids], dtype=torch.long))
            logits = out[0][0, -1, :].detach().float() if isinstance(out, tuple) else out[0, -1, :].detach().float()
            base_logits.append(logits)
            rep = generate_reply(model, cfg, tok, it["prompt"], max_new_tokens=36)["text"]
            base_flags.append(int(_score_item(rep, it["expected"], it.get("eval_method", "contains_keyword"))))

    corr_indices = [i for i, f in enumerate(base_flags) if f == 1]
    nm_indices = [id_to_idx[tid] for tid in NEAR_MISS_IDS if tid in id_to_idx]
    other_err_indices = [i for i, f in enumerate(base_flags) if f == 0 and i not in nm_indices]

    # 2. Будуємо індивідуальні Jacobian-вектори для 5 near-miss
    nm_vecs, nm_meta = {}, {}
    for idx in nm_indices:
        it = val_items[idx]
        logits = base_logits[idx]
        wrong_tid = int(logits.argmax().item())
        exp_ids = tok.encode(it["expected"]).ids
        corr_tid = exp_ids[0] if exp_ids else 0
        margin = round(float(logits[wrong_tid].item() - logits[corr_tid].item()), 4)
        rank = int((logits > logits[corr_tid]).sum().item()) + 1

        cap_h = []
        def _gh(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            h_req = h.detach().clone().requires_grad_(True)
            cap_h.append(h_req)
            return (h_req,) + out[1:] if isinstance(out, tuple) else h_req

        hh = model.blocks[LAYER_IDX].register_forward_hook(_gh)
        with torch.enable_grad():
            out = model(torch.tensor([val_ids[idx]], dtype=torch.long))
            l_out = out[0][0, -1, :] if isinstance(out, tuple) else out[0, -1, :]
            (l_out[corr_tid] - l_out[wrong_tid]).backward()
        hh.remove()
        g = cap_h[0].grad[0, -1, :].detach().float()
        nm_vecs[idx] = g / (g.norm() + 1e-8)
        nm_meta[idx] = {"id": it["id"], "corr_tid": corr_tid, "wrong_tid": wrong_tid, "margin": margin, "rank": rank}

    def eval_kl_val(dvec: torch.Tensor, alpha: float) -> dict:
        hk = make_additive_local_hook(dvec, alpha)
        hh = model.blocks[LAYER_IDX].register_forward_hook(hk) if hk is not None else None
        kls = []
        try:
            with torch.no_grad():
                for ids, bl in zip(val_ids, base_logits):
                    out = model(torch.tensor([ids], dtype=torch.long))
                    lm = out[0][0, -1, :].detach().float() if isinstance(out, tuple) else out[0, -1, :].detach().float()
                    kls.append(float(F.kl_div(F.log_softmax(lm, dim=-1), F.softmax(bl, dim=-1), reduction="sum").item()))
        finally:
            if hh is not None:
                hh.remove()
        return {"mean": float(np.mean(kls)), "p90": float(np.percentile(kls, 90)), "max": float(np.max(kls))}

    def eval_val_full(held_idx: int, dvec: torch.Tensor, alpha: float) -> dict:
        hk = make_additive_local_hook(dvec, alpha)
        hh = model.blocks[LAYER_IDX].register_forward_hook(hk) if hk is not None else None
        try:
            with torch.no_grad():
                out = model(torch.tensor([val_ids[held_idx]], dtype=torch.long))
                l_h = out[0][0, -1, :].detach().float() if isinstance(out, tuple) else out[0, -1, :].detach().float()
            meta = nm_meta[held_idx]
            new_margin = round(float(l_h[meta["wrong_tid"]].item() - l_h[meta["corr_tid"]].item()), 4)
            new_rank = int((l_h > l_h[meta["corr_tid"]]).sum().item()) + 1

            flags = []
            for it in val_items:
                rep = generate_reply(model, cfg, tok, it["prompt"], max_new_tokens=36)["text"]
                flags.append(int(_score_item(rep, it["expected"], it.get("eval_method", "contains_keyword"))))
        finally:
            if hh is not None:
                hh.remove()

        loo_fix = int(flags[held_idx] == 1)
        other_err_fix = sum(1 for i in other_err_indices if flags[i] == 1)
        corr_deg = sum(1 for i in corr_indices if flags[i] == 0)
        p_val, fix_tot, forg_tot = mcnemar_exact_p(base_flags, flags)
        ci_l, ci_h = bootstrap_delta_ci(base_flags, flags)
        return {
            "new_margin": new_margin, "new_rank": new_rank,
            "loo_fix": loo_fix, "other_err_fix": other_err_fix, "corr_deg": corr_deg,
            "lcr": compute_lcr(loo_fix + other_err_fix, corr_deg, eps=0.5),
            "p": p_val, "ci": f"[{ci_l:+.1f}, {ci_h:+.1f}]", "flags": flags,
        }

    # --- ЗАВДАННЯ 1 & 2: Leave-One-Out (5 фолдів) + Opposite ---
    print("  ▶ [1/3] Leave-One-Out (5 фолдів: Target LOO vs Opposite LOO)...")
    loo_rows = []
    for held_idx in nm_indices:
        u_loo = torch.stack([nm_vecs[j] for j in nm_indices if j != held_idx]).mean(dim=0)
        u_loo = u_loo / (u_loo.norm() + 1e-8)
        for ctype, sgn in (("LOO_target", +1.0), ("LOO_opposite", -1.0)):
            alpha, kl_st = _calibrate_alpha(eval_kl_val, u_loo, TARGET_KL, sign=sgn)
            res = eval_val_full(held_idx, u_loo, alpha)
            m = nm_meta[held_idx]
            loo_rows.append({
                "held_id": m["id"], "type": ctype, "alpha": alpha,
                "kl": f"{kl_st['mean']:.4f}/{kl_st['p90']:.4f}/{kl_st['max']:.4f}",
                "margin": f"{m['margin']}→{res['new_margin']}", "rank": f"{m['rank']}→{res['new_rank']}",
                **res,
            })

    # --- ЗАВДАННЯ 3: 10 незалежних Random matched-KL контролів ---
    print("  ▶ [2/3] 10 незалежних Random matched-KL контролів (seed 700..709)...")
    rand_dirs = sample_random_directions(cfg.d_model, k=10, base_seed=700)
    rand_summary = []
    for r_i, r_vec in enumerate(rand_dirs):
        alpha, kl_st = _calibrate_alpha(eval_kl_val, r_vec, TARGET_KL, sign=+1.0)
        res = eval_val_full(nm_indices[0], r_vec, alpha)
        nm_fixes = sum(1 for i in nm_indices if res["flags"][i] == 1)
        rand_summary.append({
            "seed": 700 + r_i, "alpha": alpha,
            "kl_mean": kl_st["mean"], "kl_p90": kl_st["p90"], "kl_max": kl_st["max"],
            "nm_fix": nm_fixes, "other_err_fix": res["other_err_fix"], "corr_deg": res["corr_deg"],
        })

    # --- ЗАВДАННЯ 4: Незалежні near-miss у diagnostic (Rank 2..5) ---
    print("  ▶ [3/3] Пошук незалежних near-miss (Rank 2..5) у diagnostic та перевірка u_pooled...")
    u_pooled = torch.stack(list(nm_vecs.values())).mean(dim=0)
    u_pooled = u_pooled / (u_pooled.norm() + 1e-8)
    alpha_pool, kl_pool = _calibrate_alpha(eval_kl_val, u_pooled, TARGET_KL, sign=+1.0)

    indep_nm = []
    for it in diag_items:
        ids = tok.encode(format_chatml(it["prompt"])).ids[: cfg.max_seq_len]
        with torch.no_grad():
            out = model(torch.tensor([ids], dtype=torch.long))
            logits = out[0][0, -1, :].detach().float() if isinstance(out, tuple) else out[0, -1, :].detach().float()
        rep = generate_reply(model, cfg, tok, it["prompt"], max_new_tokens=36)["text"]
        ok = _score_item(rep, it["expected"], it.get("eval_method", "contains_keyword"))
        if not ok:
            exp_ids = tok.encode(it["expected"]).ids
            c_tid = exp_ids[0] if exp_ids else 0
            w_tid = int(logits.argmax().item())
            rank = int((logits > logits[c_tid]).sum().item()) + 1
            if 2 <= rank <= 5:
                margin = round(float(logits[w_tid].item() - logits[c_tid].item()), 4)
                indep_nm.append({"item": it, "ids": ids, "c_tid": c_tid, "w_tid": w_tid, "rank": rank, "margin": margin})

    indep_rows = []
    hk_pool = make_additive_local_hook(u_pooled, alpha_pool)
    hh = model.blocks[LAYER_IDX].register_forward_hook(hk_pool) if hk_pool is not None else None
    try:
        for nm in indep_nm:
            with torch.no_grad():
                out = model(torch.tensor([nm["ids"]], dtype=torch.long))
                lm = out[0][0, -1, :].detach().float() if isinstance(out, tuple) else out[0, -1, :].detach().float()
            n_m = round(float(lm[nm["w_tid"]].item() - lm[nm["c_tid"]].item()), 4)
            n_r = int((lm > lm[nm["c_tid"]]).sum().item()) + 1
            rep = generate_reply(model, cfg, tok, nm["item"]["prompt"], max_new_tokens=36)["text"]
            fixed = int(_score_item(rep, nm["item"]["expected"], nm["item"].get("eval_method", "contains_keyword")))
            indep_rows.append({"id": nm["item"]["id"], "margin": f"{nm['margin']}→{n_m}", "rank": f"{nm['rank']}→{n_r}", "fixed": fixed})
    finally:
        if hh is not None:
            hh.remove()

    # Підсумковий статус HYP-V13-007
    loo_targets = [r for r in loo_rows if r["type"] == "LOO_target"]
    loo_total_fix = sum(r["loo_fix"] for r in loo_targets)
    loo_total_deg = sum(r["corr_deg"] for r in loo_targets)
    indep_total_fix = sum(r["fixed"] for r in indep_rows)
    rand_max_nm_fix = max((r["nm_fix"] for r in rand_summary), default=0)

    if (loo_total_fix >= 2 or indep_total_fix >= 1) and loo_total_deg == 0 and loo_total_fix > rand_max_nm_fix:
        hyp7_status = "Підтверджена локально"
    elif loo_total_fix == 0 and indep_total_fix == 0:
        hyp7_status = "Спростована"
    else:
        hyp7_status = "Невизначена"

    upsert_hypothesis(
        "HYP-V13-007", "StageB4_2B_CrossTask",
        "Leave-one-out та pooled Hidden-space Jacobian напрямки (L3/6) переносяться на невидимі near-miss приклади без деградації правильних.",
        "GuppyLM/MorbLM",
        "LOO/indep fix > max(10 random controls) і 0 деградації правильних.",
        hyp7_status,
    )

    lines = [
        "# 🔁 Звіт Етапу B.4.2-B: Cross-Task Generalization & Independent Near-Miss (MorbLM v0.2)",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Формула LCR:** `LCR = (LOO_Fix + Other_Err_Fix) / (Corr_Degr + 0.5)` | `HeldOutVault`: не використовувався.",
        f"- **Статус гіпотези `HYP-V13-007` (переносимість):** **`{hyp7_status}`**",
        "",
        "## 1. Leave-One-Out (5 фолдів: напрямок на 4 прикладах → тест на 5-му та всіх 60 validation)",
        "| Held-out ID | Тип | α | KL (mean/p90/max) | Margin | Rank | LOO Fix | Other Err Fix | Corr Degr | LCR | McNemar p | 95% CI |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in loo_rows:
        lines.append(
            f"| `{r['held_id']}` | `{r['type']}` | `{r['alpha']:+.4f}` | `{r['kl']}` | `{r['margin']}` | `{r['rank']}` "
            f"| **+{r['loo_fix']}** | +{r['other_err_fix']} | -{r['corr_deg']} | **{r['lcr']}** | {r['p']} | {r['ci']} |"
        )

    r_means = np.mean([r["kl_mean"] for r in rand_summary])
    r_p90s = np.mean([r["kl_p90"] for r in rand_summary])
    r_maxs = np.max([r["kl_max"] for r in rand_summary])
    lines += [
        "",
        "## 2. Зведений контроль: 10 незалежних Random matched-KL напрямків (seed 700..709)",
        f"- **KL (avg mean / avg p90 / worst max):** `{r_means:.4f} / {r_p90s:.4f} / {r_maxs:.4f}`",
        f"- **Near-Miss Fix (середнє / макс по 10 seeds):** `{np.mean([r['nm_fix'] for r in rand_summary]):.2f}` / **`{rand_max_nm_fix}`**",
        f"- **Other Err Fix (середнє / макс):** `{np.mean([r['other_err_fix'] for r in rand_summary]):.2f}` / `{max(r['other_err_fix'] for r in rand_summary)}`",
        f"- **Correct Degraded (середнє / макс):** `{np.mean([r['corr_deg'] for r in rand_summary]):.2f}` / `{max(r['corr_deg'] for r in rand_summary)}`",
        "",
        f"## 3. Незалежні Near-Miss у `diagnostic` (`Rank 2..5`, знайдено `{len(indep_nm)}` прикладів)",
        f"- **Pooled напрямок (з 5 validation near-miss):** `α = {alpha_pool:+.4f}`, `KL = {kl_pool['mean']:.4f}/{kl_pool['p90']:.4f}/{kl_pool['max']:.4f}`",
        "| Diagnostic ID | Margin | Rank | Fixed |",
        "| :--- | :---: | :---: | :---: |",
    ]
    if indep_rows:
        for ir in indep_rows:
            lines.append(f"| `{ir['id']}` | `{ir['margin']}` | `{ir['rank']}` | **+{ir['fixed']}** |")
    else:
        lines.append("| *(не знайдено помилок із Rank 2..5 у diagnostic)* | — | — | — |")

    out_p = Path.home() / "CGE-Studio" / "reports" / "stage_b4" / "StageB4_2B_CrossTask_Report.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out_p.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
