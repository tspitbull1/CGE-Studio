import json
import sqlite3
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
from database.v13_repo import DB_PATH, init_v13_db, upsert_hypothesis
from models.guppy.loader import format_chatml, generate_reply, load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"
MORB_V2 = DATA_DIR / "validated_models" / "MorbLM_v0.2_LASER_win.pt"
if not MORB_V2.exists():
    MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"

NEAR_MISS_IDS = ["B2-0098", "B2-0101", "B2-0102", "B2-0109", "B2-0118"]
KL_BUDGETS = (0.001, 0.004, 0.01)
LAYER_IDX = 3

def _calibrate_alpha(eval_kl_fn, direction, target_kl: float, sign: float = 1.0, hi_init: float = 1.5) -> tuple[float, dict]:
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
    print("🔬 [B.4.2-A] Запуск Near-Miss Decision Boundary Audit на MorbLM v0.2...")

    items = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_items = [it for it in items if it.get("split") == "validation"]
    id_to_idx = {it["id"]: i for i, it in enumerate(val_items)}

    model, cfg, tok, _ = load_guppy(MORB_V2)
    for p in model.parameters():
        p.requires_grad_(False)

    # 1. Базові логіти й відповіді на всіх 60 validation
    val_ids = [tok.encode(format_chatml(it["prompt"])).ids[: cfg.max_seq_len] for it in val_items]
    base_logits, base_flags, base_reps = [], [], []
    with torch.no_grad():
        for ids, it in zip(val_ids, val_items):
            out = model(torch.tensor([ids], dtype=torch.long))
            logits = out[0][0, -1, :].detach().float() if isinstance(out, tuple) else out[0, -1, :].detach().float()
            base_logits.append(logits)
            rep = generate_reply(model, cfg, tok, it["prompt"], max_new_tokens=36)["text"]
            base_reps.append(rep)
            base_flags.append(int(_score_item(rep, it["expected"], it.get("eval_method", "contains_keyword"))))

    corr_indices = [i for i, f in enumerate(base_flags) if f == 1]
    nm_indices = [id_to_idx[tid] for tid in NEAR_MISS_IDS if tid in id_to_idx]
    other_err_indices = [i for i, f in enumerate(base_flags) if f == 0 and i not in nm_indices]

    # Етап 1: Збір точних токенів і локальних градієнтів (Jacobian) для 5 near-miss
    nm_profiles = []
    for idx in nm_indices:
        it = val_items[idx]
        logits = base_logits[idx]
        wrong_tid = int(logits.argmax().item())
        exp_ids = tok.encode(it["expected"]).ids
        corr_tid = exp_ids[0] if exp_ids else 0
        margin = round(float(logits[wrong_tid].item() - logits[corr_tid].item()), 4)
        rank = int((logits > logits[corr_tid]).sum().item()) + 1

        # Локальний Jacobian: ∇_{h_L} (logit_corr - logit_wrong)
        cap_h = []
        def _grad_hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            h_req = h.detach().clone().requires_grad_(True)
            cap_h.append(h_req)
            return (h_req,) + out[1:] if isinstance(out, tuple) else h_req

        hh = model.blocks[LAYER_IDX].register_forward_hook(_grad_hook)
        with torch.enable_grad():
            out = model(torch.tensor([val_ids[idx]], dtype=torch.long))
            l_out = out[0][0, -1, :] if isinstance(out, tuple) else out[0, -1, :]
            diff_obj = l_out[corr_tid] - l_out[wrong_tid]
            diff_obj.backward()
        hh.remove()
        grad_h = cap_h[0].grad[0, -1, :].detach().float()
        u_hidden = grad_h / (grad_h.norm() + 1e-8)

        nm_profiles.append({
            "idx": idx, "id": it["id"], "corr_tid": corr_tid, "wrong_tid": wrong_tid,
            "corr_tok": tok.decode([corr_tid]), "wrong_tok": tok.decode([wrong_tid]),
            "base_margin": margin, "base_rank": rank, "u_hidden": u_hidden,
        })

    # --- МЕТОД 1: Logit-space (d_logit = e_corr - e_wrong) ---
    # Перевіряємо зсув логітів на всіх 60 прикладах (крок 0: оцінка впливу на margin, rank та KL)
    logit_rows = []
    for nm in nm_profiles:
        c_tid, w_tid = nm["corr_tid"], nm["wrong_tid"]
        d_logit = torch.zeros_like(base_logits[0])
        d_logit[c_tid] = 1.0
        d_logit[w_tid] = -1.0

        def eval_kl_logit(dvec, alpha):
            kls = []
            for bl in base_logits[:25]:
                lm = bl + alpha * dvec
                kls.append(float(F.kl_div(F.log_softmax(lm, dim=-1), F.softmax(bl, dim=-1), reduction="sum").item()))
            return {"mean": float(np.mean(kls)), "p90": float(np.percentile(kls, 90)), "max": float(np.max(kls))}

        for budget in (0.004, 0.01):
            alpha, kl_st = _calibrate_alpha(eval_kl_logit, d_logit, budget, sign=1.0, hi_init=2.0)
            # Перевірка на самому прикладі та інших 4 near-miss і 32 правильних (top-1 proxy на 1-му токені)
            l_self = base_logits[nm["idx"]] + alpha * d_logit
            new_margin = round(float(l_self[w_tid].item() - l_self[c_tid].item()), 4)
            new_rank = int((l_self > l_self[c_tid]).sum().item()) + 1
            self_flip = int(int(l_self.argmax()) == c_tid)
            other_nm_flips = sum(
                1 for o in nm_profiles if o["idx"] != nm["idx"]
                and int((base_logits[o["idx"]] + alpha * d_logit).argmax()) == o["corr_tid"]
            )
            corr_flips = sum(
                1 for ci in corr_indices
                if int((base_logits[ci] + alpha * d_logit).argmax()) != int(base_logits[ci].argmax())
            )
            logit_rows.append({
                "id": nm["id"], "budget": budget, "alpha": alpha,
                "kl": f"{kl_st['mean']:.4f}/{kl_st['p90']:.4f}/{kl_st['max']:.4f}",
                "margin": f"{nm['base_margin']}→{new_margin}", "rank": f"{nm['base_rank']}→{new_rank}",
                "self_flip": self_flip, "other_nm": other_nm_flips, "corr_flips": corr_flips,
            })

    # --- МЕТОД 2: Hidden-space Jacobian (L3/6, повна генерація + узагальнення) ---
    u_rand = sample_random_directions(cfg.d_model, k=1, base_seed=606)[0]

    def eval_kl_hidden(dvec, alpha):
        hk = make_additive_local_hook(dvec, alpha)
        hh = model.blocks[LAYER_IDX].register_forward_hook(hk) if hk is not None else None
        kls = []
        try:
            with torch.no_grad():
                for ids, bl in zip(val_ids[:20], base_logits[:20]):
                    out = model(torch.tensor([ids], dtype=torch.long))
                    lm = out[0][0, -1, :].detach().float() if isinstance(out, tuple) else out[0, -1, :].detach().float()
                    kls.append(float(F.kl_div(F.log_softmax(lm, dim=-1), F.softmax(bl, dim=-1), reduction="sum").item()))
        finally:
            if hh is not None:
                hh.remove()
        return {"mean": float(np.mean(kls)), "p90": float(np.percentile(kls, 90)), "max": float(np.max(kls))}

    def eval_full_hidden(nm_ref: dict, dvec: torch.Tensor, alpha: float):
        hk = make_additive_local_hook(dvec, alpha)
        hh = model.blocks[LAYER_IDX].register_forward_hook(hk) if hk is not None else None
        try:
            with torch.no_grad():
                out = model(torch.tensor([val_ids[nm_ref["idx"]]], dtype=torch.long))
                l_self = out[0][0, -1, :].detach().float() if isinstance(out, tuple) else out[0, -1, :].detach().float()
            new_margin = round(float(l_self[nm_ref["wrong_tid"]].item() - l_self[nm_ref["corr_tid"]].item()), 4)
            new_rank = int((l_self > l_self[nm_ref["corr_tid"]]).sum().item()) + 1

            self_fix, other_nm_fix, other_err_fix, corr_deg = 0, 0, 0, 0
            for i, it in enumerate(val_items):
                rep = generate_reply(model, cfg, tok, it["prompt"], max_new_tokens=36)["text"]
                ok = int(_score_item(rep, it["expected"], it.get("eval_method", "contains_keyword")))
                if i == nm_ref["idx"] and ok == 1:
                    self_fix = 1
                elif i in nm_indices and i != nm_ref["idx"] and ok == 1:
                    other_nm_fix += 1
                elif i in other_err_indices and ok == 1:
                    other_err_fix += 1
                elif i in corr_indices and ok == 0:
                    corr_deg += 1
        finally:
            if hh is not None:
                hh.remove()
        return new_margin, new_rank, self_fix, other_nm_fix, other_err_fix, corr_deg

    hidden_rows = []
    # Тестуємо кожен із 5 near-miss прикладів при KL=0.004 (target, opposite, random)
    for nm in nm_profiles:
        for ctype, dvec, sgn in (("target", nm["u_hidden"], +1.0), ("opposite", nm["u_hidden"], -1.0), ("random", u_rand, +1.0)):
            alpha, kl_st = _calibrate_alpha(eval_kl_hidden, dvec, target_kl=0.004, sign=sgn, hi_init=1.5)
            n_m, n_r, s_fix, onm_fix, oe_fix, c_deg = eval_full_hidden(nm, dvec, alpha)
            lcr = compute_lcr(s_fix + onm_fix, c_deg)
            hidden_rows.append({
                "id": nm["id"], "type": ctype, "alpha": alpha,
                "kl": f"{kl_st['mean']:.4f}/{kl_st['p90']:.4f}/{kl_st['max']:.4f}",
                "margin": f"{nm['base_margin']}→{n_m}", "rank": f"{nm['base_rank']}→{n_r}",
                "self_fix": s_fix, "other_nm_fix": onm_fix, "other_err_fix": oe_fix, "corr_deg": c_deg, "lcr": lcr,
            })

    # Оцінка критерію успіху (узагальнення на інші приклади без деградації правильних)
    any_gen_win = any(
        r["type"] == "target" and (r["other_nm_fix"] + r["other_err_fix"] > 0) and r["corr_deg"] == 0
        for r in hidden_rows
    )
    any_self_win = any(r["type"] == "target" and r["self_fix"] == 1 and r["corr_deg"] == 0 for r in hidden_rows)
    if any_gen_win:
        status = "Підтверджена локально"
    elif any_self_win:
        status = "Невизначена"
    else:
        status = "Спростована"

    upsert_hypothesis(
        "HYP-V13-006", "StageB4_2A_NearMiss",
        "Локальний Jacobian межі рішення на near-miss (Rank=2) виправляє цільові та незалежні помилки MorbLM без деградації правильних.",
        "GuppyLM/MorbLM",
        "Якщо не виправляє незалежні приклади або погіршує правильні — не підтверджена.",
        status,
    )

    lines = [
        "# 🎯 Звіт Етапу B.4.2-A: Near-Miss Decision Boundary (MorbLM v0.2)",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Вибірка:** 5 `near-miss` (`Rank=2`) + 23 інші помилки + 32 правильні (`validation`, 60 завдань). `HeldOutVault` не використовувався.",
        f"- **Статус гіпотези `HYP-V13-006`:** **`{status}`**",
        "",
        "## 1. Профілі 5 відібраних Near-Miss помилок",
        "| ID | Помилковий токен | Правильний токен | Base Margin | Base Rank |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for nm in nm_profiles:
        lines.append(f"| `{nm['id']}` | `{nm['wrong_tok']}` | `{nm['corr_tok']}` | `{nm['base_margin']}` | `{nm['base_rank']}` |")

    lines += [
        "",
        "## 2. Метод 1 — Logit-space (`d_logit = e_corr - e_wrong`, ізольований тест кроку 0)",
        "| ID | KL Budget | α | KL (mean/p90/max) | Margin | Rank | Self Flip | Other NM Flips | Corr Flips |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in logit_rows:
        lines.append(
            f"| `{r['id']}` | `{r['budget']}` | `{r['alpha']:+.4f}` | `{r['kl']}` | `{r['margin']}` | `{r['rank']}` "
            f"| {r['self_flip']} | {r['other_nm']} | {r['corr_flips']} |"
        )

    lines += [
        "",
        f"## 3. Метод 2 — Hidden-space Jacobian (`L{LAYER_IDX}/6`, `KL ≈ 0.004`, повна генерація + Cross-Task)",
        "| ID | Тип | α | KL (mean/p90/max) | Margin | Rank | Self Fix | Other NM Fix | Other Err Fix | Corr Degr | LCR |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in hidden_rows:
        lines.append(
            f"| `{r['id']}` | `{r['type']}` | `{r['alpha']:+.4f}` | `{r['kl']}` | `{r['margin']}` | `{r['rank']}` "
            f"| **+{r['self_fix']}** | +{r['other_nm_fix']} | +{r['other_err_fix']} | -{r['corr_deg']} | **{r['lcr']}** |"
        )

    out_p = Path.home() / "CGE-Studio" / "reports" / "stage_b4" / "StageB4_2A_NearMiss_Report.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out_p.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
