import gc
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adapters.universal_model import UniversalModelAdapter
from benchmark.evaluator import _score_item
from causal.counterfactual import make_orthogonal_rotation_hook, sample_random_directions
from causal.stats import bootstrap_delta_ci, mcnemar_exact_p
from database.v13_repo import init_v13_db, upsert_hypothesis
from models.guppy.loader import format_chatml, generate_reply, load_guppy
from scripts.run_stage_b_cross_arch import CROSS_BENCH, score_ans

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"
MORB_V2 = DATA_DIR / "validated_models" / "MorbLM_v0.2_LASER_win.pt"
if not MORB_V2.exists():
    MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"

KL_BUDGETS = (0.0005, 0.001, 0.002, 0.004)

# Додаткові 10 завдань для розділення SmolLM2 на 20 diagnostic + 20 validation (незалежні)
SMOLLM_EXTRA = [
    ("What is 9 + 6? Answer with the number only.", "15"),
    ("What is 15 - 8? Answer with the number only.", "7"),
    ("What is the capital of Italy? Answer in one word.", "rome"),
    ("What is the capital of Germany? Answer in one word.", "berlin"),
    ("What is the opposite of 'up'? Answer in one word.", "down"),
    ("What is the opposite of 'old'? Answer in one word.", "young"),
    ("How many hours are in a day? Answer with the number.", "24"),
    ("Which planet is closest to the Sun? Answer in one word.", "mercury"),
    ("What color are bananas when ripe? Answer in one word.", "yellow"),
    ("Is 12 an odd or even number? Answer in one word.", "even"),
]

def _hash_items(items: list) -> str:
    raw = json.dumps(items, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]

def _calibrate_theta_for_kl(eval_kl_fn, direction: torch.Tensor, target_kl: float, sign: float = 1.0) -> tuple[float, dict]:
    """Бінарний пошук |theta| так, щоб середній KL(logits) відповідав target_kl."""
    lo, hi = 0.0, 0.25
    best_th, best_stats = 0.0, {"mean": 0.0, "p90": 0.0, "max": 0.0, "flips": 0}
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        st = eval_kl_fn(direction, sign * mid)
        if abs(st["mean"] - target_kl) < abs(best_stats["mean"] - target_kl):
            best_th, best_stats = sign * mid, st
        if st["mean"] < target_kl:
            lo = mid
        else:
            hi = mid
    return round(best_th, 5), best_stats

def run_morb_b3(layer_idx: int = 3) -> dict:
    print(f"🔬 [1/2] B.3 Contrastive Geometry: MorbLM v0.2 (L{layer_idx}, усі 60 validation)...")
    items = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    diag_items = [it for it in items if it.get("split") == "diagnostic"][:60]
    val_items = [it for it in items if it.get("split") == "validation"]  # усі 60

    model, cfg, tok, _ = load_guppy(MORB_V2)

    # 1. Будуємо вектори ТІЛЬКИ на diagnostic
    corr_acts, err_acts, all_acts = [], [], []
    for it in diag_items:
        ids = tok.encode(format_chatml(it["prompt"])).ids[: cfg.max_seq_len]
        cap = []
        hc = model.blocks[layer_idx].register_forward_hook(lambda _m, _i, o: cap.append((o[0] if isinstance(o, tuple) else o)[0, -1, :].detach().clone()))
        with torch.no_grad():
            _ = model(torch.tensor([ids], dtype=torch.long))
        hc.remove()
        rep = generate_reply(model, cfg, tok, it["prompt"], max_new_tokens=36)["text"]
        ok = _score_item(rep, it["expected"], it.get("eval_method", "contains_keyword"))
        all_acts.append(cap[0])
        (corr_acts if ok else err_acts).append(cap[0])

    mu_all = torch.stack(all_acts).mean(dim=0)
    mu_corr = torch.stack(corr_acts).mean(dim=0)
    mu_err = torch.stack(err_acts).mean(dim=0)
    u_global = mu_all / (mu_all.norm() + 1e-8)
    u_contrast = (mu_corr - mu_err)
    u_contrast = u_contrast / (u_contrast.norm() + 1e-8)
    u_rand = sample_random_directions(cfg.d_model, k=1, base_seed=404)[0]

    # 2. Базові логіти й точність на validation (60)
    val_ids = [tok.encode(format_chatml(it["prompt"])).ids[: cfg.max_seq_len] for it in val_items]
    base_logits, base_flags = [], []
    with torch.no_grad():
        for ids, it in zip(val_ids, val_items):
            out = model(torch.tensor([ids], dtype=torch.long))
            if isinstance(out, tuple):
                out = out[0]
            base_logits.append(out[0, -1, :].detach().float())
            rep = generate_reply(model, cfg, tok, it["prompt"], max_new_tokens=36)["text"]
            base_flags.append(int(_score_item(rep, it["expected"], it.get("eval_method", "contains_keyword"))))
    base_acc = round(100.0 * sum(base_flags) / len(val_items), 2)

    def eval_kl(direction: torch.Tensor, theta: float) -> dict:
        hk = make_orthogonal_rotation_hook(direction, theta)
        hh = model.blocks[layer_idx].register_forward_hook(hk) if hk is not None else None
        kls, flips = [], 0
        try:
            with torch.no_grad():
                for ids, bl in zip(val_ids[:20], base_logits[:20]):
                    out = model(torch.tensor([ids], dtype=torch.long))
                    if isinstance(out, tuple):
                        out = out[0]
                    lm = out[0, -1, :].detach().float()
                    kls.append(float(F.kl_div(F.log_softmax(lm, dim=-1), F.softmax(bl, dim=-1), reduction="sum").item()))
                    if int(lm.argmax()) != int(bl.argmax()):
                        flips += 1
        finally:
            if hh is not None:
                hh.remove()
        return {"mean": float(np.mean(kls)), "p90": float(np.percentile(kls, 90)), "max": float(np.max(kls)), "flips": flips}

    def eval_val(direction: torch.Tensor, theta: float) -> list[int]:
        hk = make_orthogonal_rotation_hook(direction, theta)
        hh = model.blocks[layer_idx].register_forward_hook(hk) if hk is not None else None
        flags = []
        try:
            for it in val_items:
                rep = generate_reply(model, cfg, tok, it["prompt"], max_new_tokens=36)["text"]
                flags.append(int(_score_item(rep, it["expected"], it.get("eval_method", "contains_keyword"))))
        finally:
            if hh is not None:
                hh.remove()
        return flags

    variants = [
        ("C: Contrast (corr-err)", u_contrast, +1.0),
        ("D: Opposite (err-corr)", u_contrast, -1.0),
        ("F: Global mean (-θ)", u_global, -1.0),
        ("E: Random (matched KL)", u_rand, +1.0),
    ]

    rows = []
    for budget in KL_BUDGETS:
        for name, dvec, sgn in variants:
            th, kl_st = _calibrate_theta_for_kl(eval_kl, dvec, budget, sign=sgn)
            flags = eval_val(dvec, th)
            acc = round(100.0 * sum(flags) / len(val_items), 2)
            p_val, fix, forg = mcnemar_exact_p(base_flags, flags)
            ci_l, ci_h = bootstrap_delta_ci(base_flags, flags)
            rows.append({
                "budget": budget, "variant": name, "theta": th,
                "kl_mean": round(kl_st["mean"], 5), "kl_p90": round(kl_st["p90"], 5), "kl_max": round(kl_st["max"], 5),
                "flips": kl_st["flips"], "acc": acc, "delta": round(acc - base_acc, 2),
                "fix": fix, "forg": forg, "p": p_val, "ci": f"[{ci_l:+.1f}, {ci_h:+.1f}]",
            })

    del model
    gc.collect()
    return {
        "arch": "MorbLM_v0.2", "layer": f"L{layer_idx}/6",
        "diag_stats": f"{len(corr_acts)} corr / {len(err_acts)} err (hash {_hash_items([x['id'] for x in diag_items])})",
        "val_hash": _hash_items([x["id"] for x in val_items]), "val_n": len(val_items),
        "base_acc": base_acc, "rows": rows,
    }

def run_smollm_b3(layer_idx: int = 21) -> dict:
    print(f"🔬 [2/2] B.3 Contrastive Geometry: SmolLM2-135M (L{layer_idx}, 20 diag / 20 val)...")
    full_bench = CROSS_BENCH + SMOLLM_EXTRA
    diag_items = full_bench[:20]
    val_items = full_bench[20:40]

    adapter = UniversalModelAdapter("HuggingFaceTB/SmolLM2-135M-Instruct")

    # 1. Будуємо контрастивний вектор ТІЛЬКИ на diagnostic (20)
    corr_acts, err_acts, all_acts = [], [], []
    for p, exp in diag_items:
        inp = adapter.tokenizer(adapter.format_prompt(p), return_tensors="pt", truncation=True, max_length=128)
        cap = []
        hc = adapter.blocks[layer_idx].register_forward_hook(lambda _m, _i, o: cap.append((o[0] if isinstance(o, tuple) else o)[0, -1, :].detach().clone()))
        with torch.no_grad():
            _ = adapter.model(**inp)
        hc.remove()
        rep = adapter.generate_reply(p, max_new_tokens=16)["text"]
        ok = score_ans(rep, exp)
        all_acts.append(cap[0])
        (corr_acts if ok else err_acts).append(cap[0])

    mu_all = torch.stack(all_acts).mean(dim=0)
    mu_corr = torch.stack(corr_acts).mean(dim=0)
    mu_err = torch.stack(err_acts).mean(dim=0)
    u_global = mu_all / (mu_all.norm() + 1e-8)
    u_contrast = (mu_corr - mu_err)
    u_contrast = u_contrast / (u_contrast.norm() + 1e-8)
    u_rand = sample_random_directions(adapter.profile["hidden_size"], k=1, base_seed=404)[0]

    # 2. Базові логіти й точність на validation (20)
    val_inps = [adapter.tokenizer(adapter.format_prompt(p), return_tensors="pt", truncation=True, max_length=128) for p, _ in val_items]
    base_logits, base_flags = [], []
    with torch.no_grad():
        for inp, (p, exp) in zip(val_inps, val_items):
            out = adapter.model(**inp)
            base_logits.append(out.logits[0, -1, :].detach().float())
            rep = adapter.generate_reply(p, max_new_tokens=16)["text"]
            base_flags.append(score_ans(rep, exp))
    base_acc = round(100.0 * sum(base_flags) / len(val_items), 2)

    def eval_kl(direction: torch.Tensor, theta: float) -> dict:
        hk = make_orthogonal_rotation_hook(direction, theta)
        hh = adapter.blocks[layer_idx].register_forward_hook(hk) if hk is not None else None
        kls, flips = [], 0
        try:
            with torch.no_grad():
                for inp, bl in zip(val_inps, base_logits):
                    out = adapter.model(**inp)
                    lm = out.logits[0, -1, :].detach().float()
                    kls.append(float(F.kl_div(F.log_softmax(lm, dim=-1), F.softmax(bl, dim=-1), reduction="sum").item()))
                    if int(lm.argmax()) != int(bl.argmax()):
                        flips += 1
        finally:
            if hh is not None:
                hh.remove()
        return {"mean": float(np.mean(kls)), "p90": float(np.percentile(kls, 90)), "max": float(np.max(kls)), "flips": flips}

    def eval_val(direction: torch.Tensor, theta: float) -> list[int]:
        hk = make_orthogonal_rotation_hook(direction, theta)
        hh = adapter.blocks[layer_idx].register_forward_hook(hk) if hk is not None else None
        flags = []
        try:
            for p, exp in val_items:
                rep = adapter.generate_reply(p, max_new_tokens=16)["text"]
                flags.append(score_ans(rep, exp))
        finally:
            if hh is not None:
                hh.remove()
        return flags

    variants = [
        ("C: Contrast (corr-err)", u_contrast, +1.0),
        ("D: Opposite (err-corr)", u_contrast, -1.0),
        ("F: Global mean (-θ)", u_global, -1.0),
        ("E: Random (matched KL)", u_rand, +1.0),
    ]

    rows = []
    for budget in KL_BUDGETS:
        for name, dvec, sgn in variants:
            th, kl_st = _calibrate_theta_for_kl(eval_kl, dvec, budget, sign=sgn)
            flags = eval_val(dvec, th)
            acc = round(100.0 * sum(flags) / len(val_items), 2)
            p_val, fix, forg = mcnemar_exact_p(base_flags, flags)
            ci_l, ci_h = bootstrap_delta_ci(base_flags, flags)
            rows.append({
                "budget": budget, "variant": name, "theta": th,
                "kl_mean": round(kl_st["mean"], 5), "kl_p90": round(kl_st["p90"], 5), "kl_max": round(kl_st["max"], 5),
                "flips": kl_st["flips"], "acc": acc, "delta": round(acc - base_acc, 2),
                "fix": fix, "forg": forg, "p": p_val, "ci": f"[{ci_l:+.1f}, {ci_h:+.1f}]",
            })

    adapter.unload()
    return {
        "arch": "SmolLM2-135M", "layer": f"L{layer_idx}/30",
        "diag_stats": f"{len(corr_acts)} corr / {len(err_acts)} err (hash {_hash_items(diag_items)})",
        "val_hash": _hash_items(val_items), "val_n": len(val_items),
        "base_acc": base_acc, "rows": rows,
    }

def main():
    init_v13_db()
    res_morb = run_morb_b3(layer_idx=3)
    res_smol = run_smollm_b3(layer_idx=21)

    lines = [
        "# 🎯 Звіт Етапу B.3: Contrastive Geometry з KL-калібруванням",
        f"- **Дата:** {datetime.now().isoformat()}",
        "- **Бюджети KL:** `0.0005, 0.001, 0.002, 0.004` | `HeldOutVault` не використовувався.",
        "",
    ]

    verdicts = {}
    for res in (res_morb, res_smol):
        best_c = max([r for r in res["rows"] if r["variant"].startswith("C:")], key=lambda x: x["acc"])
        best_e = max([r for r in res["rows"] if r["variant"].startswith("E:")], key=lambda x: x["acc"])
        ok = (best_c["acc"] > res["base_acc"]) and (best_c["acc"] > best_e["acc"]) and (best_c["forg"] == 0)
        verdicts[res["arch"]] = ok

        lines += [
            f"## {res['arch']} ({res['layer']})",
            f"- **Diagnostic:** {res['diag_stats']} | **Validation:** `{res['val_n']}` завдань (hash `{res['val_hash']}`)",
            f"- **Baseline (A, без втручання):** **`{res['base_acc']}%`**",
            "",
            "| KL Budget | Варіант | θ (рад) | KL mean / p90 / max | Flips | Acc | Δ (п.п.) | Fix/Forg | McNemar p | 95% CI |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in res["rows"]:
            lines.append(
                f"| `{r['budget']}` | {r['variant']} | `{r['theta']:+.4f}` | `{r['kl_mean']}` / `{r['kl_p90']}` / `{r['kl_max']}` "
                f"| {r['flips']} | {r['acc']}% | **{r['delta']:+.2f}** | +{r['fix']}/-{r['forg']} | {r['p']} | {r['ci']} |"
            )
        lines.append("")

    if all(verdicts.values()):
        hyp_status = "Кандидат на універсальність"
    elif any(verdicts.values()):
        hyp_status = "Невизначена"
    else:
        hyp_status = "Спростована"

    upsert_hypothesis(
        "HYP-V13-004", "StageB3_Contrastive",
        "Контрастивний напрямок (μ_correct - μ_incorrect) із KL-калібруванням перевершує Baseline та Random(matched KL) на обох архітектурах.",
        "Multi-Arch",
        "Якщо не перевершує Baseline і Random(matched KL) без забування — спростовується; перехід до локальної геометрії окремих помилок.",
        hyp_status,
    )
    lines.append(f"## Підсумковий статус гіпотези `HYP-V13-004`: **`{hyp_status}`**")

    out_p = DATA_DIR / "knowledge_base" / "StageB3_Contrastive_Report.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out_p.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
