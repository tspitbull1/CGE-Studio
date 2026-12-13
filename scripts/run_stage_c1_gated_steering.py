import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark.evaluator import _score_item
from causal.context_gated_steering import ContextGatedSteeringBank
from causal.stats import bootstrap_delta_ci, mcnemar_exact_p
from database.v13_repo import init_v13_db, upsert_hypothesis
from models.guppy.loader import format_chatml, generate_reply, load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"
MORB_V2 = DATA_DIR / "validated_models" / "MorbLM_v0.2_LASER_win.pt"
if not MORB_V2.exists():
    MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"

LAYER_IDX = 3
TAU_GRID = (0.85, 0.90, 0.93, 0.95, 0.97)

def dedup_items(items: list[dict]) -> list[dict]:
    seen, out = set(), []
    for it in items:
        h = hashlib.sha256((it["prompt"] + "|" + it["expected"]).encode("utf-8")).hexdigest()[:12]
        if h not in seen:
            seen.add(h)
            out.append(it)
    return out

def eval_split(model, cfg, tok, items: list[dict], bank: ContextGatedSteeringBank | None = None) -> tuple[list[int], int, int]:
    hh = None
    if bank is not None:
        bank.reset_stats()
        hh = model.blocks[LAYER_IDX].register_forward_hook(bank.make_hook())
    flags = []
    try:
        for it in items:
            rep = generate_reply(model, cfg, tok, it["prompt"], max_new_tokens=36)["text"]
            flags.append(int(_score_item(rep, it["expected"], it.get("eval_method", "contains_keyword"))))
    finally:
        if hh is not None:
            hh.remove()
    tr = bank.triggers if bank is not None else 0
    tot = bank.total_calls if bank is not None else 0
    return flags, tr, tot

def main():
    init_v13_db()
    print("🚦 [v1.4.1 / Етап C.1] Запуск Context-Gated Local Steering (MorbLM v0.2, L3/6)...")

    raw_items = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    diag_items = dedup_items([it for it in raw_items if it.get("split") == "diagnostic"])
    val_items = dedup_items([it for it in raw_items if it.get("split") == "validation"])
    held_items = dedup_items([it for it in raw_items if it.get("split") in ("heldout", "held_out", "test")])

    model, cfg, tok, _ = load_guppy(MORB_V2)
    for p in model.parameters():
        p.requires_grad_(False)

    # 1. Будуємо банк ортогональних векторів ВИКЛЮЧНО на diagnostic (Rank 2..5)
    keys, dirs, alphas = [], [], []
    for it in diag_items:
        ids = tok.encode(format_chatml(it["prompt"])).ids[: cfg.max_seq_len]
        cap = []
        hc = model.blocks[LAYER_IDX].register_forward_hook(lambda _m, _i, o: cap.append((o[0] if isinstance(o, tuple) else o)[0, -1, :].detach().float()))
        with torch.no_grad():
            out = model(torch.tensor([ids], dtype=torch.long))
            logits = (out[0][0, -1, :] if isinstance(out, tuple) else out[0, -1, :]).detach().float()
        hc.remove()

        rep = generate_reply(model, cfg, tok, it["prompt"], max_new_tokens=36)["text"]
        if _score_item(rep, it["expected"], it.get("eval_method", "contains_keyword")):
            continue

        exp_ids = tok.encode(it["expected"]).ids
        c_tid = exp_ids[0] if exp_ids else 0
        w_tid = int(logits.argmax().item())
        rank = int((logits > logits[c_tid]).sum().item()) + 1
        if not (2 <= rank <= 5):
            continue

        margin = float(logits[w_tid].item() - logits[c_tid].item())
        cap_h = []
        def _gh(_m, _i, o):
            h = o[0] if isinstance(o, tuple) else o
            h_req = h.detach().clone().requires_grad_(True)
            cap_h.append(h_req)
            return (h_req,) + o[1:] if isinstance(o, tuple) else h_req

        hh = model.blocks[LAYER_IDX].register_forward_hook(_gh)
        with torch.enable_grad():
            o2 = model(torch.tensor([ids], dtype=torch.long))
            l_out = o2[0][0, -1, :] if isinstance(o2, tuple) else o2[0, -1, :]
            (l_out[c_tid] - l_out[w_tid]).backward()
        hh.remove()
        g = cap_h[0].grad[0, -1, :].detach().float()
        g_norm = float(g.norm().item())
        if g_norm < 1e-6:
            continue

        # Точний лінійний розрахунок α за законом B.4.3: α ≈ 1.2 * margin / ‖∇h‖ (обмежений 0.45 для безпеки)
        alpha_est = min(0.45, max(0.15, 1.2 * margin / g_norm))
        keys.append(cap[0])
        dirs.append(g / g_norm)
        alphas.append(alpha_est)

    print(f"  ✓ Зібрано банк із {len(keys)} дедуплікованих near-miss векторів (diagnostic).")

    # 2. Підбір порогу τ на validation
    val_base, _, _ = eval_split(model, cfg, tok, val_items, None)
    val_base_acc = round(100.0 * sum(val_base) / len(val_items), 2)

    val_rows = []
    best_tau, best_score = TAU_GRID[-1], -999.0
    for tau in TAU_GRID:
        bank = ContextGatedSteeringBank(keys, dirs, alphas, tau=tau)
        flags, tr, tot = eval_split(model, cfg, tok, val_items, bank)
        acc = round(100.0 * sum(flags) / len(val_items), 2)
        p_val, fix, forg = mcnemar_exact_p(val_base, flags)
        ci_l, ci_h = bootstrap_delta_ci(val_base, flags)
        score = (fix - 2.0 * forg)
        if score > best_score:
            best_score, best_tau = score, tau
        val_rows.append({
            "tau": tau, "acc": acc, "delta": round(acc - val_base_acc, 2),
            "fix": fix, "forg": forg, "p": p_val, "ci": f"[{ci_l:+.1f}, {ci_h:+.1f}]",
            "trig_pct": round(100.0 * tr / max(tot, 1), 2),
        })

    # 3. Заморожений аудит найкращого τ на HeldOutVault
    held_line = "HeldOutVault не знайдено в benchmark_v1.jsonl"
    if held_items:
        h_base, _, _ = eval_split(model, cfg, tok, held_items, None)
        bank_best = ContextGatedSteeringBank(keys, dirs, alphas, tau=best_tau)
        h_mod, h_tr, h_tot = eval_split(model, cfg, tok, held_items, bank_best)
        hb_acc = round(100.0 * sum(h_base) / len(held_items), 2)
        hm_acc = round(100.0 * sum(h_mod) / len(held_items), 2)
        hp, hfix, hforg = mcnemar_exact_p(h_base, h_mod)
        hci_l, hci_h = bootstrap_delta_ci(h_base, h_mod)
        held_line = (
            f"**HeldOutVault ({len(held_items)} завдань, заморожений `τ = {best_tau}`):** "
            f"Baseline `{hb_acc}%` → Gated `{hm_acc}%` (**{hm_acc - hb_acc:+.2f} п.п.**) | "
            f"Fix/Forg: `+{hfix}/-{hforg}` | McNemar `p = {hp}` | 95% CI `[{hci_l:+.1f}, {hci_h:+.1f}]` | "
            f"Спрацювань гейта: `{round(100.0 * h_tr / max(h_tot, 1), 2)}%`"
        )
        hyp_status = "Підтверджена локально" if (hfix > 0 and hforg == 0) else ("Спростована" if hforg > hfix else "Невизначена")
    else:
        hyp_status = "Невизначена"

    upsert_hypothesis(
        "HYP-V14-001", "StageC1_GatedSteering",
        "Context-Gated банк ортогональних Jacobian-векторів (diagnostic -> validation -> HeldOutVault) виправляє near-miss без деградації правильних.",
        "GuppyLM/MorbLM",
        "На HeldOutVault Fix > 0 і Forg == 0.",
        hyp_status,
    )

    lines = [
        "# 🚦 Звіт Етапу C.1 (v1.4.1): Context-Gated Local Steering (`MorbLM v0.2`, `L3/6`)",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Банк векторів:** `{len(keys)}` дедуплікованих `near-miss` із `diagnostic` (`Rank 2..5`).",
        f"- **Validation Baseline ({len(val_items)} завдань):** **`{val_base_acc}%`** | **Обраний поріг:** `τ = {best_tau}`",
        "",
        "## 1. Калібрування порогу `τ` на `validation`",
        "| Поріг `τ` | Acc | Δ (п.п.) | Fix/Forg | McNemar p | 95% CI | Спрацювань гейта (%) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in val_rows:
        lines.append(
            f"| `{r['tau']}` | {r['acc']}% | **{r['delta']:+.2f}** | +{r['fix']}/-{r['forg']} | {r['p']} | {r['ci']} | `{r['trig_pct']}%` |"
        )

    lines += [
        "",
        "## 2. Заморожений аудит на `HeldOutVault`",
        f"- {held_line}",
        f"- **Статус гіпотези `HYP-V14-001`:** **`{hyp_status}`**",
    ]

    out_p = Path.home() / "CGE-Studio" / "reports" / "stage_c" / "StageC1_GatedSteering_Report.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out_p.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
