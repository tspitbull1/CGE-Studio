import hashlib
import sys
from datetime import datetime
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adapters.universal_model import UniversalModelAdapter
from causal.context_gated_steering import ContextGatedSteeringBank
from causal.stats import bootstrap_delta_ci, mcnemar_exact_p
from database.v13_repo import init_v13_db, upsert_hypothesis
from scripts.run_stage_b4_4_smollm_geometry_map import SMOLLM_POOL
from scripts.run_stage_b4_5_smollm_divpos import EXTRA_SUBTLE
from scripts.run_stage_b_cross_arch import score_ans

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
LAYER_IDX = 17
TAU_GRID = (0.75, 0.80, 0.85, 0.90)

def eval_split(adapter, items: list[dict], bank: ContextGatedSteeringBank | None = None):
    hh = None
    if bank is not None:
        bank.reset_stats()
        hh = adapter.blocks[LAYER_IDX].register_forward_hook(bank.make_hook())
    flags = []
    try:
        for t in items:
            rep = adapter.generate_reply(t["prompt"], max_new_tokens=12)["text"]
            flags.append(int(score_ans(rep, t["expected"])))
    finally:
        if hh is not None:
            hh.remove()
    return flags, (bank.triggers if bank else 0), (bank.total_calls if bank else 0)

def main():
    init_v13_db()
    print(f"🚦 [Етап C.3] Context-Gated Local Steering на {MODEL_ID} (L{LAYER_IDX}/24)...")

    seen, tasks = set(), []
    for i, (p, e) in enumerate(SMOLLM_POOL + EXTRA_SUBTLE):
        h = hashlib.sha256((p + "|" + e).encode("utf-8")).hexdigest()[:12]
        if h not in seen:
            seen.add(h)
            tasks.append({"id": f"QW-{i+1:02d}", "prompt": p, "expected": e})

    diag_tasks = tasks[:35]
    val_tasks = tasks[35:]

    adapter = UniversalModelAdapter(MODEL_ID)
    for p in adapter.model.parameters():
        p.requires_grad_(False)

    # 1. Будуємо банк ортогональних векторів на diagnostic (Rank 2..5)
    keys, dirs, alphas = [], [], []
    for t in diag_tasks:
        p_ids = adapter.tokenizer.encode(adapter.format_prompt(t["prompt"]), add_special_tokens=False)[:128]
        cap = []
        hc = adapter.blocks[LAYER_IDX].register_forward_hook(lambda _m, _i, o: cap.append((o[0] if isinstance(o, tuple) else o)[0, -1, :].detach().float()))
        with torch.no_grad():
            logits = adapter.model(input_ids=torch.tensor([p_ids], dtype=torch.long)).logits[0, -1, :].detach().float()
        hc.remove()

        rep = adapter.generate_reply(t["prompt"], max_new_tokens=12)["text"]
        if score_ans(rep, t["expected"]):
            continue

        cands = []
        for v in (t["expected"], t["expected"].capitalize()):
            tids = adapter.tokenizer.encode(v, add_special_tokens=False)
            if tids:
                cands.append(tids[0])
        if not cands:
            continue
        w_tid = int(logits.argmax().item())
        best_r, best_tid, best_m = 999999, cands[0], 999.0
        for cid in set(cands):
            if cid == w_tid:
                continue
            r = int((logits > logits[cid]).sum().item()) + 1
            m = float(logits[w_tid].item() - logits[cid].item())
            if r < best_r:
                best_r, best_tid, best_m = r, cid, m
        if not (2 <= best_r <= 5):
            continue

        cap_h = []
        def _gh(_m, _i, o):
            h = o[0] if isinstance(o, tuple) else o
            h_req = h.detach().clone().requires_grad_(True)
            cap_h.append(h_req)
            return (h_req,) + o[1:] if isinstance(o, tuple) else h_req

        hh = adapter.blocks[LAYER_IDX].register_forward_hook(_gh)
        with torch.enable_grad():
            l_out = adapter.model(input_ids=torch.tensor([p_ids], dtype=torch.long)).logits[0, -1, :]
            (l_out[best_tid] - l_out[w_tid]).backward()
        hh.remove()
        g = cap_h[0].grad[0, -1, :].detach().float()
        gn = float(g.norm().item())
        if gn < 1e-6:
            continue

        alpha_est = min(0.85, max(0.20, 1.15 * best_m / gn))
        keys.append(cap[0])
        dirs.append(g / gn)
        alphas.append(alpha_est)

    print(f"  ✓ Зібрано банк із {len(keys)} near-miss векторів (diagnostic, Rank 2..5).")

    # 2. Перевірка на validation
    val_base, _, _ = eval_split(adapter, val_tasks, None)
    base_acc = round(100.0 * sum(val_base) / len(val_tasks), 2)

    rows = []
    if keys:
        for tau in TAU_GRID:
            bank = ContextGatedSteeringBank(keys, dirs, alphas, tau=tau)
            flags, tr, tot = eval_split(adapter, val_tasks, bank)
            acc = round(100.0 * sum(flags) / len(val_tasks), 2)
            p_val, fix, forg = mcnemar_exact_p(val_base, flags)
            ci_l, ci_h = bootstrap_delta_ci(val_base, flags)
            rows.append({
                "tau": tau, "acc": acc, "delta": round(acc - base_acc, 2),
                "fix": fix, "forg": forg, "p": p_val, "ci": f"[{ci_l:+.1f}, {ci_h:+.1f}]",
                "trig_pct": round(100.0 * tr / max(tot, 1), 2),
            })

    adapter.unload()

    any_clean = any(r["fix"] > 0 and r["forg"] == 0 for r in rows)
    status = "Кандидат на універсальність" if any_clean else "Невизначена"
    upsert_hypothesis(
        "HYP-V14-001", "StageC3_QwenGated",
        "Context-Gated банк ортогональних Jacobian-векторів на Qwen2.5-0.5B-Instruct.",
        "Multi-Arch",
        "Fix > 0 та Forg == 0 на validation Qwen2.5-0.5B.",
        status,
    )

    lines = [
        f"# 🚦 Звіт Етапу C.3: Context-Gated Steering (`{MODEL_ID}`, `L{LAYER_IDX}/24`)",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Банк (`diagnostic`, 35 завдань):** `{len(keys)}` векторів (`Rank 2..5`) | **Validation Baseline (35 завдань):** **`{base_acc}%`**",
        f"- **Статус `HYP-V14-001`:** **`{status}`**",
        "",
        "| Поріг `τ` | Acc | Δ (п.п.) | Fix/Forg | McNemar p | 95% CI | Спрацювань гейта (%) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['tau']}` | {r['acc']}% | **{r['delta']:+.2f}** | +{r['fix']}/-{r['forg']} | {r['p']} | {r['ci']} | `{r['trig_pct']}%` |"
        )
    if not rows:
        lines.append("| *(у diagnostic не знайдено помилок із Rank 2..5)* | — | — | — | — | — | — |")

    out_p = Path.home() / "CGE-Studio" / "reports" / "stage_c" / "StageC3_Qwen25_GatedSteering_Report.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out_p.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
