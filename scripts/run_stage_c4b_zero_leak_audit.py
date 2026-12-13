import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark.evaluator import _score_item
from causal.context_gated_steering import ContextGatedSteeringBank
from causal.counterfactual import sample_random_directions
from causal.stats import bootstrap_delta_ci, mcnemar_exact_p
from models.guppy.loader import format_chatml, generate_reply, load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"
MORB_V2 = DATA_DIR / "validated_models" / "MorbLM_v0.2_LASER_win.pt"
if not MORB_V2.exists():
    MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"

LAYER_IDX = 3
FROZEN_TAU = 0.85

def item_hash(it: dict) -> str:
    return hashlib.sha256((it["prompt"] + "|" + it["expected"]).encode("utf-8")).hexdigest()[:12]

def dedup_items(items: list[dict]) -> list[dict]:
    seen, out = set(), []
    for it in items:
        h = item_hash(it)
        if h not in seen:
            seen.add(h)
            out.append(it)
    return out

def eval_with_audit(model, cfg, tok, items: list[dict], base_flags: list[int], base_logits: list[torch.Tensor], bank: ContextGatedSteeringBank | None):
    flags, triggered_tasks, kls = [], [], []
    hh = model.blocks[LAYER_IDX].register_forward_hook(bank.make_hook()) if bank is not None else None
    try:
        for idx, it in enumerate(items):
            # 1. Step-0 KL audit
            ids = tok.encode(format_chatml(it["prompt"])).ids[: cfg.max_seq_len]
            if bank is not None:
                bank.reset_stats()
            with torch.no_grad():
                out = model(torch.tensor([ids], dtype=torch.long))
                lm = (out[0][0, -1, :] if isinstance(out, tuple) else out[0, -1, :]).detach().float()
            kls.append(float(F.kl_div(F.log_softmax(lm, dim=-1), F.softmax(base_logits[idx], dim=-1), reduction="sum").item()))

            # 2. Full generation + task-level trigger check
            if bank is not None:
                bank.reset_stats()
            rep = generate_reply(model, cfg, tok, it["prompt"], max_new_tokens=36)["text"]
            ok = int(_score_item(rep, it["expected"], it.get("eval_method", "contains_keyword")))
            flags.append(ok)
            triggered_tasks.append(1 if (bank is not None and bank.triggers > 0) else 0)
    finally:
        if hh is not None:
            hh.remove()

    acc = round(100.0 * sum(flags) / len(items), 2)
    p_val, fix, forg = mcnemar_exact_p(base_flags, flags)
    ci_l, ci_h = bootstrap_delta_ci(base_flags, flags)

    act_total = sum(triggered_tasks)
    useful_act = sum(1 for b, f, t in zip(base_flags, flags, triggered_tasks) if b == 0 and f == 1 and t == 1)
    false_act = sum(1 for b, t in zip(base_flags, triggered_tasks) if b == 1 and t == 1)
    missed_act = sum(1 for b, t in zip(base_flags, triggered_tasks) if b == 0 and t == 0)
    base_errs = sum(1 for b in base_flags if b == 0)

    prec = round(100.0 * useful_act / act_total, 1) if act_total > 0 else 0.0
    rec = round(100.0 * fix / base_errs, 1) if base_errs > 0 else 0.0
    kl_str = f"{np.mean(kls):.4f}/{np.percentile(kls, 50):.4f}/{np.percentile(kls, 90):.4f}/{np.percentile(kls, 95):.4f}/{np.max(kls):.4f}"

    return {
        "acc": acc, "fix": fix, "forg": forg, "p": p_val, "ci": f"[{ci_l:+.1f}, {ci_h:+.1f}]",
        "act_total": act_total, "useful_act": useful_act, "false_act": false_act, "missed_act": missed_act,
        "prec": prec, "rec": rec, "kl": kl_str,
    }

def main():
    print("🔍 [Етап C.4] Запуск повного аудиту Context-Gated Steering (MorbLM v0.2, L3/6)...")
    raw_items = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    diag_items = dedup_items([it for it in raw_items if it.get("split") == "diagnostic"])
    val_items = dedup_items([it for it in raw_items if it.get("split") == "validation"])
    held_items = dedup_items([it for it in raw_items if it.get("split") in ("heldout", "held_out", "test")])

    # 1. Bank & Split Overlap Audit
    h_diag = {item_hash(it) for it in diag_items}
    val_items = [it for it in val_items if item_hash(it) not in h_diag]
    h_val_clean = {item_hash(it) for it in val_items}
    held_items = [it for it in held_items if item_hash(it) not in h_diag and item_hash(it) not in h_val_clean]
    h_val = {item_hash(it) for it in val_items}
    h_held = {item_hash(it) for it in held_items}
    ov_dv = len(h_diag & h_val)
    ov_dh = len(h_diag & h_held)
    ov_vh = len(h_val & h_held)

    model, cfg, tok, _ = load_guppy(MORB_V2)
    for p in model.parameters():
        p.requires_grad_(False)

    # 2. Будуємо заморожений банк на diagnostic (точно як у C.1)
    keys, dirs, alphas, bank_meta = [], [], [], []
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
        gn = float(g.norm().item())
        if gn < 1e-6:
            continue

        alpha_est = min(0.45, max(0.15, 1.2 * margin / gn))
        keys.append(cap[0])
        dirs.append(g / gn)
        alphas.append(alpha_est)
        bank_meta.append({"id": it["id"], "hash": item_hash(it), "rank": rank, "alpha": round(alpha_est, 3)})

    rand_dirs = sample_random_directions(cfg.d_model, k=len(dirs), base_seed=909)
    opp_dirs = [-u for u in dirs]

    ablations = [
        ("Gated Target (τ=0.85)", ContextGatedSteeringBank(keys, dirs, alphas, tau=FROZEN_TAU)),
        ("Bank No-Gate (τ=-1.0)", ContextGatedSteeringBank(keys, dirs, alphas, tau=-1.0)),
        ("Gated Opposite (τ=0.85)", ContextGatedSteeringBank(keys, opp_dirs, alphas, tau=FROZEN_TAU)),
        ("Gated Random (τ=0.85)", ContextGatedSteeringBank(keys, rand_dirs, alphas, tau=FROZEN_TAU)),
    ]

    def run_split_audit(name: str, items: list[dict]):
        base_logits, base_flags = [], []
        with torch.no_grad():
            for it in items:
                ids = tok.encode(format_chatml(it["prompt"])).ids[: cfg.max_seq_len]
                out = model(torch.tensor([ids], dtype=torch.long))
                base_logits.append((out[0][0, -1, :] if isinstance(out, tuple) else out[0, -1, :]).detach().float())
                rep = generate_reply(model, cfg, tok, it["prompt"], max_new_tokens=36)["text"]
                base_flags.append(int(_score_item(rep, it["expected"], it.get("eval_method", "contains_keyword"))))
        base_acc = round(100.0 * sum(base_flags) / len(items), 2)
        rows = []
        for label, bank in ablations:
            res = eval_with_audit(model, cfg, tok, items, base_flags, base_logits, bank)
            rows.append({"label": label, "delta": round(res["acc"] - base_acc, 2), **res})
        return base_acc, sum(1 for f in base_flags if f == 0), rows

    val_acc, val_errs, val_rows = run_split_audit("validation", val_items)
    held_acc, held_errs, held_rows = run_split_audit("HeldOutVault", held_items)

    lines = [
        "# 🔍 Звіт Етапу C.4b (Zero-Leakage): Незалежний аудит та абляції Context-Gated Steering (`MorbLM v0.2`, `L3/6`)",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Банк:** `{len(keys)}` векторів (`diagnostic`, `Rank 2..5`, заморожений `τ = {FROZEN_TAU}`).",
        f"- **Перетин хешів між сплітами (витік даних):** `diag∩val = {ov_dv}` | `diag∩held = {ov_dh}` | `val∩held = {ov_vh}`",
        "",
    ]

    for title, b_acc, b_errs, rows, n_tot in (
        ("1. Аудит та абляції на `validation`", val_acc, val_errs, val_rows, len(val_items)),
        ("2. Аудит та абляції на запечатаному `HeldOutVault`", held_acc, held_errs, held_rows, len(held_items)),
    ):
        lines += [
            f"## {title} (`N={n_tot}`, Baseline: `{b_acc}%`, помилок: `{b_errs}`)",
            "| Конфігурація | Acc | Δ (п.п.) | Fix/Forg | McNemar p | Act (Useful/False/Missed) | `Precision_gate` | `Recall_gate` | KL (mean/p50/p90/p95/max) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in rows:
            lines.append(
                f"| **{r['label']}** | {r['acc']}% | **{r['delta']:+.2f}** | +{r['fix']}/-{r['forg']} | {r['p']} "
                f"| `{r['act_total']}` (`{r['useful_act']}`/`{r['false_act']}`/`{r['missed_act']}`) "
                f"| **{r['prec']}%** | **{r['rec']}%** | `{r['kl']}` |"
            )
        lines.append("")

    out_p = Path.home() / "CGE-Studio" / "reports" / "stage_c" / "StageC4b_ZeroLeak_Audit_Report.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out_p.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
