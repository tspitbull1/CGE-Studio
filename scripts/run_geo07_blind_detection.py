import json
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark.evaluator import _score_item
from models.guppy.loader import format_chatml, generate_reply, load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v2_clean.jsonl"
MORB_V2 = DATA_DIR / "validated_models" / "MorbLM_v0.2_LASER_win.pt"
if not MORB_V2.exists():
    MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"

def get_aligned_target(tok, prompt: str, expected: str, max_len: int):
    p_str = format_chatml(prompt)
    p_ids = tok.encode(p_str).ids
    f_ids = tok.encode(p_str + expected).ids
    div = 0
    while div < len(p_ids) and div < len(f_ids) and p_ids[div] == f_ids[div]:
        div += 1
    if div >= len(f_ids):
        return None
    return f_ids[:div][:max_len], int(f_ids[div])

def compute_auroc_auprc(y_true: np.ndarray, scores: np.ndarray):
    order = np.argsort(-scores)
    y = y_true[order]
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5, 0.0
    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)
    tpr = np.concatenate([[0.0], tp / n_pos])
    fpr = np.concatenate([[0.0], fp / n_neg])
    auroc = float(np.trapezoid(tpr, fpr))
    prec = tp / np.maximum(1, tp + fp)
    auprc = float(np.sum(prec[y == 1]) / n_pos)
    return auroc, auprc
def scan_split(model, cfg, tok, items: list[dict]):
    rows = []
    for it in items:
        al = get_aligned_target(tok, it["prompt"], it["expected"], cfg.max_seq_len)
        if al is None:
            continue
        ctx_ids, c_tid = al
        with torch.no_grad():
            out = model(torch.tensor([ctx_ids], dtype=torch.long))
            logits0 = (out[0][0, -1, :] if isinstance(out, tuple) else out[0, -1, :]).detach().float()
        rep0 = generate_reply(model, cfg, tok, it["prompt"], max_new_tokens=36)["text"]
        base_ok = bool(_score_item(rep0, it["expected"], it.get("eval_method", "contains_keyword")))
        rank_c = int((logits0 > logits0[c_tid]).sum().item()) + 1

        # Сліпі сигнали (жодного доступу до c_tid або expected)
        probs0 = F.softmax(logits0, dim=-1)
        top2 = torch.topk(logits0, 2).values
        gap12 = float(top2[0].item() - top2[1].item())
        ent = float(-(probs0 * torch.log(probs0 + 1e-12)).sum().item())
        p_top1 = float(probs0.max().item())

        rows.append({
            "id": it["id"],
            "base_ok": base_ok,
            "is_error": not base_ok,
            "is_nearmiss": (not base_ok) and (2 <= rank_c <= 5),
            "rank_c": rank_c,
            "gap12": gap12,
            "entropy": ent,
            "p_top1": p_top1,
        })
    return rows

def main():
    raw = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    model, cfg, tok, _ = load_guppy(MORB_V2)
    for p in model.parameters():
        p.requires_grad_(False)

    rd = scan_split(model, cfg, tok, [x for x in raw if x.get("split") == "diagnostic"])
    rv = scan_split(model, cfg, tok, [x for x in raw if x.get("split") == "validation"])

    def auc_summary(rs):
        y_err = np.array([1 if r["is_error"] else 0 for r in rs])
        y_nm = np.array([1 if r["is_nearmiss"] else 0 for r in rs])
        s_gap = np.array([-r["gap12"] for r in rs])
        s_ent = np.array([r["entropy"] for r in rs])
        return (
            compute_auroc_auprc(y_err, s_gap),
            compute_auroc_auprc(y_err, s_ent),
            compute_auroc_auprc(y_nm, s_gap),
            compute_auroc_auprc(y_nm, s_ent),
        )

    ad, av = auc_summary(rd), auc_summary(rv)
    taus = [0.15, 0.25, 0.40, 0.65, 1.00, 99.0]
    n_v = len(rv)
    base_acc_v = sum(1 for r in rv if r["base_ok"]) / n_v

    lines = [
        "# 🕵️ Звіт v1.6 / GEO-07: Blind vs Oracle Conflict Detection (`MorbLM v0.2`)",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Вибірка:** `Diagnostic N={len(rd)}` | Frozen `Validation N={n_v}` (`Base Acc = {base_acc_v*100:.2f}%`)",
        "",
        "## 1. Якість сліпого виявлення конфліктів (`AUROC` / `AUPRC`)",
        "| Ціль виявлення | Сліпий сигнал | `Diagnostic` AUROC / AUPRC | `Validation` AUROC / AUPRC |",
        "| :--- | :--- | :---: | :---: |",
        f"| Будь-яка помилка (`is_error`) | `-Top12_Gap` | `{ad[0][0]:.3f}` / `{ad[0][1]:.3f}` | `{av[0][0]:.3f}` / `{av[0][1]:.3f}` |",
        f"| Будь-яка помилка (`is_error`) | `Entropy H(p)` | `{ad[1][0]:.3f}` / `{ad[1][1]:.3f}` | `{av[1][0]:.3f}` / `{av[1][1]:.3f}` |",
        f"| **Near-Miss (`Rank 2..5`)** | **`-Top12_Gap`** | **`{ad[2][0]:.3f}` / `{ad[2][1]:.3f}`** | **`{av[2][0]:.3f}` / `{av[2][1]:.3f}`** |",
        f"| **Near-Miss (`Rank 2..5`)** | `Entropy H(p)` | `{ad[3][0]:.3f}` / `{ad[3][1]:.3f}` | `{av[3][0]:.3f}` / `{av[3][1]:.3f}` |",
        "",
        "## 2. Крива селективної точності `Accuracy(coverage)` на Frozen `Validation` (`N=57`)",
        "| Поріг `Top12_Gap ≤ τ` | Coverage (втручань) | Abstain (утримань) | Precision (`Near-Miss`) | False Alarm (вже вірні) | Oracle-Upper Acc |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for tau in taus:
        flagged = [r for r in rv if r["gap12"] <= tau]
        cov = len(flagged) / n_v
        abst = 1.0 - cov
        nm_caught = sum(1 for r in flagged if r["is_nearmiss"])
        false_al = sum(1 for r in flagged if r["base_ok"])
        prec_nm = (nm_caught / len(flagged)) if flagged else 0.0
        # Верхня межа Oracle-assisted (якщо false_alarm не ламається, а caught near-miss виправляється)
        oracle_upper = (sum(1 for r in rv if r["base_ok"]) + nm_caught) / n_v
        t_lbl = "ALL (100%)" if tau > 50 else f"`≤ {tau:.2f}`"
        lines.append(
            f"| {t_lbl} | `{len(flagged)}/{n_v}` (`{cov*100:.1f}%`) | `{abst*100:.1f}%` "
            f"| `{prec_nm*100:.1f}%` (`{nm_caught}/{len(flagged)}`) | `{false_al}` | `{oracle_upper*100:.2f}%` |"
        )

    out_p = Path.home() / "CGE-Studio" / "reports" / "v16" / "Stage3_GEO07_BlindDetection_Report.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out_p.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
