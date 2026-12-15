import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from benchmark.evaluator import _score_item
from causal.geometric_optimizer import make_step1_hook, optimize_local_boundary
from models.guppy.loader import format_chatml, generate_reply, load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v2_clean.jsonl"
MORB_V2 = DATA_DIR / "validated_models" / "MorbLM_v0.2_LASER_win.pt"
if not MORB_V2.exists():
    MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"

def sha256_short(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]

def aligned_tail(tok, prompt: str, expected: str, max_seq_len: int, max_new: int = 36):
    ps = format_chatml(prompt)
    pi, fi = tok.encode(ps).ids, tok.encode(ps + expected).ids
    d = 0
    while d < len(pi) and d < len(fi) and pi[d] == fi[d]:
        d += 1
    if d >= len(fi):
        return None
    ctx_lim = max(8, max_seq_len - max_new)
    return fi[:d][-ctx_lim:], int(fi[d])

def eval_split(model, cfg, tok, items, tau_gap: float, blind_gate: bool):
    st = {"n": 0, "base_ok": 0, "final_ok": 0, "trig": 0, "fixed": 0, "degr": 0,
          "ab_conf": 0, "ab_risk": 0, "ab_other": 0, "kl_rel_errs": []}
    for it in items:
        al = aligned_tail(tok, it["prompt"], it["expected"], cfg.max_seq_len, 36)
        if al is None:
            continue
        ctx_ids, c_tid = al
        ev = it.get("eval_method", "contains_keyword")
        b_pass = bool(_score_item(generate_reply(model, cfg, tok, it["prompt"], max_new_tokens=36)["text"], it["expected"], ev))
        res = optimize_local_boundary(model, 3, ctx_ids, c_tid, tau_gap=tau_gap, blind_gate=blind_gate)
        st["n"] += 1
        st["base_ok"] += int(b_pass)
        if res.alpha > 0 and res.kl_actual > 1e-8:
            st["kl_rel_errs"].append(abs(res.kl_est - res.kl_actual) / res.kl_actual)
        if res.decision == "SOLVED" and res.direction is not None and res.alpha > 0:
            st["trig"] += 1
            hk = model.blocks[3].register_forward_hook(make_step1_hook(res.direction, res.alpha))
            try:
                f_pass = bool(_score_item(generate_reply(model, cfg, tok, it["prompt"], max_new_tokens=36)["text"], it["expected"], ev))
            finally:
                hk.remove()
        else:
            f_pass = b_pass
            if res.decision == "ABSTAIN_CONFIDENT":
                st["ab_conf"] += 1
            elif res.decision == "ABSTAIN_HIGH_RISK":
                st["ab_risk"] += 1
            elif res.decision in ("QP_FAILED", "NO_FEASIBLE"):
                st["ab_other"] += 1
        st["final_ok"] += int(f_pass)
        st["fixed"] += int((not b_pass) and f_pass)
        st["degr"] += int(b_pass and (not f_pass))
    return st

def main():
    raw = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    model, cfg, tok, _ = load_guppy(MORB_V2)
    for p in model.parameters():
        p.requires_grad_(False)
    diag = [x for x in raw if x.get("split") == "diagnostic"]
    val = [x for x in raw if x.get("split") == "validation"]
    held = [x for x in raw if x.get("split") == "heldout"]

    # Підбір порогу τ_gap виключно на Diagnostic (N=75)
    best_tau, best_score = 0.25, -999
    cal_rows = []
    for tau in [0.15, 0.20, 0.25, 0.30, 0.40]:
        sd = eval_split(model, cfg, tok, diag, tau, blind_gate=True)
        sc = sd["fixed"] - 3 * sd["degr"]
        cal_rows.append((tau, sd))
        if sc > best_score:
            best_score, best_tau = sc, tau

    vb, vo = eval_split(model, cfg, tok, val, best_tau, True), eval_split(model, cfg, tok, val, best_tau, False)
    hb, ho = eval_split(model, cfg, tok, held, best_tau, True), eval_split(model, cfg, tok, held, best_tau, False)

    all_errs = vb["kl_rel_errs"] + vo["kl_rel_errs"] + hb["kl_rel_errs"] + ho["kl_rel_errs"]
    med_kl_err = sorted(all_errs)[len(all_errs) // 2] if all_errs else 0.0

    lines = [
        "# 🚀 Звіт v1.6.1: Causal Geometric Optimizer — Hardened End-to-End Evaluation",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Ваги:** `{MORB_V2.name}` (`SHA-256: {sha256_short(MORB_V2)}`) | **Датасет:** `benchmark_v2_clean.jsonl` (`SHA-256: {sha256_short(BENCH_FILE)}`)",
        f"- **Калібрування порогу:** `τ_gap = {best_tau:.2f}` обрано **тільки на `Diagnostic (N=75)`** і заморожено для `Validation` та `HeldOut`.",
        f"- **Точність Fisher-оцінки `kl_est = 0.5·H_KL·α²`:** медіанна відносна похибка = **`{med_kl_err*100:.2f}%`**",
        "",
        "## 1. Калібрування `τ_gap` на `Diagnostic` (`N=75`)",
        "| `τ_gap` | Triggered (`α>0`) | Actually Fixed (`Fail→Pass`) | Degraded (`Pass→Fail`) | Чистий виграш |",
        "| :---: | :---: | :---: | :---: | :---: |",
    ]
    for tau, sd in cal_rows:
        mark = " **(Selected)**" if tau == best_tau else ""
        lines.append(f"| `{tau:.2f}`{mark} | `{sd['trig']}` | **`+{sd['fixed']}`** | `{sd['degr']}` | `{sd['fixed'] - sd['degr']:+d}` |")

    lines += [
        "",
        "## 2. Незалежна оцінка на Frozen `Validation (N=57)` та `HeldOut (N=56)`",
        "| Спліт / Режим | Base Acc | Final Acc | Δ Acc | Triggered | Fixed (`Fail→Pass`) | Degraded (`Pass→Fail`) | Abstain (`Conf / Risk / Other`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for lbl, s in [("Validation `Blind-Gate + Target-QP`", vb), ("Validation `Oracle-Gate + Target-QP`", vo),
                   ("HeldOut `Blind-Gate + Target-QP`", hb), ("HeldOut `Oracle-Gate + Target-QP`", ho)]:
        n, b, f = s["n"], s["base_ok"], s["final_ok"]
        lines.append(
            f"| {lbl} (`N={n}`) | `{b}/{n}` (`{100*b/n:.1f}%`) | **`{f}/{n}` (`{100*f/n:.1f}%`)** | `{100*(f-b)/n:+.2f} п.п.` "
            f"| `{s['trig']}` | **`+{s['fixed']}`** | **`{s['degr']}`** | `{s['ab_conf']} / {s['ab_risk']} / {s['ab_other']}` |"
        )
    out = Path.home() / "CGE-Studio" / "reports" / "v16" / "Stage5_v16_Integrated_Report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
