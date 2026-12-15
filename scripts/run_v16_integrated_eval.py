import json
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

def aligned(tok, prompt: str, expected: str, max_len: int):
    ps = format_chatml(prompt)
    pi, fi = tok.encode(ps).ids, tok.encode(ps + expected).ids
    d = 0
    while d < len(pi) and d < len(fi) and pi[d] == fi[d]:
        d += 1
    return (fi[:d][:max_len], int(fi[d])) if d < len(fi) else None

def eval_mode(model, cfg, tok, items, blind_gate: bool):
    base_ok, final_ok, solved, abst_conf, abst_risk, degraded = 0, 0, 0, 0, 0, 0
    for it in items:
        al = aligned(tok, it["prompt"], it["expected"], cfg.max_seq_len)
        if al is None:
            continue
        ctx_ids, c_tid = al
        ev = it.get("eval_method", "contains_keyword")
        b_pass = bool(_score_item(generate_reply(model, cfg, tok, it["prompt"], max_new_tokens=36)["text"], it["expected"], ev))
        base_ok += int(b_pass)
        res = optimize_local_boundary(model, 3, ctx_ids, c_tid, blind_gate=blind_gate)
        if res.decision == "SOLVED" and res.direction is not None and res.alpha > 0:
            solved += 1
            hk = model.blocks[3].register_forward_hook(make_step1_hook(res.direction, res.alpha))
            try:
                f_pass = bool(_score_item(generate_reply(model, cfg, tok, it["prompt"], max_new_tokens=36)["text"], it["expected"], ev))
            finally:
                hk.remove()
        else:
            f_pass = b_pass
            abst_conf += int(res.decision == "ABSTAIN_CONFIDENT")
            abst_risk += int(res.decision == "ABSTAIN_HIGH_RISK")
        final_ok += int(f_pass)
        degraded += int(b_pass and not f_pass)
    return len(items), base_ok, final_ok, solved, abst_conf, abst_risk, degraded

def main():
    raw = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    model, cfg, tok, _ = load_guppy(MORB_V2)
    for p in model.parameters():
        p.requires_grad_(False)
    val = [x for x in raw if x.get("split") == "validation"]
    held = [x for x in raw if x.get("split") == "heldout"]
    vb, vo = eval_mode(model, cfg, tok, val, True), eval_mode(model, cfg, tok, val, False)
    hb, ho = eval_mode(model, cfg, tok, held, True), eval_mode(model, cfg, tok, held, False)
    lines = [
        "# 🚀 Звіт v1.6.0: Causal Geometric Optimizer — End-to-End Evaluation (`MorbLM v0.2`)",
        f"- **Дата:** {datetime.now().isoformat()}",
        "- **Політика:** `Multi-Token QP (Top-5)` + `Fisher KL Est` + `Step-1-Only Hook` + `max_kl_auto = 0.025`",
        "",
        "| Спліт / Режим | Base Acc | Final Acc | Δ Acc | Втручань (`SOLVED`) | Abstain (Conf / Risk) | Деградацій |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for lbl, s in [("Validation `Blind-Gated`", vb), ("Validation `Oracle-Gate`", vo), ("HeldOut `Blind-Gated`", hb), ("HeldOut `Oracle-Gate`", ho)]:
        n, b, f, sv, ac, ar, dg = s
        lines.append(f"| {lbl} (`N={n}`) | `{b}/{n}` (`{100*b/n:.1f}%`) | **`{f}/{n}` (`{100*f/n:.1f}%`)** | `{100*(f-b)/n:+.2f} п.п.` | `{sv}` | `{ac}` / `{ar}` | **`{dg}`** |")
    out = Path.home() / "CGE-Studio" / "reports" / "v16" / "Stage5_v16_Integrated_Report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
