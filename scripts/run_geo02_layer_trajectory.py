import json
import sys
from datetime import datetime
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark.evaluator import _score_item
from causal.local_intervention import make_additive_local_hook
from models.guppy.loader import format_chatml, generate_reply, load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v2_clean.jsonl"
if not BENCH_FILE.exists():
    BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"

MORB_V2 = DATA_DIR / "validated_models" / "MorbLM_v0.2_LASER_win.pt"
if not MORB_V2.exists():
    MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"

KL_BUDGET = 0.004
DELTA_MARGIN = 0.05
PROBE_ALPHA = 0.25

def main():
    print("🧭 [v1.5 / GEO-02] Layer-wise Jacobian Trajectory (MorbLM v0.2, L0–L5)...")
    raw = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    diag = [it for it in raw if it.get("split") == "diagnostic"]

    model, cfg, tok, _ = load_guppy(MORB_V2)
    for p in model.parameters():
        p.requires_grad_(False)
    n_layers = len(model.blocks)

    cases = []
    for it in diag:
        ids = tok.encode(format_chatml(it["prompt"])).ids[: cfg.max_seq_len]
        with torch.no_grad():
            out = model(torch.tensor([ids], dtype=torch.long))
            logits0 = (out[0][0, -1, :] if isinstance(out, tuple) else out[0, -1, :]).detach().float()
        rep = generate_reply(model, cfg, tok, it["prompt"], max_new_tokens=36)["text"]
        if _score_item(rep, it["expected"], it.get("eval_method", "contains_keyword")):
            continue
        exp_ids = tok.encode(it["expected"]).ids
        c_tid = exp_ids[0] if exp_ids else 0
        w_tid = int(logits0.argmax().item())
        rank = int((logits0 > logits0[c_tid]).sum().item()) + 1
        if 2 <= rank <= 5:
            m0 = float(logits0[w_tid].item() - logits0[c_tid].item())
            cases.append({"id": it["id"], "ids": ids, "c_tid": c_tid, "w_tid": w_tid, "m0": m0, "rank": rank, "logits0": logits0})
        if len(cases) == 5:
            break

    lines = [
        "# 🧭 Звіт v1.5 / GEO-02: Layer-wise Jacobian Trajectory (`MorbLM v0.2`, `L0–L5`)",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Датасет:** `{BENCH_FILE.name}` | **Параметри:** `α_probe = {PROBE_ALPHA}`, `δ = {DELTA_MARGIN}`, `KL_budget = {KL_BUDGET}`",
        "",
    ]

    layer_stats = {l: {"norms": [], "epreds": [], "solved_ok": 0} for l in range(n_layers)}

    for c in cases:
        lines += [
            f"## Приклад `{c['id']}` (`Rank={c['rank']}`, `m(0)={c['m0']:.4f}`)",
            "| Шар | `‖J_l‖` | `cos(u_l, u_{l-1})` | `Δm` при `α=0.25` | `E_pred` | `α*` (`KL`) | У бюджеті KL |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        prev_u = None
        for l in range(n_layers):
            cap_h = []
            def _gh(_m, _i, o):
                h = o[0] if isinstance(o, tuple) else o
                h_req = h.detach().clone().requires_grad_(True)
                cap_h.append(h_req)
                return (h_req,) + o[1:] if isinstance(o, tuple) else h_req

            hh = model.blocks[l].register_forward_hook(_gh)
            with torch.enable_grad():
                o2 = model(torch.tensor([c["ids"]], dtype=torch.long))
                l_out = o2[0][0, -1, :] if isinstance(o2, tuple) else o2[0, -1, :]
                (l_out[c["c_tid"]] - l_out[c["w_tid"]]).backward()
            hh.remove()

            g = cap_h[0].grad[0, -1, :].detach().float()
            gn = float(g.norm().item())
            u = g / (gn + 1e-12)
            cos_prev = f"{float(torch.dot(u, prev_u).item()):+.3f}" if prev_u is not None else "—"
            prev_u = u

            def eval_m_kl(alpha: float):
                hk = make_additive_local_hook(u, alpha, last_token_only=True)
                hr = model.blocks[l].register_forward_hook(hk) if hk is not None else None
                try:
                    with torch.no_grad():
                        om = model(torch.tensor([c["ids"]], dtype=torch.long))
                        lm = (om[0][0, -1, :] if isinstance(om, tuple) else om[0, -1, :]).detach().float()
                    mv = float(lm[c["w_tid"]].item() - lm[c["c_tid"]].item())
                    kv = float(F.kl_div(F.log_softmax(lm, dim=-1), F.softmax(c["logits0"], dim=-1), reduction="sum").item())
                    return mv, kv
                finally:
                    if hr is not None:
                        hr.remove()

            m_p, _ = eval_m_kl(PROBE_ALPHA)
            dm_act = c["m0"] - m_p
            e_pred = abs(dm_act - PROBE_ALPHA * gn)

            # Бінарний пошук мінімального α* (діапазон до 2.0)
            lo, hi = 0.0, 2.0
            best_a, best_kl = None, 0.0
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                mm, km = eval_m_kl(mid)
                if mm <= -DELTA_MARGIN:
                    best_a, best_kl = mid, km
                    hi = mid
                else:
                    lo = mid
            ok_b = (best_a is not None) and (best_kl <= KL_BUDGET)

            layer_stats[l]["norms"].append(gn)
            layer_stats[l]["epreds"].append(e_pred)
            if ok_b:
                layer_stats[l]["solved_ok"] += 1

            a_str = f"`{best_a:.4f}` (`{best_kl:.5f}`)" if best_a is not None else "`N/A`"
            lines.append(
                f"| `L{l}` | `{gn:.4f}` | `{cos_prev}` | `{dm_act:+.4f}` | `{e_pred:.4f}` | {a_str} | {'✅' if ok_b else '⚠️'} |"
            )
        lines.append("")

    lines += [
        "## Зведена таблиця по шарах (`MorbLM v0.2`, 5 near-miss)",
        "| Шар | Середня `‖J_l‖` | Середня `E_pred` (`α=0.25`) | Вирішено в межах `KL ≤ 0.004` |",
        "| :---: | :---: | :---: | :---: |",
    ]
    for l in range(n_layers):
        avg_n = sum(layer_stats[l]["norms"]) / len(cases)
        avg_e = sum(layer_stats[l]["epreds"]) / len(cases)
        lines.append(f"| `L{l}` | `{avg_n:.4f}` | `{avg_e:.4f}` | **{layer_stats[l]['solved_ok']}/{len(cases)}** |")

    out_p = Path.home() / "CGE-Studio" / "reports" / "v15" / "Stage2_GEO02_LayerTrajectory_Report.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out_p.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
