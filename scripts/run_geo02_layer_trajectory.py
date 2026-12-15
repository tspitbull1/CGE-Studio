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
MORB_V2 = DATA_DIR / "validated_models" / "MorbLM_v0.2_LASER_win.pt"
if not MORB_V2.exists():
    MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"

PROBE_ALPHA = 0.20
DELTA_MARGIN = 0.05
ALPHA_GRID = [round(i * 0.025, 4) for i in range(61)]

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

def eval_split_layers(model, cfg, tok, items: list[dict]):
    n_layers = len(model.blocks)
    acc = {l: {"rel_sens": [], "persist": [], "kl_star": [], "low_risk": 0} for l in range(n_layers)}
    n_cases = 0

    for it in items:
        al = get_aligned_target(tok, it["prompt"], it["expected"], cfg.max_seq_len)
        if al is None:
            continue
        ctx_ids, c_tid = al
        with torch.no_grad():
            out = model(torch.tensor([ctx_ids], dtype=torch.long))
            logits0 = (out[0][0, -1, :] if isinstance(out, tuple) else out[0, -1, :]).detach().float()
        rep = generate_reply(model, cfg, tok, it["prompt"], max_new_tokens=36)["text"]
        if _score_item(rep, it["expected"], it.get("eval_method", "contains_keyword")):
            continue
        w_tid = int(logits0.argmax().item())
        rank = int((logits0 > logits0[c_tid]).sum().item()) + 1
        if not (2 <= rank <= 5):
            continue

        n_cases += 1
        m0 = float(logits0[w_tid].item() - logits0[c_tid].item())
        for l in range(n_layers):
            cap_h = []
            def _gh(_m, _i, o):
                h = o[0] if isinstance(o, tuple) else o
                hr = h.detach().clone().requires_grad_(True)
                cap_h.append(hr)
                return (hr,) + o[1:] if isinstance(o, tuple) else hr
            hh = model.blocks[l].register_forward_hook(_gh)
            with torch.enable_grad():
                o2 = model(torch.tensor([ctx_ids], dtype=torch.long))
                lo = o2[0][0, -1, :] if isinstance(o2, tuple) else o2[0, -1, :]
                (lo[c_tid] - lo[w_tid]).backward()
            hh.remove()

            h_norm = float(cap_h[0][0, -1, :].detach().float().norm().item())
            g = cap_h[0].grad[0, -1, :].detach().float()
            gn = float(g.norm().item())
            u = g / (gn + 1e-12)

            def eval_mk(a: float):
                hk = make_additive_local_hook(u, a, last_token_only=True)
                hr = model.blocks[l].register_forward_hook(hk) if hk is not None else None
                try:
                    with torch.no_grad():
                        om = model(torch.tensor([ctx_ids], dtype=torch.long))
                        lm = (om[0][0, -1, :] if isinstance(om, tuple) else om[0, -1, :]).detach().float()
                    mv = float(lm[w_tid].item() - lm[c_tid].item())
                    kv = float(F.kl_div(F.log_softmax(lm, dim=-1), F.softmax(logits0, dim=-1), reduction="sum").item())
                    return mv, kv
                finally:
                    if hr is not None:
                        hr.remove()

            mp, _ = eval_mk(PROBE_ALPHA)
            dm_act = m0 - mp
            persist = dm_act / (PROBE_ALPHA * gn + 1e-12)
            feas = [(a, *eval_mk(a)) for a in ALPHA_GRID]
            cross = [p for p in feas if p[1] <= -DELTA_MARGIN]
            kl_s = cross[0][2] if cross else 0.0

            acc[l]["rel_sens"].append(gn / (h_norm + 1e-12))
            acc[l]["persist"].append(persist)
            acc[l]["kl_star"].append(kl_s)
            if cross and kl_s <= 0.004:
                acc[l]["low_risk"] += 1
    return n_cases, acc

def main():
    assert BENCH_FILE.exists(), f"Missing {BENCH_FILE}"
    raw = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    model, cfg, tok, _ = load_guppy(MORB_V2)
    for p in model.parameters():
        p.requires_grad_(False)

    nd, ad = eval_split_layers(model, cfg, tok, [x for x in raw if x.get("split") == "diagnostic"])
    nv, av = eval_split_layers(model, cfg, tok, [x for x in raw if x.get("split") == "validation"])

    lines = [
        "# 🧭 Звіт v1.5.5 / GEO-02: Layer-wise Trajectory & Output Persistence (`MorbLM v0.2`, `L0–L5`)",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Вибірка:** `Diagnostic N={nd}` + Frozen `Validation N={nv}` (`benchmark_v2_clean.jsonl`)",
        "- **Метрики:** `Relative Sensitivity = ‖J_l‖ / ‖h_l‖`; `Output Effect Persistence = Δm_final / (α·‖J_l‖)` при `α = 0.20` (1.00 = зсув на шарі `l` доходить до фінальних логітів без згасання).",
        "",
        "| Шар | `Diag` RelSens | `Diag` Persistence | `Diag` Mean `KL(α*)` | `Val` Persistence | `Val` Mean `KL(α*)` | `LOW_RISK` (`Diag` / `Val`) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for l in range(len(model.blocks)):
        rs_d = sum(ad[l]["rel_sens"]) / nd
        pr_d = sum(ad[l]["persist"]) / nd
        kl_d = sum(ad[l]["kl_star"]) / nd
        pr_v = sum(av[l]["persist"]) / nv
        kl_v = sum(av[l]["kl_star"]) / nv
        lines.append(
            f"| `L{l}` | `{rs_d:.4f}` | `{pr_d:.4f}` | `{kl_d:.5f}` | `{pr_v:.4f}` | `{kl_v:.5f}` "
            f"| `{ad[l]['low_risk']}/{nd}` / `{av[l]['low_risk']}/{nv}` |"
        )

    out_p = Path.home() / "CGE-Studio" / "reports" / "v15" / "Stage2_GEO02_LayerTrajectory_Report.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out_p.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
