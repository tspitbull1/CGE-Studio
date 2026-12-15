import json
import math
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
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

LAYER_IDX = 3
DELTA_MARGIN = 0.05
EPS_CURV = 0.02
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

def collect_features(model, cfg, tok, items: list[dict]):
    rows = []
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

        m0 = float(logits0[w_tid].item() - logits0[c_tid].item())
        probs0 = F.softmax(logits0, dim=-1)
        entropy = float(-(probs0 * torch.log(probs0 + 1e-12)).sum().item())
        top2_vals = torch.topk(logits0, 2).values
        top12_gap = float(top2_vals[0].item() - top2_vals[1].item())
        k_near = int(((logits0 > (logits0[c_tid] - 0.5)) & (torch.arange(len(logits0)) != c_tid)).sum().item())
        cap_h = []
        def _gh(_m, _i, o):
            h = o[0] if isinstance(o, tuple) else o
            hr = h.detach().clone().requires_grad_(True)
            cap_h.append(hr)
            return (hr,) + o[1:] if isinstance(o, tuple) else hr
        hh = model.blocks[LAYER_IDX].register_forward_hook(_gh)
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
            hr = model.blocks[LAYER_IDX].register_forward_hook(hk) if hk is not None else None
            try:
                with torch.no_grad():
                    om = model(torch.tensor([ctx_ids], dtype=torch.long))
                    lm = (om[0][0, -1, :] if isinstance(om, tuple) else om[0, -1, :]).detach().float()
                mv = float(lm[w_tid].item() - lm[c_tid].item())
                kv = float(F.kl_div(F.log_softmax(lm, dim=-1), probs0, reduction="sum").item())
                return mv, kv
            finally:
                if hr is not None:
                    hr.remove()

        mp, klp = eval_mk(+EPS_CURV)
        mm, klm = eval_mk(-EPS_CURV)
        h_margin = (mp - 2.0 * m0 + mm) / (EPS_CURV ** 2)
        h_kl = (klp + klm) / (EPS_CURV ** 2)

        feas = [(a, *eval_mk(a)) for a in ALPHA_GRID]
        cross = [p for p in feas if p[1] <= -DELTA_MARGIN]
        a_star, _, kl_star = cross[0]
        kl_fisher = 0.5 * h_kl * ((m0 + DELTA_MARGIN) / (gn + 1e-12)) ** 2

        rows.append({
            "id": it["id"], "rank": rank, "m0": m0, "gn": gn, "h_norm": h_norm,
            "h_margin": h_margin, "h_kl": h_kl, "entropy": entropy,
            "top12_gap": top12_gap, "k_near": k_near,
            "a_star": a_star, "kl_star": kl_star, "kl_fisher": kl_fisher,
        })
    return rows

def fit_eval(train_rows, val_rows, feat_fn):
    X_tr = np.array([feat_fn(r) for r in train_rows], dtype=float)
    y_tr = np.array([math.log(r["kl_star"] + 1e-8) for r in train_rows], dtype=float)
    X_va = np.array([feat_fn(r) for r in val_rows], dtype=float)
    y_va = np.array([math.log(r["kl_star"] + 1e-8) for r in val_rows], dtype=float)
    w, _, _, _ = np.linalg.lstsq(X_tr, y_tr, rcond=None)
    p_tr, p_va = X_tr @ w, X_va @ w
    r2_tr = 1.0 - np.sum((y_tr - p_tr) ** 2) / np.sum((y_tr - np.mean(y_tr)) ** 2)
    r2_va = 1.0 - np.sum((y_va - p_va) ** 2) / np.sum((y_va - np.mean(y_va)) ** 2)
    mae_va = float(np.mean(np.abs(y_va - p_va)))
    return float(r2_tr), float(r2_va), mae_va

def main():
    raw = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    model, cfg, tok, _ = load_guppy(MORB_V2)
    for p in model.parameters():
        p.requires_grad_(False)

    tr = collect_features(model, cfg, tok, [x for x in raw if x.get("split") == "diagnostic"])
    va = collect_features(model, cfg, tok, [x for x in raw if x.get("split") == "validation"])

    y_tr = np.array([math.log(r["kl_star"] + 1e-8) for r in tr])
    y_va = np.array([math.log(r["kl_star"] + 1e-8) for r in va])
    f_tr = np.array([math.log(r["kl_fisher"] + 1e-8) for r in tr])
    f_va = np.array([math.log(r["kl_fisher"] + 1e-8) for r in va])
    r2_f_tr = 1.0 - np.sum((y_tr - f_tr) ** 2) / np.sum((y_tr - np.mean(y_tr)) ** 2)
    r2_f_va = 1.0 - np.sum((y_va - f_va) ** 2) / np.sum((y_va - np.mean(y_va)) ** 2)
    mae_f_va = float(np.mean(np.abs(y_va - f_va)))

    m1 = fit_eval(tr, va, lambda r: [1.0, math.log(r["m0"] + 1e-6), math.log(r["gn"])])
    m2 = fit_eval(tr, va, lambda r: [1.0, math.log(r["m0"] + 1e-6), math.log(r["gn"]), r["h_margin"], math.log(r["h_kl"] + 1e-8)])
    m3 = fit_eval(tr, va, lambda r: [1.0, math.log(r["m0"] + 1e-6), math.log(r["gn"]), r["h_margin"], math.log(r["h_kl"] + 1e-8), r["entropy"], r["k_near"]])

    matched = sorted([r for r in tr + va if 0.58 <= r["m0"] <= 0.66], key=lambda x: x["kl_star"])
    lines = [
        "# 📐 Звіт v1.6 / GEO-04: Curvature, Entropy & KL Cost Mapping (`MorbLM v0.2`, `L3/6`)",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Вибірка:** `Diagnostic N={len(tr)}` (train) + Frozen `Validation N={len(va)}` (test) | `ε_curv = {EPS_CURV}`",
        "",
        "## 1. Порівняння моделей пояснення вартості `log(KL*)`",
        "| Модель | Ознаки | `R²` (`Diagnostic N=22`) | `R²` (`Validation N=11`) | `MAE_log` (`Validation`) |",
        "| :--- | :--- | :---: | :---: | :---: |",
        f"| **M0 (Fisher 0-param)** | `0.5 · H_KL · ((m0+δ)/‖J‖)²` | `{r2_f_tr:.4f}` | `{r2_f_va:.4f}` | `{mae_f_va:.4f}` |",
        f"| **M1 (Margin + Grad)** | `m0, ‖J‖` | `{m1[0]:.4f}` | `{m1[1]:.4f}` | `{m1[2]:.4f}` |",
        f"| **M2 (+ Curvature)** | `m0, ‖J‖, H_margin, H_KL` | `{m2[0]:.4f}` | `{m2[1]:.4f}` | `{m2[2]:.4f}` |",
        f"| **M3 (+ Entropy/Comp)** | `m0, ‖J‖, H_margin, H_KL, H(p), K_near` | `{m3[0]:.4f}` | `{m3[1]:.4f}` | `{m3[2]:.4f}` |",
        "",
        "## 2. Розбір контрастних прикладів із майже однаковим `m(0) ≈ 0.61`",
        "| ID | `m(0)` | `‖J‖` | `H_margin` | `H_KL` (Fisher) | Entropy `H(p)` | `K_near` | Фактичний `KL*` | Прогноз `KL_Fisher` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in matched:
        lines.append(
            f"| `{r['id']}` | `{r['m0']:.4f}` | `{r['gn']:.3f}` | `{r['h_margin']:+.3f}` | `{r['h_kl']:.4f}` "
            f"| `{r['entropy']:.3f}` | `{r['k_near']}` | **`{r['kl_star']:.5f}`** | `{r['kl_fisher']:.5f}` |"
        )

    out_p = Path.home() / "CGE-Studio" / "reports" / "v16" / "Stage1_GEO04_CurvatureMapping_Report.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out_p.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
