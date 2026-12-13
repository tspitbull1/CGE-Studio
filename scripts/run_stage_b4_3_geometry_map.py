import hashlib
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
from database.v13_repo import init_v13_db, upsert_hypothesis
from models.guppy.loader import format_chatml, generate_reply, load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"
MORB_V2 = DATA_DIR / "validated_models" / "MorbLM_v0.2_LASER_win.pt"
if not MORB_V2.exists():
    MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"

NEAR_MISS_IDS = ["B2-0098", "B2-0101", "B2-0102", "B2-0109", "B2-0118"]
LAYER_IDX = 3
TARGET_KL = 0.004

def _calibrate_alpha(eval_kl_fn, direction: torch.Tensor, target_kl: float = TARGET_KL, hi_init: float = 1.8) -> tuple[float, dict]:
    lo, hi = 0.0, hi_init
    best_a, best_st = 0.0, {"mean": 0.0, "p90": 0.0, "max": 0.0}
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        st = eval_kl_fn(direction, mid)
        if abs(st["mean"] - target_kl) < abs(best_st["mean"] - target_kl):
            best_a, best_st = mid, st
        if st["mean"] < target_kl:
            lo = mid
        else:
            hi = mid
    return round(best_a, 5), best_st

def main():
    init_v13_db()
    upsert_hypothesis(
        "HYP-V13-008", "StageB4_3_GeometryMap",
        "Для частини near-miss помилок існує індивідуальний напрямок у прихованому просторі, який змінює локальну межу рішення, але напрямки різних прикладів мають низьку переносимість між завданнями.",
        "GuppyLM/MorbLM",
        "Якщо спільна компонента пояснює основну частину ефекту і cos(u_i, u_j) високі — гіпотеза спростовується на користь спільного напрямку.",
        "В роботі",
    )

    print("🗺️ [B.4.3] Запуск Local Geometry Mapping для MorbLM v0.2 (L3/6)...")
    items = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_items = [it for it in items if it.get("split") == "validation"]
    id_to_idx = {it["id"]: i for i, it in enumerate(val_items)}

    # 0. Аудит підозрілих дублікатів B2-0202 та B2-0206
    dup_info = []
    for it in items:
        if it["id"] in ("B2-0202", "B2-0206"):
            h = hashlib.sha256((it["prompt"] + "|" + it["expected"]).encode("utf-8")).hexdigest()[:12]
            dup_info.append({"id": it["id"], "split": it.get("split"), "hash": h, "prompt": it["prompt"], "expected": it["expected"]})

    model, cfg, tok, _ = load_guppy(MORB_V2)
    for p in model.parameters():
        p.requires_grad_(False)

    val_ids = [tok.encode(format_chatml(it["prompt"])).ids[: cfg.max_seq_len] for it in val_items]
    base_logits = []
    with torch.no_grad():
        for ids in val_ids:
            out = model(torch.tensor([ids], dtype=torch.long))
            base_logits.append((out[0][0, -1, :] if isinstance(out, tuple) else out[0, -1, :]).detach().float())

    # 1. Будуємо 5 індивідуальних Jacobian-векторів
    nm_indices = [id_to_idx[tid] for tid in NEAR_MISS_IDS if tid in id_to_idx]
    nm_data = []
    for idx in nm_indices:
        it = val_items[idx]
        bl = base_logits[idx]
        w_tid = int(bl.argmax().item())
        exp_ids = tok.encode(it["expected"]).ids
        c_tid = exp_ids[0] if exp_ids else 0
        margin = float(bl[w_tid].item() - bl[c_tid].item())

        cap_h = []
        def _gh(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            h_req = h.detach().clone().requires_grad_(True)
            cap_h.append(h_req)
            return (h_req,) + out[1:] if isinstance(out, tuple) else h_req

        hh = model.blocks[LAYER_IDX].register_forward_hook(_gh)
        with torch.enable_grad():
            out = model(torch.tensor([val_ids[idx]], dtype=torch.long))
            l_out = out[0][0, -1, :] if isinstance(out, tuple) else out[0, -1, :]
            (l_out[c_tid] - l_out[w_tid]).backward()
        hh.remove()
        g = cap_h[0].grad[0, -1, :].detach().float()
        u = g / (g.norm() + 1e-8)
        nm_data.append({
            "idx": idx, "id": it["id"], "item": it, "c_tid": c_tid, "w_tid": w_tid,
            "c_tok": tok.decode([c_tid]), "w_tok": tok.decode([w_tid]),
            "base_margin": round(margin, 4), "grad_norm": round(float(g.norm().item()), 4), "u": u,
        })

    # 2. Матриця 5x5 косинусної схожості
    U = torch.stack([d["u"] for d in nm_data])  # [5, D]
    cos_mat = (U @ U.T).numpy()

    # 3. Розклад на спільну (u_shared) та ортогональну індивідуальну (u_orth) компоненти
    u_shared = U.mean(dim=0)
    u_shared = u_shared / (u_shared.norm() + 1e-8)

    def eval_kl_val(dvec: torch.Tensor, alpha: float) -> dict:
        hk = make_additive_local_hook(dvec, alpha)
        hh = model.blocks[LAYER_IDX].register_forward_hook(hk) if hk is not None else None
        kls = []
        try:
            with torch.no_grad():
                for ids, bl in zip(val_ids[:25], base_logits[:25]):
                    out = model(torch.tensor([ids], dtype=torch.long))
                    lm = (out[0][0, -1, :] if isinstance(out, tuple) else out[0, -1, :]).detach().float()
                    kls.append(float(F.kl_div(F.log_softmax(lm, dim=-1), F.softmax(bl, dim=-1), reduction="sum").item()))
        finally:
            if hh is not None:
                hh.remove()
        return {"mean": float(np.mean(kls)), "p90": float(np.percentile(kls, 90)), "max": float(np.max(kls))}

    def eval_single_effect(d: dict, dvec: torch.Tensor, alpha: float) -> tuple[float, int, int, float]:
        hk = make_additive_local_hook(dvec, alpha)
        hh = model.blocks[LAYER_IDX].register_forward_hook(hk) if hk is not None else None
        try:
            with torch.no_grad():
                out = model(torch.tensor([val_ids[d["idx"]]], dtype=torch.long))
                lm = (out[0][0, -1, :] if isinstance(out, tuple) else out[0, -1, :]).detach().float()
            new_m = float(lm[d["w_tid"]].item() - lm[d["c_tid"]].item())
            new_r = int((lm > lm[d["c_tid"]]).sum().item()) + 1
            kl_self = float(F.kl_div(F.log_softmax(lm, dim=-1), F.softmax(base_logits[d["idx"]], dim=-1), reduction="sum").item())
            rep = generate_reply(model, cfg, tok, d["item"]["prompt"], max_new_tokens=36)["text"]
            fixed = int(_score_item(rep, d["item"]["expected"], d["item"].get("eval_method", "contains_keyword")))
        finally:
            if hh is not None:
                hh.remove()
        return round(new_m, 4), new_r, fixed, round(kl_self, 5)

    decomp_rows = []
    sens_rows = []
    for d in nm_data:
        proj_c = float(torch.dot(d["u"], u_shared).item())
        orth_v = d["u"] - proj_c * u_shared
        orth_norm = float(orth_v.norm().item())
        u_orth = orth_v / (orth_norm + 1e-8)

        # Тест 3 компонент при KL ≈ 0.004
        comp_res = {}
        for cname, cvec in (("full", d["u"]), ("shared", u_shared), ("orth_indiv", u_orth)):
            a, kl_st = _calibrate_alpha(eval_kl_val, cvec, TARGET_KL)
            nm_val, nr, fx, kl_s = eval_single_effect(d, cvec, a)
            comp_res[cname] = {"a": a, "dm": round(d["base_margin"] - nm_val, 4), "r": nr, "fix": fx, "kl_self": kl_s}

        decomp_rows.append({
            "id": d["id"], "proj_shared": round(proj_c, 4), "orth_frac": round(orth_norm, 4),
            "full": comp_res["full"], "shared": comp_res["shared"], "orth": comp_res["orth_indiv"],
        })

        # 4. Локальна чутливість при α ∈ {0.15, 0.30, 0.45}
        slopes = []
        for a_step in (0.15, 0.30, 0.45):
            nm_val, nr, fx, kl_s = eval_single_effect(d, d["u"], a_step)
            dm = d["base_margin"] - nm_val
            slopes.append((a_step, round(dm / a_step, 3), round(dm / (kl_s + 1e-6), 2), round(dm, 4)))
        sens_rows.append({"id": d["id"], "grad_norm": d["grad_norm"], "slopes": slopes})

    # Формування звіту
    lines = [
        "# 🗺️ Звіт Етапу B.4.3: Local Geometry Mapping (MorbLM v0.2, L3/6)",
        f"- **Дата:** {datetime.now().isoformat()}",
        "- **Примітка:** дослідження локального керування рішеннями (не загального інтелекту). `HeldOutVault` не використовувався.",
        "- **Гіпотези:** `HYP-V13-007` = `Невизначена` | `HYP-V13-008` (Instance-Specific Decision Geometry) = `В роботі`.",
        "",
        "## 1. Матриця попарної косинусної схожості 5×5 (`cos(u_i, u_j)`)",
        "| ID (токен) | " + " | ".join(f"`{d['id']}`" for d in nm_data) + " |",
        "| :--- | " + " | ".join(":---:" for _ in nm_data) + " |",
    ]
    for i, d in enumerate(nm_data):
        vals = " | ".join(f"`{cos_mat[i, j]:+.3f}`" for j in range(len(nm_data)))
        lines.append(f"| `{d['id']}` (`{d['c_tok']}`) | {vals} |")

    off_diag = [cos_mat[i, j] for i in range(len(nm_data)) for j in range(i + 1, len(nm_data))]
    lines.append(f"\n- **Середня попарна схожість (off-diagonal):** `{np.mean(off_diag):+.4f}` | **Мін / Макс:** `{np.min(off_diag):+.4f}` / `{np.max(off_diag):+.4f}`")

    lines += [
        "",
        "## 2. Розклад на Спільну (`u_shared`) vs Індивідуальну ортогональну (`u_orth`) компоненти (KL ≈ 0.004)",
        "| ID | Проекція на `u_shared` | Частка `u_orth` | Full (`ΔMargin` / Fix) | Shared (`ΔMargin` / Fix) | Orth Indiv (`ΔMargin` / Fix) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in decomp_rows:
        lines.append(
            f"| `{r['id']}` | `{r['proj_shared']:+.3f}` | `{r['orth_frac']:.3f}` "
            f"| `{r['full']['dm']:+.3f}` / **+{r['full']['fix']}** "
            f"| `{r['shared']['dm']:+.3f}` / +{r['shared']['fix']} "
            f"| `{r['orth']['dm']:+.3f}` / **+{r['orth']['fix']}** |"
        )

    lines += [
        "",
        "## 3. Локальна чутливість межі рішення (`ΔMargin / α` та `ΔMargin / KL_self`)",
        "| ID | `‖∇h‖` | α=0.15 (`Δm/α`, `Δm/KL`) | α=0.30 (`Δm/α`, `Δm/KL`) | α=0.45 (`Δm/α`, `Δm/KL`) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for s in sens_rows:
        cols = " | ".join(f"`{sl[1]}` / `{sl[2]}`" for sl in s["slopes"])
        lines.append(f"| `{s['id']}` | `{s['grad_norm']}` | {cols} |")

    lines += [
        "",
        "## 4. Аудит потенційних дублікатів (`B2-0202` vs `B2-0206`)",
    ]
    for di in dup_info:
        lines.append(f"- **`{di['id']}`** (`{di['split']}`, hash `{di['hash']}`): prompt=`{di['prompt']}` | expected=`{di['expected']}`")

    out_p = Path.home() / "CGE-Studio" / "reports" / "stage_b4" / "StageB4_3_GeometryMap_Report.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out_p.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
