import hashlib
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adapters.universal_model import UniversalModelAdapter
from causal.local_intervention import make_additive_local_hook
from database.v13_repo import init_v13_db, upsert_hypothesis
from scripts.run_stage_b4_4_smollm_geometry_map import SMOLLM_POOL
from scripts.run_stage_b4_5_smollm_divpos import EXTRA_SUBTLE
from scripts.run_stage_b_cross_arch import score_ans

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
LAYER_IDX = 17  # 18/24 = 75% глибини
TARGET_KL = 0.004

def _calibrate_alpha(eval_kl_fn, direction: torch.Tensor, target_kl: float, hi_init: float) -> tuple[float, dict]:
    lo, hi = 0.0, hi_init
    best_a, best_st = 0.0, {"mean": 0.0, "p90": 0.0, "max": 0.0}
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        st = eval_kl_fn(direction, mid)
        if abs(st["mean"] - target_kl) < abs(best_st["mean"] - target_kl):
            best_a, best_st = mid, st
        if st["mean"] < target_kl:
            lo = mid
        else:
            hi = mid
    return round(best_a, 4), best_st

def main():
    init_v13_db()
    print(f"🗺️ [v1.4.2 / Етап C.2] Local Geometry Mapping на 3-й архітектурі: {MODEL_ID} (L{LAYER_IDX}/24)...")

    seen, tasks = set(), []
    for i, (p, e) in enumerate(SMOLLM_POOL + EXTRA_SUBTLE):
        h = hashlib.sha256((p + "|" + e).encode("utf-8")).hexdigest()[:12]
        if h not in seen:
            seen.add(h)
            tasks.append({"id": f"QW-{i+1:02d}", "prompt": p, "expected": e})

    adapter = UniversalModelAdapter(MODEL_ID)
    for p in adapter.model.parameters():
        p.requires_grad_(False)

    prompt_ids_list, base_logits, base_flags, act_norms = [], [], [], []
    err_candidates = []

    for idx, t in enumerate(tasks):
        p_ids = adapter.tokenizer.encode(adapter.format_prompt(t["prompt"]), add_special_tokens=False)[:128]
        prompt_ids_list.append(p_ids)
        cap = []
        hc = adapter.blocks[LAYER_IDX].register_forward_hook(lambda _m, _i, o: cap.append((o[0] if isinstance(o, tuple) else o)[0, -1, :].detach().float()))
        with torch.no_grad():
            out = adapter.model(input_ids=torch.tensor([p_ids], dtype=torch.long))
            logits0 = out.logits[0, -1, :].detach().float()
        hc.remove()
        base_logits.append(logits0)
        act_norms.append(float(cap[0].norm().item()))

        rep = adapter.generate_reply(t["prompt"], max_new_tokens=12)["text"]
        ok = int(score_ans(rep, t["expected"]))
        base_flags.append(ok)

        if not ok:
            g_ids = adapter.tokenizer.encode(rep.strip(), add_special_tokens=False)
            best_cand = None
            for variant in (t["expected"], t["expected"].capitalize()):
                t_ids = adapter.tokenizer.encode(variant, add_special_tokens=False)
                if not t_ids:
                    continue
                div_pos = 0
                for step, tid in enumerate(t_ids):
                    if step >= len(g_ids) or g_ids[step] != tid:
                        div_pos = step
                        break
                seq_ids = p_ids + t_ids[:div_pos]
                with torch.no_grad():
                    l_div = adapter.model(input_ids=torch.tensor([seq_ids], dtype=torch.long)).logits[0, -1, :].detach().float()
                w_tid = int(l_div.argmax().item())
                c_tid = t_ids[div_pos]
                if w_tid == c_tid:
                    continue
                rank = int((l_div > l_div[c_tid]).sum().item()) + 1
                margin = float(l_div[w_tid].item() - l_div[c_tid].item())
                if best_cand is None or margin < best_cand["base_margin"]:
                    best_cand = {
                        "idx": idx, "id": t["id"], "item": t, "div_pos": div_pos,
                        "seq_ids": seq_ids, "c_tid": c_tid, "w_tid": w_tid,
                        "c_tok": adapter.tokenizer.decode([c_tid]).strip(),
                        "w_tok": adapter.tokenizer.decode([w_tid]).strip(),
                        "base_rank": rank, "base_margin": round(margin, 4),
                    }
            if best_cand is not None:
                err_candidates.append(best_cand)

    corr_indices = [i for i, f in enumerate(base_flags) if f == 1]
    mean_norm = float(np.mean(act_norms))
    hi_alpha = round(0.15 * mean_norm, 2)

    err_candidates.sort(key=lambda x: (x["base_margin"], x["base_rank"]))
    nm_data = err_candidates[:5]
    print(f"  ✓ Пул: {sum(base_flags)}/{len(tasks)} | Mean L{LAYER_IDX} norm: {mean_norm:.1f} | Відібрано {len(nm_data)} помилок (margin: {[x['base_margin'] for x in nm_data]})")

    for d in nm_data:
        cap_h = []
        def _gh(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            h_req = h.detach().clone().requires_grad_(True)
            cap_h.append(h_req)
            return (h_req,) + out[1:] if isinstance(out, tuple) else h_req

        hh = adapter.blocks[LAYER_IDX].register_forward_hook(_gh)
        with torch.enable_grad():
            out = adapter.model(input_ids=torch.tensor([d["seq_ids"]], dtype=torch.long))
            l_out = out.logits[0, -1, :]
            (l_out[d["c_tid"]] - l_out[d["w_tid"]]).backward()
        hh.remove()
        g = cap_h[0].grad[0, -1, :].detach().float()
        d["grad_norm"] = round(float(g.norm().item()), 5)
        d["u"] = g / (g.norm() + 1e-8)

    U = torch.stack([d["u"] for d in nm_data])
    cos_mat = (U @ U.T).numpy()
    u_shared = U.mean(dim=0)
    u_shared = u_shared / (u_shared.norm() + 1e-8)

    def eval_kl_val(dvec: torch.Tensor, alpha: float) -> dict:
        hk = make_additive_local_hook(dvec, alpha)
        hh = adapter.blocks[LAYER_IDX].register_forward_hook(hk) if hk is not None else None
        kls = []
        try:
            with torch.no_grad():
                for i in range(min(20, len(tasks))):
                    out = adapter.model(input_ids=torch.tensor([prompt_ids_list[i]], dtype=torch.long))
                    lm = out.logits[0, -1, :].detach().float()
                    kls.append(float(F.kl_div(F.log_softmax(lm, dim=-1), F.softmax(base_logits[i], dim=-1), reduction="sum").item()))
        finally:
            if hh is not None:
                hh.remove()
        return {"mean": float(np.mean(kls)), "p90": float(np.percentile(kls, 90)), "max": float(np.max(kls))}

    def eval_single(d: dict, dvec: torch.Tensor, alpha: float, check_corr: bool = False) -> dict:
        hk = make_additive_local_hook(dvec, alpha)
        hh = adapter.blocks[LAYER_IDX].register_forward_hook(hk) if hk is not None else None
        try:
            with torch.no_grad():
                lm = adapter.model(input_ids=torch.tensor([d["seq_ids"]], dtype=torch.long)).logits[0, -1, :].detach().float()
            new_m = float(lm[d["w_tid"]].item() - lm[d["c_tid"]].item())
            new_r = int((lm > lm[d["c_tid"]]).sum().item()) + 1
            kl_self = float(F.kl_div(F.log_softmax(lm, dim=-1), F.softmax(base_logits[d["idx"]], dim=-1), reduction="sum").item())
            rep = adapter.generate_reply(d["item"]["prompt"], max_new_tokens=12)["text"]
            fixed = int(score_ans(rep, d["item"]["expected"]))
            c_deg = 0
            if check_corr:
                for ci in corr_indices[:15]:
                    if not score_ans(adapter.generate_reply(tasks[ci]["prompt"], max_new_tokens=12)["text"], tasks[ci]["expected"]):
                        c_deg += 1
        finally:
            if hh is not None:
                hh.remove()
        return {"dm": round(d["base_margin"] - new_m, 4), "r": new_r, "fix": fixed, "kl_self": round(kl_self, 5), "c_deg": c_deg}

    decomp_rows, sens_rows = [], []
    step_alphas = (round(0.01 * mean_norm, 2), round(0.02 * mean_norm, 2), round(0.03 * mean_norm, 2))

    for d in nm_data:
        proj_c = float(torch.dot(d["u"], u_shared).item())
        orth_v = d["u"] - proj_c * u_shared
        orth_norm = float(orth_v.norm().item())
        u_orth = orth_v / (orth_norm + 1e-8)

        comp_res = {}
        for cname, cvec, chk in (("full", d["u"], True), ("shared", u_shared, False), ("orth", u_orth, True)):
            a, kl_st = _calibrate_alpha(eval_kl_val, cvec, TARGET_KL, hi_init=hi_alpha)
            res = eval_single(d, cvec, a, check_corr=chk)
            comp_res[cname] = {"a": a, "kl_m": round(kl_st["mean"], 4), **res}
        decomp_rows.append({"id": d["id"], "proj": round(proj_c, 3), "orth_f": round(orth_norm, 3), **comp_res})

        slopes = []
        for a_s in step_alphas:
            res = eval_single(d, d["u"], a_s, check_corr=False)
            slopes.append((a_s, round(res["dm"] / a_s, 4), round(res["dm"] / (res["kl_self"] + 1e-6), 2)))
        sens_rows.append({"id": d["id"], "grad_norm": d["grad_norm"], "slopes": slopes})

    adapter.unload()

    off_diag = [cos_mat[i, j] for i in range(len(nm_data)) for j in range(i + 1, len(nm_data))]
    mean_off = float(np.mean(off_diag)) if off_diag else 0.0
    orth_wins = sum(1 for r in decomp_rows if r["orth"]["dm"] > r["shared"]["dm"])
    status = "Універсально підтверджена" if (abs(mean_off) < 0.30 and orth_wins >= 3) else "Кандидат на універсальність"

    upsert_hypothesis(
        "HYP-V13-008", "StageC2_Qwen25",
        "Instance-Specific Decision Geometry підтверджена на 3 архітектурах (MorbLM, SmolLM2-135M, Qwen2.5-0.5B): ортогональність локальних меж + лінійний Δm / квадратичний KL.",
        "Multi-Arch (3)",
        "Відтворення на 3-й незалежній архітектурі Qwen2.5-0.5B-Instruct.",
        status,
    )

    lines = [
        f"# 🗺️ Звіт Етапу C.2 (v1.4.2): Local Geometry Mapping (`{MODEL_ID}`, `L{LAYER_IDX}/24`)",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Пул:** `{sum(base_flags)}/{len(tasks)}` | **Середня норма `L{LAYER_IDX}`:** `{mean_norm:.1f}` | **Статус `HYP-V13-008`:** **`{status}`**",
        "",
        "## 1. Профілі 5 відібраних Near-Miss помилок",
        "| ID | DivPos | Помилковий → Правильний | Base Rank | Base Margin |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for d in nm_data:
        lines.append(f"| `{d['id']}` | {d['div_pos']} | `{d['w_tok']}` → `{d['c_tok']}` | **{d['base_rank']}** | `{d['base_margin']}` |")

    lines += [
        "",
        "## 2. Матриця попарної косинусної схожості 5×5 (`cos(u_i, u_j)`)",
        "| ID | " + " | ".join(f"`{d['id']}`" for d in nm_data) + " |",
        "| :--- | " + " | ".join(":---:" for _ in nm_data) + " |",
    ]
    for i, d in enumerate(nm_data):
        vals = " | ".join(f"`{cos_mat[i, j]:+.3f}`" for j in range(len(nm_data)))
        lines.append(f"| `{d['id']}` (`{d['c_tok']}`) | {vals} |")
    lines.append(f"\n- **Середня попарна схожість (off-diagonal):** `{mean_off:+.4f}`")

    lines += [
        "",
        "## 3. Розклад `Full` vs `Shared` vs `Orth Indiv` (`KL ≈ 0.004`, контроль на 15 правильних)",
        "| ID | `u_shared` | `u_orth` | Full (`Δm` / Fix / Degr / KL) | Shared (`Δm` / Fix) | Orth Indiv (`Δm` / Fix / Degr) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in decomp_rows:
        lines.append(
            f"| `{r['id']}` | `{r['proj']:+.3f}` | `{r['orth_f']:.3f}` "
            f"| `{r['full']['dm']:+.3f}` / **+{r['full']['fix']}** / -{r['full']['c_deg']} / `{r['full']['kl_m']}` "
            f"| `{r['shared']['dm']:+.3f}` / +{r['shared']['fix']} "
            f"| `{r['orth']['dm']:+.3f}` / **+{r['orth']['fix']}** / -{r['orth']['c_deg']} |"
        )

    lines += [
        "",
        f"## 4. Локальна чутливість (`α ∈ {step_alphas}`: `Δm/α` та `Δm/KL_self`)",
        f"| ID | `‖∇h‖` | α={step_alphas[0]} (`Δm/α`, `Δm/KL`) | α={step_alphas[1]} (`Δm/α`, `Δm/KL`) | α={step_alphas[2]} (`Δm/α`, `Δm/KL`) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for s in sens_rows:
        cols = " | ".join(f"`{sl[1]}` / `{sl[2]}`" for sl in s["slopes"])
        lines.append(f"| `{s['id']}` | `{s['grad_norm']}` | {cols} |")

    out_p = Path.home() / "CGE-Studio" / "reports" / "stage_c" / "StageC2_Qwen25_Geometry_Report.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out_p.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
