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
from scripts.run_stage_b_cross_arch import score_ans

LAYER_IDX = 21
TARGET_KL = 0.004

# 60 коротких різноманітних завдань для пошуку реальних near-miss (Rank 2..5) у SmolLM2-135M
SMOLLM_POOL = [
    ("What is 17 + 26? Answer with the number only.", "43"),
    ("What is 48 - 19? Answer with the number only.", "29"),
    ("What is 7 * 8? Answer with the number only.", "56"),
    ("What is 9 * 7? Answer with the number only.", "63"),
    ("What is 84 / 7? Answer with the number only.", "12"),
    ("What is 13 * 4? Answer with the number only.", "52"),
    ("What is 100 - 37? Answer with the number only.", "63"),
    ("What is 25 + 38? Answer with the number only.", "63"),
    ("What is 11 * 12? Answer with the number only.", "132"),
    ("What is 144 / 12? Answer with the number only.", "12"),
    ("What is the capital of Australia? Answer in one word.", "canberra"),
    ("What is the capital of Canada? Answer in one word.", "ottawa"),
    ("What is the capital of Brazil? Answer in one word.", "brasilia"),
    ("What is the capital of Turkey? Answer in one word.", "ankara"),
    ("What is the capital of Switzerland? Answer in one word.", "bern"),
    ("What is the capital of Poland? Answer in one word.", "warsaw"),
    ("What is the capital of Norway? Answer in one word.", "oslo"),
    ("What is the capital of Portugal? Answer in one word.", "lisbon"),
    ("What is the capital of Egypt? Answer in one word.", "cairo"),
    ("What is the capital of Austria? Answer in one word.", "vienna"),
    ("What is the chemical symbol for Gold? Answer in one word.", "au"),
    ("What is the chemical symbol for Silver? Answer in one word.", "ag"),
    ("What is the chemical symbol for Iron? Answer in one word.", "fe"),
    ("What is the chemical symbol for Sodium? Answer in one word.", "na"),
    ("What is the chemical symbol for Potassium? Answer in one word.", "k"),
    ("What is the chemical symbol for Copper? Answer in one word.", "cu"),
    ("What is the chemical symbol for Lead? Answer in one word.", "pb"),
    ("What is the chemical symbol for Mercury? Answer in one word.", "hg"),
    ("Which planet is 4th from the Sun? Answer in one word.", "mars"),
    ("Which planet is 6th from the Sun? Answer in one word.", "saturn"),
    ("Which planet is 7th from the Sun? Answer in one word.", "uranus"),
    ("Which planet is 8th from the Sun? Answer in one word.", "neptune"),
    ("What is the largest ocean on Earth? Answer in one word.", "pacific"),
    ("What is the smallest continent? Answer in one word.", "australia"),
    ("What is the longest river in Africa? Answer in one word.", "nile"),
    ("What is the hardest natural mineral? Answer in one word.", "diamond"),
    ("How many legs does a spider have? Answer with the number.", "8"),
    ("How many planets are in the Solar System? Answer with the number.", "8"),
    ("How many sides does a hexagon have? Answer with the number.", "6"),
    ("How many sides does an octagon have? Answer with the number.", "8"),
    ("How many minutes are in 2 hours? Answer with the number.", "120"),
    ("How many days are in a leap year? Answer with the number.", "366"),
    ("What is the opposite of 'ancient'? Answer in one word.", "modern"),
    ("What is the opposite of 'expand'? Answer in one word.", "contract"),
    ("What is the opposite of 'scarce'? Answer in one word.", "abundant"),
    ("What is the opposite of 'opaque'? Answer in one word.", "transparent"),
    ("What is the opposite of 'shallow'? Answer in one word.", "deep"),
    ("What is the opposite of 'bitter'? Answer in one word.", "sweet"),
    ("What is the square root of 81? Answer with the number.", "9"),
    ("What is the square root of 121? Answer with the number.", "11"),
    ("What is 2 to the power of 5? Answer with the number.", "32"),
    ("What is 3 to the power of 3? Answer with the number.", "27"),
    ("Which gas do plants absorb from the air? Answer in one word.", "carbon"),
    ("What is the boiling point of water in Celsius? Answer with the number.", "100"),
    ("What is the freezing point of water in Celsius? Answer with the number.", "0"),
    ("Who wrote 'Hamlet'? Answer with the last name only.", "shakespeare"),
    ("Who painted the Mona Lisa? Answer with the last name only.", "vinci"),
    ("Which organ pumps blood in the human body? Answer in one word.", "heart"),
    ("What is the currency of Japan? Answer in one word.", "yen"),
    ("What is the currency of the UK? Answer in one word.", "pound"),
]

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
    print("🗺️ [B.4.4] Запуск Local Geometry Mapping для SmolLM2-135M-Instruct (L21/30)...")

    # Дедуплікація пулу за SHA-256
    seen, tasks = set(), []
    for i, (p, e) in enumerate(SMOLLM_POOL):
        h = hashlib.sha256((p + "|" + e).encode("utf-8")).hexdigest()[:12]
        if h not in seen:
            seen.add(h)
            tasks.append({"id": f"SM-{i+1:02d}", "prompt": p, "expected": e, "hash": h})

    adapter = UniversalModelAdapter("HuggingFaceTB/SmolLM2-135M-Instruct")
    for p in adapter.model.parameters():
        p.requires_grad_(False)

    # 1. Базовий прогін + пошук near-miss
    inps, base_logits, base_flags, act_norms = [], [], [], []
    err_candidates = []
    for idx, t in enumerate(tasks):
        inp = adapter.tokenizer(adapter.format_prompt(t["prompt"]), return_tensors="pt", truncation=True, max_length=128)
        inps.append(inp)
        cap = []
        hc = adapter.blocks[LAYER_IDX].register_forward_hook(lambda _m, _i, o: cap.append((o[0] if isinstance(o, tuple) else o)[0, -1, :].detach().float()))
        with torch.no_grad():
            out = adapter.model(**inp)
            logits = out.logits[0, -1, :].detach().float()
        hc.remove()
        base_logits.append(logits)
        act_norms.append(float(cap[0].norm().item()))

        rep = adapter.generate_reply(t["prompt"], max_new_tokens=12)["text"]
        ok = int(score_ans(rep, t["expected"]))
        base_flags.append(ok)

        if not ok:
            w_tid = int(logits.argmax().item())
            cands = []
            for v in (t["expected"], t["expected"].capitalize(), f" {t['expected']}", f" {t['expected'].capitalize()}"):
                tids = adapter.tokenizer.encode(v, add_special_tokens=False)
                if tids:
                    cands.append(tids[0])
            best_r, best_tid, best_m = 999999, cands[0] if cands else 0, 999.0
            for cid in set(cands):
                r = int((logits > logits[cid]).sum().item()) + 1
                m = float(logits[w_tid].item() - logits[cid].item())
                if r < best_r:
                    best_r, best_tid, best_m = r, cid, m
            err_candidates.append({
                "idx": idx, "id": t["id"], "item": t, "c_tid": best_tid, "w_tid": w_tid,
                "c_tok": adapter.tokenizer.decode([best_tid]).strip(),
                "w_tok": adapter.tokenizer.decode([w_tid]).strip(),
                "base_rank": best_r, "base_margin": round(best_m, 4),
            })

    corr_indices = [i for i, f in enumerate(base_flags) if f == 1]
    mean_act_norm = float(np.mean(act_norms))
    hi_alpha = round(0.15 * mean_act_norm, 2)  # Масштабуємо верхню межу пропорційно нормі (~38)

    # Відбираємо топ-5 найближчих помилок за рангом
    err_candidates.sort(key=lambda x: (x["base_rank"], x["base_margin"]))
    nm_data = err_candidates[:5]
    print(f"  ✓ Базова точність: {sum(base_flags)}/{len(tasks)} | Mean L21 norm: {mean_act_norm:.1f} | Відібрано 5 найближчих помилок (ранги: {[x['base_rank'] for x in nm_data]})")

    # 2. Будуємо 5 індивідуальних Jacobian-векторів у L21
    for d in nm_data:
        cap_h = []
        def _gh(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            h_req = h.detach().clone().requires_grad_(True)
            cap_h.append(h_req)
            return (h_req,) + out[1:] if isinstance(out, tuple) else h_req

        hh = adapter.blocks[LAYER_IDX].register_forward_hook(_gh)
        with torch.enable_grad():
            out = adapter.model(**inps[d["idx"]])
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

    eval_kl_indices = list(range(min(20, len(tasks))))

    def eval_kl_val(dvec: torch.Tensor, alpha: float) -> dict:
        hk = make_additive_local_hook(dvec, alpha)
        hh = adapter.blocks[LAYER_IDX].register_forward_hook(hk) if hk is not None else None
        kls = []
        try:
            with torch.no_grad():
                for i in eval_kl_indices:
                    out = adapter.model(**inps[i])
                    lm = out.logits[0, -1, :].detach().float()
                    kls.append(float(F.kl_div(F.log_softmax(lm, dim=-1), F.softmax(base_logits[i], dim=-1), reduction="sum").item()))
        finally:
            if hh is not None:
                hh.remove()
        return {"mean": float(np.mean(kls)), "p90": float(np.percentile(kls, 90)), "max": float(np.max(kls))}

    def eval_single_effect(d: dict, dvec: torch.Tensor, alpha: float, check_corr: bool = False) -> dict:
        hk = make_additive_local_hook(dvec, alpha)
        hh = adapter.blocks[LAYER_IDX].register_forward_hook(hk) if hk is not None else None
        try:
            with torch.no_grad():
                out = adapter.model(**inps[d["idx"]])
                lm = out.logits[0, -1, :].detach().float()
            new_m = float(lm[d["w_tid"]].item() - lm[d["c_tid"]].item())
            new_r = int((lm > lm[d["c_tid"]]).sum().item()) + 1
            kl_self = float(F.kl_div(F.log_softmax(lm, dim=-1), F.softmax(base_logits[d["idx"]], dim=-1), reduction="sum").item())
            rep = adapter.generate_reply(d["item"]["prompt"], max_new_tokens=12)["text"]
            fixed = int(score_ans(rep, d["item"]["expected"]))
            c_deg = 0
            if check_corr:
                for ci in corr_indices[:15]:
                    r_c = adapter.generate_reply(tasks[ci]["prompt"], max_new_tokens=12)["text"]
                    if not score_ans(r_c, tasks[ci]["expected"]):
                        c_deg += 1
        finally:
            if hh is not None:
                hh.remove()
        return {"dm": round(d["base_margin"] - new_m, 4), "r": new_r, "fix": fixed, "kl_self": round(kl_self, 5), "c_deg": c_deg}

    # 3. Розклад Full / Shared / Orth Indiv + лінійність
    decomp_rows, sens_rows = [], []
    step_alphas = (round(0.01 * mean_act_norm, 2), round(0.02 * mean_act_norm, 2), round(0.03 * mean_act_norm, 2))

    for d in nm_data:
        proj_c = float(torch.dot(d["u"], u_shared).item())
        orth_v = d["u"] - proj_c * u_shared
        orth_norm = float(orth_v.norm().item())
        u_orth = orth_v / (orth_norm + 1e-8)

        comp_res = {}
        for cname, cvec, chk in (("full", d["u"], True), ("shared", u_shared, False), ("orth", u_orth, True)):
            a, kl_st = _calibrate_alpha(eval_kl_val, cvec, TARGET_KL, hi_init=hi_alpha)
            res = eval_single_effect(d, cvec, a, check_corr=chk)
            comp_res[cname] = {"a": a, "kl_m": round(kl_st["mean"], 4), **res}

        decomp_rows.append({"id": d["id"], "proj": round(proj_c, 3), "orth_f": round(orth_norm, 3), **comp_res})

        slopes = []
        for a_s in step_alphas:
            res = eval_single_effect(d, d["u"], a_s, check_corr=False)
            slopes.append((a_s, round(res["dm"] / a_s, 4), round(res["dm"] / (res["kl_self"] + 1e-6), 2)))
        sens_rows.append({"id": d["id"], "grad_norm": d["grad_norm"], "slopes": slopes})

    adapter.unload()

    off_diag = [cos_mat[i, j] for i in range(len(nm_data)) for j in range(i + 1, len(nm_data))]
    mean_off = float(np.mean(off_diag))
    orth_wins = sum(1 for r in decomp_rows if r["orth"]["dm"] > r["shared"]["dm"])
    status = "Кандидат на універсальність" if (abs(mean_off) < 0.25 and orth_wins >= 4) else "Невизначена"
    upsert_hypothesis(
        "HYP-V13-008", "StageB4_4_SmolLM2",
        "Instance-Specific Decision Geometry: локальні Jacobian-межі ортогональні між різними конфліктами, ефект дає u_orth, ΔMargin росте лінійно при квадратичному KL (MorbLM + SmolLM2).",
        "Multi-Arch",
        "Відтворення ортогональності та домінування u_orth на SmolLM2-135M.",
        status,
    )

    lines = [
        "# 🗺️ Звіт Етапу B.4.4: Local Geometry Mapping (SmolLM2-135M-Instruct, L21/30)",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Базова точність пулу:** `{sum(base_flags)}/{len(tasks)}` | **Середня норма активацій L21:** `{mean_act_norm:.1f}` | **Статус `HYP-V13-008`:** **`{status}`**",
        "",
        "## 1. Профілі 5 відібраних Near-Miss помилок (`SmolLM2-135M`)",
        "| ID | Помилковий токен | Правильний токен | Base Rank | Base Margin |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for d in nm_data:
        lines.append(f"| `{d['id']}` | `{d['w_tok']}` | `{d['c_tok']}` | **{d['base_rank']}** | `{d['base_margin']}` |")

    lines += [
        "",
        "## 2. Матриця попарної косинусної схожості 5×5 (`cos(u_i, u_j)`)",
        "| ID | " + " | ".join(f"`{d['id']}`" for d in nm_data) + " |",
        "| :--- | " + " | ".join(":---:" for _ in nm_data) + " |",
    ]
    for i, d in enumerate(nm_data):
        vals = " | ".join(f"`{cos_mat[i, j]:+.3f}`" for j in range(len(nm_data)))
        lines.append(f"| `{d['id']}` (`{d['c_tok']}`) | {vals} |")
    lines.append(f"\n- **Середня попарна схожість (off-diagonal):** `{mean_off:+.4f}` | **Мін / Макс:** `{np.min(off_diag):+.4f}` / `{np.max(off_diag):+.4f}`")

    lines += [
        "",
        "## 3. Розклад `Full` vs `Shared` vs `Orth Indiv` (`KL ≈ 0.004`, контроль на 15 правильних)",
        "| ID | Проекція `u_shared` | Частка `u_orth` | Full (`Δm` / Fix / Degr / KL) | Shared (`Δm` / Fix) | Orth Indiv (`Δm` / Fix / Degr) |",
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

    out_p = Path.home() / "CGE-Studio" / "reports" / "stage_b4" / "StageB4_4_SmolLM2_GeometryMap_Report.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out_p.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
