import gc
import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adapters.universal_model import UniversalModelAdapter
from benchmark.evaluator import _score_item
from causal.counterfactual import sample_random_directions
from causal.local_direction_builder import build_local_cluster_direction
from causal.local_intervention import compute_lcr, make_additive_local_hook
from database.v13_repo import DB_PATH, init_v13_db, upsert_hypothesis
from diagnostics.activation_geometry import compute_activation_metrics
from diagnostics.cluster_validation import validate_error_clusters
from diagnostics.logit_geometry import compute_multitoken_logit_geometry
from models.guppy.loader import format_chatml, generate_reply, load_guppy
from scripts.run_stage_b3_contrastive import SMOLLM_EXTRA
from scripts.run_stage_b_cross_arch import CROSS_BENCH, score_ans

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"
SCHEMA_132 = Path.home() / "CGE-Studio" / "database" / "schema_v132.sql"
MORB_V2 = DATA_DIR / "validated_models" / "MorbLM_v0.2_LASER_win.pt"
if not MORB_V2.exists():
    MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"

def init_v132_db():
    init_v13_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.executescript(SCHEMA_132.read_text(encoding="utf-8"))
        conn.commit()

def _calibrate_alpha_kl(eval_kl_fn, direction: torch.Tensor, target_kl: float = 0.002, hi_init: float = 2.0) -> tuple[float, dict]:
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

def run_arch_b4(arch_name: str, layer_idx: int, tasks: list[dict], get_act_and_logits, gen_fn, score_fn, encode_fn, block_mod, hidden_dim: int):
    all_acts, base_logits, base_flags, gen_texts = [], [], [], []
    for t in tasks:
        act, logits = get_act_and_logits(t["prompt"], None)
        rep = gen_fn(t["prompt"], None)
        ok = int(score_fn(rep, t["expected"], t.get("eval_method", "contains_keyword")))
        all_acts.append(act)
        base_logits.append(logits)
        base_flags.append(ok)
        gen_texts.append(rep)

    all_acts_np = np.stack(all_acts)
    mean_vec = all_acts_np.mean(axis=0)
    act_metrics = compute_activation_metrics(all_acts_np, mean_vec)

    err_idx = [i for i, f in enumerate(base_flags) if f == 0]
    corr_idx = [i for i, f in enumerate(base_flags) if f == 1]

    # 1. Error fingerprints (із multi-token logit geometry)
    fps = []
    for i in err_idx:
        t = tasks[i]
        p_ids = encode_fn(t["prompt"], is_prompt=True)
        t_ids = encode_fn(t["expected"], is_prompt=False)[:6]
        g_ids = encode_fn(gen_texts[i], is_prompt=False)[:6]
        lg = compute_multitoken_logit_geometry(lambda seq: get_act_and_logits(None, None, raw_ids=seq)[1], p_ids, t_ids, g_ids)
        am = act_metrics[i]
        fp = {
            "fp_id": f"FP-{arch_name}-L{layer_idx}-{t['id']}",
            "model_arch": arch_name, "layer_idx": layer_idx, "task_id": t["id"],
            "error_category": t.get("category", "general"),
            **lg, **am,
        }
        fps.append(fp)

    with sqlite3.connect(DB_PATH) as conn:
        conn.executemany(
            """INSERT OR REPLACE INTO error_fingerprints
               (fp_id, model_arch, layer_idx, task_id, error_category, div_pos, logit_margin,
                correct_token_rank, correct_token_prob, sequence_logprob, activation_norm, cosine_to_mean, local_density)
               VALUES (:fp_id, :model_arch, :layer_idx, :task_id, :error_category, :div_pos, :logit_margin,
                       :correct_token_rank, :correct_token_prob, :sequence_logprob, :activation_norm, :cosine_to_mean, :local_density)""",
            fps,
        )
        conn.commit()

    # 2. Кластеризація + стабільність + контроль
    err_acts = all_acts_np[err_idx]
    corr_acts = all_acts_np[corr_idx]
    cl = validate_error_clusters(err_acts, corr_acts, k=2)

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """INSERT OR REPLACE INTO error_clusters
               (cluster_run_id, model_arch, layer_idx, n_errors, k_clusters, err_silhouette, ctrl_silhouette, stability_ari, scenario)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (f"CL-{arch_name}-L{layer_idx}", arch_name, layer_idx, len(err_idx), cl["k"], cl["err_sil"], cl["ctrl_sil"], cl["stability"], cl["scenario"]),
        )
        conn.commit()

    # 3. B.4.1 Локальна корекція для найбільшого кластера помилок
    labels = cl["labels"]
    counts = np.bincount(labels) if len(labels) else np.array([0])
    target_cluster = int(np.argmax(counts))
    target_err_global = [err_idx[j] for j, lb in enumerate(labels) if lb == target_cluster]
    other_err_global = [err_idx[j] for j, lb in enumerate(labels) if lb != target_cluster]

    u_local = build_local_cluster_direction(all_acts_np[target_err_global], corr_acts)
    u_rand = sample_random_directions(hidden_dim, k=1, base_seed=505)[0]

    def eval_kl(direction: torch.Tensor, alpha: float) -> dict:
        hk = make_additive_local_hook(direction, alpha)
        kls = []
        for idx in range(min(20, len(tasks))):
            _, l_mod = get_act_and_logits(tasks[idx]["prompt"], hk)
            kls.append(float(F.kl_div(F.log_softmax(l_mod, dim=-1), F.softmax(base_logits[idx], dim=-1), reduction="sum").item()))
        return {"mean": float(np.mean(kls)), "p90": float(np.percentile(kls, 90)), "max": float(np.max(kls))}

    interventions = []
    for ctype, dvec in (("local_cluster", u_local), ("random_matched_kl", u_rand)):
        alpha, kl_st = _calibrate_alpha_kl(eval_kl, dvec, target_kl=0.002)
        hk = make_additive_local_hook(dvec, alpha)
        t_fix, o_fix, c_deg = 0, 0, 0
        for idx, t in enumerate(tasks):
            rep = gen_fn(t["prompt"], hk)
            ok = int(score_fn(rep, t["expected"], t.get("eval_method", "contains_keyword")))
            if idx in target_err_global and ok == 1:
                t_fix += 1
            elif idx in other_err_global and ok == 1:
                o_fix += 1
            elif idx in corr_idx and ok == 0:
                c_deg += 1
        lcr = compute_lcr(t_fix, c_deg)
        rec = {
            "int_id": f"INT-{arch_name}-L{layer_idx}-{ctype}",
            "model_arch": arch_name, "layer_idx": layer_idx, "cluster_id": target_cluster,
            "control_type": ctype, "alpha": alpha,
            "kl_mean": round(kl_st["mean"], 5), "kl_p90": round(kl_st["p90"], 5), "kl_max": round(kl_st["max"], 5),
            "target_fixed": t_fix, "other_err_fixed": o_fix, "correct_degraded": c_deg, "lcr_score": lcr,
        }
        interventions.append(rec)

    with sqlite3.connect(DB_PATH) as conn:
        conn.executemany(
            """INSERT OR REPLACE INTO local_interventions
               (int_id, model_arch, layer_idx, cluster_id, control_type, alpha, kl_mean, kl_p90, kl_max,
                target_fixed, other_err_fixed, correct_degraded, lcr_score)
               VALUES (:int_id, :model_arch, :layer_idx, :cluster_id, :control_type, :alpha, :kl_mean, :kl_p90, :kl_max,
                       :target_fixed, :other_err_fixed, :correct_degraded, :lcr_score)""",
            interventions,
        )
        conn.commit()

    return {"arch": arch_name, "layer": layer_idx, "n_tasks": len(tasks), "n_err": len(err_idx), "n_target_cl": len(target_err_global), "cl": cl, "fps": fps, "interventions": interventions}

def main():
    init_v132_db()

    # --- 1. MorbLM v0.2 (L3/6, 60 validation) ---
    print("🔬 [1/2] B.4 + B.4.1 на MorbLM_v0.2 (L3/6, 60 validation)...")
    items = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    morb_tasks = [it for it in items if it.get("split") == "validation"]
    m_mod, m_cfg, m_tok, _ = load_guppy(MORB_V2)

    def m_enc(text: str, is_prompt: bool):
        s = format_chatml(text) if is_prompt else text
        return m_tok.encode(s).ids[: m_cfg.max_seq_len]

    def m_get(prompt, hk, raw_ids=None):
        ids = raw_ids if raw_ids is not None else m_enc(prompt, True)
        cap = []
        hh = m_mod.blocks[3].register_forward_hook(hk) if hk is not None else None
        hc = m_mod.blocks[3].register_forward_hook(lambda _m, _i, o: cap.append((o[0] if isinstance(o, tuple) else o)[0, -1, :].detach().cpu().float().numpy()))
        try:
            with torch.no_grad():
                out = m_mod(torch.tensor([ids], dtype=torch.long))
                logits = out[0][0, -1, :].detach().float() if isinstance(out, tuple) else out[0, -1, :].detach().float()
        finally:
            hc.remove()
            if hh is not None:
                hh.remove()
        return cap[0], logits

    def m_gen(prompt, hk):
        hh = m_mod.blocks[3].register_forward_hook(hk) if hk is not None else None
        try:
            return generate_reply(m_mod, m_cfg, m_tok, prompt, max_new_tokens=36)["text"]
        finally:
            if hh is not None:
                hh.remove()

    res_morb = run_arch_b4("MorbLM_v0.2", 3, morb_tasks, m_get, m_gen, _score_item, m_enc, m_mod.blocks[3], m_cfg.d_model)
    del m_mod
    gc.collect()

    # --- 2. SmolLM2-135M (L21/30, 40 завдань) ---
    print("🔬 [2/2] B.4 + B.4.1 на SmolLM2-135M (L21/30, 40 завдань)...")
    smol_tasks = [{"id": f"CB-{i+1:02d}", "prompt": p, "expected": e, "category": "cross_bench"} for i, (p, e) in enumerate(CROSS_BENCH + SMOLLM_EXTRA)]
    adapter = UniversalModelAdapter("HuggingFaceTB/SmolLM2-135M-Instruct")

    def s_enc(text: str, is_prompt: bool):
        s = adapter.format_prompt(text) if is_prompt else text
        return adapter.tokenizer.encode(s, add_special_tokens=False)[:128]

    def s_get(prompt, hk, raw_ids=None):
        ids = raw_ids if raw_ids is not None else s_enc(prompt, True)
        inp = {"input_ids": torch.tensor([ids], dtype=torch.long)}
        cap = []
        hh = adapter.blocks[21].register_forward_hook(hk) if hk is not None else None
        hc = adapter.blocks[21].register_forward_hook(lambda _m, _i, o: cap.append((o[0] if isinstance(o, tuple) else o)[0, -1, :].detach().cpu().float().numpy()))
        try:
            with torch.no_grad():
                out = adapter.model(**inp)
                logits = out.logits[0, -1, :].detach().float()
        finally:
            hc.remove()
            if hh is not None:
                hh.remove()
        return cap[0], logits

    def s_gen(prompt, hk):
        hh = adapter.blocks[21].register_forward_hook(hk) if hk is not None else None
        try:
            return adapter.generate_reply(prompt, max_new_tokens=16)["text"]
        finally:
            if hh is not None:
                hh.remove()

    res_smol = run_arch_b4("SmolLM2-135M", 21, smol_tasks, s_get, s_gen, lambda r, e, _m: score_ans(r, e), s_enc, adapter.blocks[21], adapter.profile["hidden_size"])
    adapter.unload()

    # --- Формування звіту ---
    lines = [
        "# 🔬 Звіт Етапу B.4 + B.4.1: Local Error Geometry (CGE Studio v1.3.2)",
        f"- **Дата:** {datetime.now().isoformat()}",
        "- **HeldOutVault:** не використовувався.",
        "",
        "## 1. Кластеризація помилок (Стабільність + Контроль на правильних)",
        "| Архітектура | Шар | Помилок | Err Silhouette | Ctrl Silhouette | Стабільність (4 seeds) | Сценарій |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in (res_morb, res_smol):
        cl = r["cl"]
        lines.append(f"| `{r['arch']}` | `L{r['layer']}` | {r['n_err']}/{r['n_tasks']} | `{cl['err_sil']}` | `{cl['ctrl_sil']}` | `{cl['stability']}` | **{cl['scenario']}** |")

    lines += [
        "",
        "## 2. B.4.1 Локальна корекція (h' = h + α·u_local, цільовий KL ≈ 0.002)",
        "| Архітектура | Тип | Кластер (N) | α | KL mean / p90 / max | Target Fix | Other Fix | Corr Degr | LCR |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in (res_morb, res_smol):
        for iv in r["interventions"]:
            lines.append(
                f"| `{r['arch']}` | `{iv['control_type']}` | {r['n_target_cl']} | `{iv['alpha']}` "
                f"| `{iv['kl_mean']}` / `{iv['kl_p90']}` / `{iv['kl_max']}` "
                f"| **+{iv['target_fixed']}** | +{iv['other_err_fixed']} | -{iv['correct_degraded']} | **{iv['lcr_score']}** |"
            )

    for r in (res_morb, res_smol):
        lines += [
            "",
            f"## 3. Топ-5 найближчих Error Fingerprints (`{r['arch']}`)",
            "| Task | DivPos | Rank | Margin | Prob | SeqLogP | Norm | CosMean | Density |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for fp in sorted(r["fps"], key=lambda x: x["correct_token_rank"])[:5]:
            lines.append(
                f"| `{fp['task_id']}` | {fp['div_pos']} | **{fp['correct_token_rank']}** | `{fp['logit_margin']}` "
                f"| `{fp['correct_token_prob']}` | `{fp['sequence_logprob']}` | `{fp['activation_norm']}` | `{fp['cosine_to_mean']}` | `{fp['local_density']}` |"
            )

    out_p = Path.home() / "CGE-Studio" / "reports" / "stage_b4" / "StageB4_v132_Report.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out_p.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
