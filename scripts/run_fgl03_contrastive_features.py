#!/usr/bin/env python3
"""
FGL-03: Contrastive Feature Discovery on Frozen SAE (FGL-01) & Transcoder (FGL-02) Dictionaries.
Searches for sparse functional features separating 4 balanced contrastive families on GuppyLM_baseline:
  1) value_vs_abstain
  2) conflict_vs_corroborated
  3) temporal_latest_vs_stale
  4) fact_swap_symmetric (equal-length)
Across 3 locked seeds [42, 137, 2026], strictly fitting feature selection & signs on train (60%)
and evaluating on disjoint eval (40%) against:
  - token_length_control (guards against ASG-05 surface artifacts)
  - permuted_labels null (40 permutations/seed -> N=120 total, Holm-Bonferroni FWER <= 0.05)
  - random_alive_feature null (40 draws/seed -> N=120 total)
Saves the discovered feature registry for causal verification in FGL-04 and FGL-05.
Model weights remain frozen and HeldOutVault stays sealed.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy
import fgl_protocol as fp
import run_fgl00_setup as fgl00
import run_fgl01_sae_guppylm as fgl01
import run_fgl02_transcoder_guppylm as fgl02

FAMILIES = [
    "value_vs_abstain",
    "conflict_vs_corroborated",
    "temporal_latest_vs_stale",
    "fact_swap_symmetric",
]
PERMS_PER_SEED = 40  # 3 seeds * 40 = 120 null draws -> min Holm-Bonferroni adj p = 4/121 = 0.0331 <= 0.05


def binary_auroc(y_true: torch.Tensor, scores: torch.Tensor) -> float:
    """Exact rank-based binary AUROC with tie handling (returns 0.5 on constant scores)."""
    y = y_true.long().tolist()
    s = scores.float().tolist()
    pos = [si for yi, si in zip(y, s) if yi == 1]
    neg = [si for yi, si in zip(y, s) if yi == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def vectorized_signed_t_scores(z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Fast Welch-like signed separation score per feature column on train split."""
    m1 = y == 1
    m0 = y == 0
    z1, z0 = z[m1], z[m0]
    mu1, mu0 = z1.mean(dim=0), z0.mean(dim=0)
    v1, v0 = z1.var(dim=0, unbiased=False), z0.var(dim=0, unbiased=False)
    denom = torch.sqrt(v1 + v0 + 1e-8)
    # Zero out features that never fire on train
    alive = (z > 0).any(dim=0)
    t = (mu1 - mu0) / denom
    return torch.where(alive, t, torch.zeros_like(t))


def fit_top5_ridge_probe(z_tr: torch.Tensor, y_tr: torch.Tensor, z_ev: torch.Tensor, feat_ids: list[int]) -> torch.Tensor:
    x_tr = z_tr[:, feat_ids]
    x_ev = z_ev[:, feat_ids]
    mu = x_tr.mean(dim=0, keepdim=True)
    sd = x_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    xt = torch.cat([(x_tr - mu) / sd, torch.ones(x_tr.shape[0], 1)], dim=1)
    xe = torch.cat([(x_ev - mu) / sd, torch.ones(x_ev.shape[0], 1)], dim=1)
    y_bin = y_tr.float() * 2.0 - 1.0
    eye = torch.eye(xt.shape[1])
    eye[-1, -1] = 0.0
    w = torch.linalg.solve(xt.T @ xt + 2.0 * eye, xt.T @ y_bin)
    return xe @ w


def extract_last_token_mlp_inputs(guppy_ckpt: Path, dev_rows: list[dict], lmap: dict[str, int]) -> dict[str, torch.Tensor]:
    """Read-only extraction of last-token MLP inputs for the 480 dev prompts (takes ~3s on CPU)."""
    mdl, cfg, tok, _ = load_guppy(guppy_ckpt)
    mdl.eval()
    _, mlps = fgl00.find_transformer_blocks_and_mlp(mdl)

    cap: dict[str, torch.Tensor] = {}
    handles = []

    def make_hook(ln: str):
        def _h(_m, inp, _o):
            cap[ln] = inp[0][0, -1].detach().float()
            return None
        return _h

    for ln in ("mid", "late"):
        handles.append(mlps[lmap[ln]].register_forward_hook(make_hook(ln)))

    out = {"mid": [], "late": []}
    try:
        with torch.no_grad():
            for r in dev_rows:
                ids = tok.encode(format_chatml(r["text"])).ids[-cfg.max_seq_len:]
                _ = mdl(torch.tensor([ids], dtype=torch.long))
                for ln in ("mid", "late"):
                    out[ln].append(cap[ln])
    finally:
        for h in handles:
            h.remove()
    return {ln: torch.stack(v, dim=0) for ln, v in out.items()}


def load_sparse_codes(cache: dict, mlp_in_dev: dict[str, torch.Tensor]) -> dict[str, dict]:
    """Encodes all 480 dev last-token states through frozen FGL-01 SAEs & FGL-02 Transcoders."""
    lmap = cache["layer_map"]
    dicts: dict[str, dict] = {}

    for lname in ("mid", "late"):
        lidx = lmap[lname]
        # 1) Best TopK SAE (k=32) from FGL-01
        sae_p = fp.FGL_CACHE_DIR / f"sae_guppylm_{lname}_L{lidx}_k32.pt"
        ck = torch.load(sae_p, map_location="cpu", weights_only=False)
        sae = fgl01.TopKSAE(ck["d_in"], ck["d_dict"], ck["k"], torch.zeros(ck["d_in"]))
        sae.load_state_dict(ck["state_dict"])
        sae.eval()
        with torch.no_grad():
            z_sae, _ = sae.encode(cache["dev_last_token_res"][lname].float())
        dicts[f"SAE_{lname}_L{lidx}"] = {
            "kind": "sae",
            "layer_name": lname,
            "layer_idx": lidx,
            "ckpt_path": str(sae_p),
            "z": z_sae,
        }

        # 2) Best TopK MLP Transcoder (k=32) from FGL-02
        tc_p = fp.FGL_CACHE_DIR / f"transcoder_guppylm_{lname}_L{lidx}_k32.pt"
        tck = torch.load(tc_p, map_location="cpu", weights_only=False)
        tc = fgl02.TopKTranscoder(tck["d_in"], tck["d_dict"], tck["d_out"], tck["k"], torch.zeros(tck["d_in"]), torch.zeros(tck["d_out"]))
        tc.load_state_dict(tck["state_dict"])
        tc.eval()
        with torch.no_grad():
            z_tc, _ = tc.encode(mlp_in_dev[lname].float())
        dicts[f"TC_{lname}_L{lidx}"] = {
            "kind": "transcoder",
            "layer_name": lname,
            "layer_idx": lidx,
            "ckpt_path": str(tc_p),
            "z": z_tc,
        }

    return dicts


def stratified_split_indices(labels: torch.Tensor, seed: int, train_frac: float = 0.60) -> tuple[list[int], list[int]]:
    rng = random.Random(seed * 97 + 13)
    pos = [i for i, v in enumerate(labels.tolist()) if v == 1]
    neg = [i for i, v in enumerate(labels.tolist()) if v == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    np_tr = int(len(pos) * train_frac)
    nn_tr = int(len(neg) * train_frac)
    tr = pos[:np_tr] + neg[:nn_tr]
    ev = pos[np_tr:] + neg[nn_tr:]
    rng.shuffle(tr)
    rng.shuffle(ev)
    return tr, ev


def evaluate_family_on_dict(
    z_fam: torch.Tensor,
    y_fam: torch.Tensor,
    len_fam: torch.Tensor,
    seeds: list[int],
    min_auroc: float,
) -> dict:
    top1_eval_aucs = []
    top5_eval_aucs = []
    len_eval_aucs = []
    null_perm_aucs = []
    null_rand_aucs = []
    per_seed = {}
    seed_pass_flags = []
    feature_vote_scores: dict[int, list[tuple[float, float]]] = {}  # fid -> [(eval_auc, sign)]

    for s in seeds:
        tr_idx, ev_idx = stratified_split_indices(y_fam, seed=s, train_frac=0.60)
        z_tr, y_tr, l_tr = z_fam[tr_idx], y_fam[tr_idx], len_fam[tr_idx]
        z_ev, y_ev, l_ev = z_fam[ev_idx], y_fam[ev_idx], len_fam[ev_idx]

        # 1) Token length control (sign locked on train)
        l_dir = 1.0 if float(l_tr[y_tr == 1].mean()) >= float(l_tr[y_tr == 0].mean()) else -1.0
        auc_len = binary_auroc(y_ev, l_dir * l_ev)
        len_eval_aucs.append(auc_len)

        # 2) Train-only feature ranking
        t_tr = vectorized_signed_t_scores(z_tr, y_tr)
        abs_t = t_tr.abs()
        top_vals, top_ids = torch.topk(abs_t, k=min(10, z_tr.shape[1]))
        top1_id = int(top_ids[0].item())
        top1_sign = 1.0 if float(t_tr[top1_id].item()) >= 0.0 else -1.0

        auc_top1 = binary_auroc(y_ev, top1_sign * z_ev[:, top1_id])
        top1_eval_aucs.append(auc_top1)

        # Record top-10 candidate votes for downstream causal registry (FGL-04/05)
        for fid_t in top_ids[:10]:
            fid = int(fid_t.item())
            sgn = 1.0 if float(t_tr[fid].item()) >= 0.0 else -1.0
            ev_a = binary_auroc(y_ev, sgn * z_ev[:, fid])
            feature_vote_scores.setdefault(fid, []).append((ev_a, sgn))

        # 3) Top-5 sparse probe (fitted strictly on train)
        top5_ids = [int(i.item()) for i in top_ids[:5]]
        probe_scores = fit_top5_ridge_probe(z_tr, y_tr, z_ev, top5_ids)
        auc_top5 = binary_auroc(y_ev, probe_scores)
        top5_eval_aucs.append(auc_top5)

        # 4) Permuted-label null (40 independent permutations on train -> 120 across 3 seeds)
        gen = torch.Generator().manual_seed(s * 1009 + 7)
        seed_perm_aucs = []
        for _ in range(PERMS_PER_SEED):
            y_perm = y_tr[torch.randperm(y_tr.shape[0], generator=gen)]
            tp = vectorized_signed_t_scores(z_tr, y_perm)
            pfid = int(tp.abs().argmax().item())
            psgn = 1.0 if float(tp[pfid].item()) >= 0.0 else -1.0
            pa = binary_auroc(y_ev, psgn * z_ev[:, pfid])
            seed_perm_aucs.append(pa)
            null_perm_aucs.append(pa)

        # 5) Random alive feature control (40 draws/seed -> 120 across 3 seeds)
        alive_ids = torch.where((z_tr > 0).any(dim=0))[0]
        if len(alive_ids) == 0:
            alive_ids = torch.arange(z_tr.shape[1])
        seed_rand_aucs = []
        for _ in range(PERMS_PER_SEED):
            ridx = int(alive_ids[int(torch.randint(0, len(alive_ids), (1,), generator=gen).item())].item())
            rsgn = 1.0 if float(t_tr[ridx].item()) >= 0.0 else -1.0
            ra = binary_auroc(y_ev, rsgn * z_ev[:, ridx])
            seed_rand_aucs.append(ra)
            null_rand_aucs.append(ra)

        passed_seed = (
            auc_top1 >= min_auroc
            and auc_top1 > auc_len + 0.05
            and auc_top1 > fp.percentile(seed_perm_aucs, 0.95)
        )
        seed_pass_flags.append(passed_seed)

        per_seed[str(s)] = {
            "top1_feature_id": top1_id,
            "top1_sign": int(top1_sign),
            "top1_eval_auroc": round(auc_top1, 4),
            "top5_probe_eval_auroc": round(auc_top5, 4),
            "token_length_eval_auroc": round(auc_len, 4),
            "perm_null_p95": round(fp.percentile(seed_perm_aucs, 0.95), 4),
            "rand_feat_p95": round(fp.percentile(seed_rand_aucs, 0.95), 4),
            "seed_passed": passed_seed,
        }

    mean_top1 = sum(top1_eval_aucs) / len(top1_eval_aucs)
    mean_top5 = sum(top5_eval_aucs) / len(top5_eval_aucs)
    mean_len = sum(len_eval_aucs) / len(len_eval_aucs)

    # Empirical one-sided p-value against N=120 permuted-label null draws
    ge = sum(1 for x in null_perm_aucs if x >= mean_top1)
    p_raw = (ge + 1.0) / (len(null_perm_aucs) + 1.0)

    # Rank stable top features for downstream causal registry
    ranked_candidates = []
    for fid, pairs in feature_vote_scores.items():
        avg_a = sum(a for a, _ in pairs) / len(pairs)
        maj_sign = 1 if sum(sg for _, sg in pairs) >= 0 else -1
        ranked_candidates.append({
            "feature_id": fid,
            "sign": maj_sign,
            "seeds_in_top10": len(pairs),
            "mean_eval_auroc": round(avg_a, 4),
        })
    ranked_candidates.sort(key=lambda d: (d["seeds_in_top10"], d["mean_eval_auroc"]), reverse=True)

    return {
        "mean_top1_auroc": round(mean_top1, 4),
        "mean_top5_probe_auroc": round(mean_top5, 4),
        "mean_token_length_auroc": round(mean_len, 4),
        "perm_null_median": round(fp.percentile(null_perm_aucs, 0.50), 4),
        "perm_null_p95": round(fp.percentile(null_perm_aucs, 0.95), 4),
        "rand_feat_p95": round(fp.percentile(null_rand_aucs, 0.95), 4),
        "p_value_raw": round(p_raw, 6),
        "seed_pass_flags": seed_pass_flags,
        "all_ctrl_samples": len_eval_aucs + null_perm_aucs + null_rand_aucs,
        "top_stable_features": ranked_candidates[:8],
        "per_seed": per_seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="FGL-03 Contrastive Feature Discovery on GuppyLM_baseline")
    parser.add_argument("--out", default="reports/fgl/FGL03_Contrastive_Features.json")
    args = parser.parse_args()

    t0 = time.time()
    prereg = fp.verify_fgl_locks(allow_vault_open=False)
    seeds = prereg["seeds"]
    guppy_ckpt = fp.resolve_data_path(prereg["model_weight_hashes"]["GuppyLM_baseline.pt"]["path"])
    cache_pt = fp.resolve_data_path(prereg["activation_cache"]["cache_path"])
    dev_rows = json.loads(fp.resolve_data_path(prereg["dev_corpus"]["path"]).read_text(encoding="utf-8"))

    cache = torch.load(cache_pt, map_location="cpu", weights_only=False)
    lmap = cache["layer_map"]
    tok_lens = cache["dev_token_lengths"].float()

    gates = next(s["gates"] for s in prereg["stages_roadmap"] if s["id"] == "FGL-03")
    min_auroc = float(gates["min_auroc"])
    hb_alpha = float(gates["holm_bonferroni_alpha"])

    print("Extracting last-token MLP inputs on DEV corpus (read-only on frozen GuppyLM_baseline)...", flush=True)
    mlp_in_dev = extract_last_token_mlp_inputs(guppy_ckpt, dev_rows, lmap)
    sparse_dicts = load_sparse_codes(cache, mlp_in_dev)

    results_by_dict = {}
    best_per_family: dict[str, dict] = {}

    for dname, dinfo in sparse_dicts.items():
        print(f"\n=== FGL-03 Scanning Dictionary: {dname} (dim={dinfo['z'].shape[1]}) ===", flush=True)
        z_all = dinfo["z"]
        fam_raw = {}
        p_list = []

        for fam in FAMILIES:
            idx = [i for i, r in enumerate(dev_rows) if r["family"] == fam]
            y_f = torch.tensor([dev_rows[i]["label"] for i in idx], dtype=torch.long)
            z_f = z_all[idx]
            l_f = tok_lens[idx]
            res = evaluate_family_on_dict(z_f, y_f, l_f, seeds=seeds, min_auroc=min_auroc)
            fam_raw[fam] = res
            p_list.append(res["p_value_raw"])

        hb = fp.holm_bonferroni(p_list, alpha=hb_alpha)
        fam_final = {}

        for fam, p_adj, rej in zip(FAMILIES, hb["adjusted_p"], hb["rejected"]):
            r = fam_raw[fam]
            gate = fp.classify_fgl_gate(
                primary_metric_mean=r["mean_top1_auroc"],
                min_threshold=min_auroc,
                control_values=r["all_ctrl_samples"],
                seeds_pass_flags=r["seed_pass_flags"],
                side_effect_nll_drift=0.0,
            )
            # Enforce Holm-Bonferroni rejection and strict margin over token_length_control
            if gate["verdict"] == "SUPPORTED":
                if not rej:
                    gate["verdict"] = "INCONCLUSIVE"
                    gate["reasons"].append(f"holm_bonferroni_not_rejected (p_adj={p_adj})")
                elif r["mean_top1_auroc"] <= r["mean_token_length_auroc"] + 0.05:
                    gate["verdict"] = "INCONCLUSIVE"
                    gate["reasons"].append("insufficient_margin_over_token_length")

            clean_entry = {k: v for k, v in r.items() if k != "all_ctrl_samples"}
            clean_entry["p_value_holm_bonferroni"] = p_adj
            clean_entry["holm_bonferroni_rejected"] = rej
            clean_entry["verdict"] = gate["verdict"]
            clean_entry["verdict_details"] = gate
            fam_final[fam] = clean_entry

            print(
                f"  [{dname:12s} | {fam:25s}] VERDICT={gate['verdict']:12s} | "
                f"Top1={r['mean_top1_auroc']:.4f} | Top5={r['mean_top5_probe_auroc']:.4f} | "
                f"Len={r['mean_token_length_auroc']:.4f} | PermP95={r['perm_null_p95']:.4f} | HB_p={p_adj:.4f}",
                flush=True,
            )

            # Track best dictionary per family for downstream causal testing (FGL-04/05)
            prev = best_per_family.get(fam)
            if prev is None or r["mean_top1_auroc"] > prev["mean_top1_auroc"]:
                best_per_family[fam] = {
                    "family": fam,
                    "best_dict": dname,
                    "kind": dinfo["kind"],
                    "layer_name": dinfo["layer_name"],
                    "layer_idx": dinfo["layer_idx"],
                    "ckpt_path": dinfo["ckpt_path"],
                    "verdict": gate["verdict"],
                    "mean_top1_auroc": r["mean_top1_auroc"],
                    "mean_top5_probe_auroc": r["mean_top5_probe_auroc"],
                    "mean_token_length_auroc": r["mean_token_length_auroc"],
                    "p_value_holm_bonferroni": p_adj,
                    "top_stable_features": r["top_stable_features"],
                }

        results_by_dict[dname] = {
            "kind": dinfo["kind"],
            "layer_name": dinfo["layer_name"],
            "layer_idx": dinfo["layer_idx"],
            "holm_bonferroni_family_alpha": hb_alpha,
            "families": fam_final,
        }

    # Persist discovered feature registry outside git for FGL-04/05/06
    reg_path = fp.FGL_CACHE_DIR / "fgl03_discovered_features.json"
    reg_path.write_text(json.dumps(best_per_family, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    fam_verdicts = [v["verdict"] for v in best_per_family.values()]
    overall = (
        "SUPPORTED" if "SUPPORTED" in fam_verdicts
        else ("INCONCLUSIVE" if "INCONCLUSIVE" in fam_verdicts else "FALSIFIED")
    )

    report = {
        "repo_version": fp.read_repo_version(),
        "stage": "FGL-03",
        "model": "GuppyLM_baseline",
        "weights_modified": False,
        "heldout_vault_sealed": True,
        "seeds": seeds,
        "null_draws_total_per_family": len(seeds) * PERMS_PER_SEED,
        "pre_registered_gates": gates,
        "overall_verdict": overall,
        "best_per_family": best_per_family,
        "dictionaries": results_by_dict,
        "discovered_registry_path": fp.portable_data_path(reg_path),
        "discovered_registry_sha256": fp.sha256_file(reg_path),
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== FGL-03 Complete [{report['wall_sec']}s] | overall={overall} -> {out_p} ===")


if __name__ == "__main__":
    main()
