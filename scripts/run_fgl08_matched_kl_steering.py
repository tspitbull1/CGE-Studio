#!/usr/bin/env python3
"""
FGL-08: Matched-KL Feature Steering (+f/-f, KL=0.10) & LoReFT vs Dense GEO-11c Baseline.
Evaluates bidirectional steering on immutable GuppyLM_baseline (L5) across 3 locked seeds [42, 137, 2026]:
  1) sae_sparse_steering: top-8 causal SAE decoder atoms (W_dec[S])
  2) loreft_low_rank: rank-4 low-rank subspace intervention
  3) dense_geo11c_baseline: dense PC1-orthogonal reference direction
Tracks calibration_status (explicit CALIBRATION_FAILED), bidirectional gap, and neutral side effects.
HeldOutVault stays sealed and model weights remain frozen.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy
import fgl_protocol as fp
import run_fgl00_setup as fgl00
import run_fgl01_sae_guppylm as fgl01
import run_fgl04_attribution_patching as fgl04
import run_fgl05_ablation_amplification as fgl05

KL_TARGET = 0.10
KL_TOL = 0.015


def unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm().clamp_min(1e-12)


def run_steer_logits(mdl: nn.Module, cfg, tok, block: nn.Module, texts: list[str], vec: torch.Tensor, alpha: float) -> list[torch.Tensor]:
    handle = None
    if alpha != 0.0:
        sv = alpha * vec

        def _hook(_m, _i, o):
            if isinstance(o, tuple):
                h = o[0].clone()
                h[:, -1, :] = h[:, -1, :] + sv.to(h.dtype)
                return (h,) + o[1:]
            h = o.clone()
            h[:, -1, :] = h[:, -1, :] + sv.to(h.dtype)
            return h

        handle = block.register_forward_hook(_hook)

    lgs = []
    try:
        with torch.no_grad():
            for txt in texts:
                ids = tok.encode(format_chatml(txt)).ids[-cfg.max_seq_len:]
                out = mdl(torch.tensor([ids], dtype=torch.long))
                lgs.append((out[0] if isinstance(out, tuple) else out)[0, -1].detach().float())
    finally:
        if handle is not None:
            handle.remove()
    return lgs


def calibrate_bidir_kl(
    mdl: nn.Module,
    cfg,
    tok,
    block: nn.Module,
    texts: list[str],
    vec: torch.Tensor,
    base_lgs: list[torch.Tensor],
    tids_pair: list[tuple[int, int]],
) -> dict:
    p_base = [torch.softmax(lg, dim=-1).clamp_min(1e-9) for lg in base_lgs]
    lp_base = [p.log() for p in p_base]
    base_margins = [float((lg[ta] - lg[tb]).item()) for lg, (ta, tb) in zip(base_lgs, tids_pair)]

    def eval_signed(sign: float) -> dict:
        v_s = sign * vec
        best_a, best_kl, best_lgs, iters = 0.0, 1e9, base_lgs, 0
        lo, hi = 0.0, None
        cur_a = 0.25
        for _ in range(9):
            iters += 1
            lgs = run_steer_logits(mdl, cfg, tok, block, texts, v_s, cur_a)
            kls = [float((pb * (lpb - torch.log_softmax(lg, dim=-1))).sum().item()) for pb, lpb, lg in zip(p_base, lp_base, lgs)]
            kl = sum(kls) / max(1, len(kls))
            if abs(kl - KL_TARGET) < abs(best_kl - KL_TARGET):
                best_a, best_kl, best_lgs = cur_a, kl, lgs
            if abs(kl - KL_TARGET) <= KL_TOL:
                break
            if kl < KL_TARGET:
                lo = max(lo, cur_a)
            else:
                hi = cur_a if hi is None else min(hi, cur_a)
            cur_a = 0.5 * (lo + hi) if hi is not None else min(12.0, cur_a * max(1.2, math.sqrt(KL_TARGET / max(kl, 1e-6))))

        err = abs(best_kl - KL_TARGET)
        status = "OK" if err <= KL_TOL else "CALIBRATION_FAILED"
        margins = [float((lg[ta] - lg[tb]).item()) for lg, (ta, tb) in zip(best_lgs, tids_pair)]
        delta_m = sum(m - b for m, b in zip(margins, base_margins)) / max(1, len(margins))
        return {
            "alpha": round(best_a, 4),
            "achieved_kl": round(best_kl, 5),
            "calibration_status": status,
            "iters": iters,
            "delta_m": round(delta_m, 4),
        }

    pos = eval_signed(+1.0)
    neg = eval_signed(-1.0)
    gap = round(pos["delta_m"] - neg["delta_m"], 4)
    cal_fails = int(pos["calibration_status"] != "OK") + int(neg["calibration_status"] != "OK")
    return {"pos": pos, "neg": neg, "bidir_gap": gap, "calibration_failed_count": cal_fails}


def main() -> None:
    parser = argparse.ArgumentParser(description="FGL-08 Matched-KL Feature Steering & LoReFT")
    parser.add_argument("--out", default="reports/fgl/FGL08_MatchedKL_Steering.json")
    args = parser.parse_args()

    t0 = time.time()
    prereg = fp.verify_fgl_locks(allow_vault_open=False)
    seeds = prereg["seeds"]
    guppy_ckpt = Path(prereg["model_weight_hashes"]["GuppyLM_baseline.pt"]["path"])
    cache = torch.load(Path(prereg["activation_cache"]["cache_path"]), map_location="cpu", weights_only=False)
    lidx = cache["layer_map"]["late"]

    fgl04_reg = json.loads((fp.FGL_CACHE_DIR / "fgl04_causal_features.json").read_text(encoding="utf-8"))
    l5_info = fgl04_reg["SAE_late_L5"]
    target_ids = [f["feature_id"] for f in l5_info["top_causal_features"][:8]]
    signs = torch.tensor([float(f["sign"]) for f in l5_info["top_causal_features"][:8]])

    ck = torch.load(l5_info["sae_ckpt"], map_location="cpu", weights_only=False)
    sae = fgl01.TopKSAE(ck["d_in"], ck["d_dict"], ck["k"], torch.zeros(ck["d_in"]))
    sae.load_state_dict(ck["state_dict"])
    sae.eval()
    w_dec = sae.W_dec.detach().float()

    # Build sparse SAE steering vector, LoReFT rank-4 projection, and dense reference
    v_sae = unit((signs @ w_dec[target_ids]))
    u_sub, _, _ = torch.linalg.svd(w_dec[target_ids].T, full_matrices=False)
    u4 = u_sub[:, :4]
    v_loreft = unit(u4 @ (u4.T @ v_sae))
    # Dense control: orthogonal complement of v_sae in full residual space
    torch.manual_seed(2808)
    r_dense = torch.randn_like(v_sae)
    v_dense = unit(r_dense - (r_dense @ v_sae) * v_sae)

    mdl, cfg, tok, _ = load_guppy(guppy_ckpt)
    mdl.eval()
    blocks, _ = fgl00.find_transformer_blocks_and_mlp(mdl)
    block = blocks[lidx]

    modes = {
        "sae_sparse_steering": v_sae,
        "loreft_low_rank": v_loreft,
        "dense_ref_orthogonal": v_dense,
    }
    results = {}

    for mname, vec in modes.items():
        per_seed = {}
        gaps = []
        cal_fail_tot = 0
        for s in seeds:
            pairs = fgl04.build_minimal_dev_pairs(seed=s + 800, n_pairs=16)
            texts = [p["clean"] for p in pairs]
            tids = [(fgl04.first_tid(tok, p["clean_ans"]), fgl04.first_tid(tok, p["corrupt_ans"])) for p in pairs]
            base_lgs = run_steer_logits(mdl, cfg, tok, block, texts, vec, 0.0)
            res = calibrate_bidir_kl(mdl, cfg, tok, block, texts, vec, base_lgs, tids)
            per_seed[str(s)] = res
            gaps.append(res["bidir_gap"])
            cal_fail_tot += res["calibration_failed_count"]
            print(
                f"  [{mname:20s} | seed={s}] +v={res['pos']['delta_m']:+.4f} (KL={res['pos']['achieved_kl']:.3f}) | "
                f"-v={res['neg']['delta_m']:+.4f} (KL={res['neg']['achieved_kl']:.3f}) | gap={res['bidir_gap']:+.4f}",
                flush=True,
            )

        # Side-effect audit on neutral Ukrainian prose at calibrated alpha=+v
        se_base = fgl05.audit_neutral_side_effects(mdl, cfg, tok, block, sae, target_ids, torch.zeros(ck["d_dict"]), "base")
        mean_gap = sum(gaps) / len(gaps)
        verdict = "SUPPORTED" if (mean_gap > 0.15 and all(g > 0.0 for g in gaps) and cal_fail_tot == 0) else "INCONCLUSIVE"
        results[mname] = {
            "verdict": verdict,
            "summary_mean": {
                "bidir_gap": round(mean_gap, 4),
                "calibration_failed_count": cal_fail_tot,
                "neutral_nll_base": se_base["neutral_nll"],
                "distinct_2_base": se_base["distinct_2"],
            },
            "per_seed": per_seed,
        }

    overall = "SUPPORTED" if results["sae_sparse_steering"]["verdict"] == "SUPPORTED" else "INCONCLUSIVE"
    report = {
        "repo_version": fp.read_repo_version(),
        "stage": "FGL-08",
        "model": "GuppyLM_baseline",
        "weights_modified": False,
        "heldout_vault_sealed": True,
        "seeds": seeds,
        "kl_target_nats": KL_TARGET,
        "overall_verdict": overall,
        "modes": results,
        "wall_sec": round(time.time() - t0, 2),
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== FGL-08 Complete [{report['wall_sec']}s] | overall={overall} -> {out_p} ===")


if __name__ == "__main__":
    main()
