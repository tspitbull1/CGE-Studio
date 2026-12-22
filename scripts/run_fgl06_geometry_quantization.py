#!/usr/bin/env python3
"""
FGL-06: Feature Geometry, Cross-Layer Tracking (L2 -> L4 -> L5) & Quantization Survival (FP32/Q8/Q4/Q2).
Evaluates:
  1) Cross-layer decoder atom alignment (mutual-nearest cosine vs shuffled baseline) across 3 seeds.
  2) Quantization survival of the top-8 causal SAE_late_L5 features under symmetric per-channel
     pseudo-quantization (Q8, Q4, Q2), separating geometric survival (activation cosine/corr)
     from behavioral survival (retained contrastive logit-diff sign/magnitude).
Model weights remain frozen on disk and HeldOutVault stays sealed.
"""

from __future__ import annotations

import argparse
import copy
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


def fake_quantize_tensor(w: torch.Tensor, bits: int) -> torch.Tensor:
    if bits >= 32:
        return w
    qmax = float((1 << (bits - 1)) - 1)
    scale = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
    q = torch.clamp(torch.round(w / scale), -qmax, qmax)
    return q * scale


def apply_pseudo_quantization_inplace(mdl: nn.Module, bits: int) -> dict[str, torch.Tensor]:
    backups: dict[str, torch.Tensor] = {}
    if bits >= 32:
        return backups
    for name, param in mdl.named_parameters():
        if param.ndim >= 2 and ("weight" in name):
            backups[name] = param.data.clone()
            param.data.copy_(fake_quantize_tensor(param.data.float(), bits).to(param.dtype))
    return backups


def restore_weights(mdl: nn.Module, backups: dict[str, torch.Tensor]) -> None:
    for name, buf in backups.items():
        mdl.get_parameter(name).data.copy_(buf)


def cross_layer_atom_similarity(w_a: torch.Tensor, w_b: torch.Tensor, seed: int) -> dict:
    """w_a, w_b: (d_dict, d_in) unit-norm decoder matrices."""
    sim = w_a @ w_b.T  # (d_dict, d_dict)
    max_ab = sim.max(dim=1).values
    max_ba = sim.max(dim=0).values
    mutual_mean = 0.5 * (float(max_ab.mean().item()) + float(max_ba.mean().item()))

    gen = torch.Generator().manual_seed(seed + 911)
    perm_a = w_a[torch.randperm(w_a.shape[0], generator=gen)]
    perm_b = w_b[torch.randperm(w_b.shape[0], generator=gen)]
    sim_shuf = perm_a @ perm_b.T
    shuf_mean = 0.5 * (float(sim_shuf.max(dim=1).values.mean().item()) + float(sim_shuf.max(dim=0).values.mean().item()))

    return {
        "mutual_max_cosine": round(mutual_mean, 4),
        "shuffled_mutual_max_cosine": round(shuf_mean, 4),
        "p95_atom_cosine": round(fp.percentile(max_ab.tolist(), 0.95), 4),
    }


def collect_causal_feature_activations(
    mdl: nn.Module,
    cfg,
    tok,
    block: nn.Module,
    sae: fgl01.TopKSAE,
    target_ids: list[int],
    pairs: list[dict],
) -> tuple[torch.Tensor, list[float]]:
    idx_t = torch.tensor(target_ids, dtype=torch.long)
    feats_out = []
    ld_out = []
    for pr in pairs:
        ta = fgl04.first_tid(tok, pr["clean_ans"])
        tb = fgl04.first_tid(tok, pr["corrupt_ans"])
        if ta == tb:
            continue
        lg, h = fgl04.run_forward_and_capture(mdl, cfg, tok, block, pr["clean"])
        with torch.no_grad():
            z, _ = sae.encode(h.unsqueeze(0))
            feats_out.append(z.squeeze(0)[idx_t])
        ld_out.append(float((lg[ta] - lg[tb]).item()))
    return torch.stack(feats_out, dim=0), ld_out


def main() -> None:
    parser = argparse.ArgumentParser(description="FGL-06 Cross-Layer Geometry & Quantization Survival")
    parser.add_argument("--out", default="reports/fgl/FGL06_Geometry_Quantization.json")
    args = parser.parse_args()

    t0 = time.time()
    prereg = fp.verify_fgl_locks(allow_vault_open=False)
    seeds = prereg["seeds"]
    guppy_ckpt = fp.resolve_data_path(prereg["model_weight_hashes"]["GuppyLM_baseline.pt"]["path"])
    cache_pt = fp.resolve_data_path(prereg["activation_cache"]["cache_path"])
    cache = torch.load(cache_pt, map_location="cpu", weights_only=False)
    lmap = cache["layer_map"]

    fgl04_reg = json.loads((fp.FGL_CACHE_DIR / "fgl04_causal_features.json").read_text(encoding="utf-8"))
    l5_info = fgl04_reg["SAE_late_L5"]
    target_ids = [f["feature_id"] for f in l5_info["top_causal_features"][:8]]

    # 1) Cross-layer SAE tracking (L2 early vs L4 mid vs L5 late) across 3 seeds
    x_early = cache["token_res_fp16"]["early"].float()
    sp_e = int(0.80 * x_early.shape[0])
    cross_layer = {}
    sae_l5_ck = torch.load(l5_info["sae_ckpt"], map_location="cpu", weights_only=False)
    sae_l5 = fgl01.TopKSAE(sae_l5_ck["d_in"], sae_l5_ck["d_dict"], sae_l5_ck["k"], torch.zeros(sae_l5_ck["d_in"]))
    sae_l5.load_state_dict(sae_l5_ck["state_dict"])
    sae_l5.eval()

    sae_l4_ck = torch.load(fp.FGL_CACHE_DIR / f"sae_guppylm_mid_L{lmap['mid']}_k32.pt", map_location="cpu", weights_only=False)
    sae_l4 = fgl01.TopKSAE(sae_l4_ck["d_in"], sae_l4_ck["d_dict"], sae_l4_ck["k"], torch.zeros(sae_l4_ck["d_in"]))
    sae_l4.load_state_dict(sae_l4_ck["state_dict"])
    sae_l4.eval()

    e2m_list, m2l_list, e2l_list = [], [], []
    for s in seeds:
        sae_e, _ = fgl01.train_topk_sae(x_early[:sp_e], x_early[sp_e:], d_dict=sae_l5_ck["d_dict"], k=32, seed=s, epochs=25)
        r_em = cross_layer_atom_similarity(sae_e.W_dec.detach().float(), sae_l4.W_dec.detach().float(), s)
        r_ml = cross_layer_atom_similarity(sae_l4.W_dec.detach().float(), sae_l5.W_dec.detach().float(), s)
        r_el = cross_layer_atom_similarity(sae_e.W_dec.detach().float(), sae_l5.W_dec.detach().float(), s)
        e2m_list.append(r_em["mutual_max_cosine"])
        m2l_list.append(r_ml["mutual_max_cosine"])
        e2l_list.append(r_el["mutual_max_cosine"])

    cross_layer = {
        "early_L2_to_mid_L4_cos_mean": round(sum(e2m_list) / len(e2m_list), 4),
        "mid_L4_to_late_L5_cos_mean": round(sum(m2l_list) / len(m2l_list), 4),
        "early_L2_to_late_L5_cos_mean": round(sum(e2l_list) / len(e2l_list), 4),
    }
    print(f"=== FGL-06 Cross-Layer Tracking: {cross_layer} ===", flush=True)

    # 2) Quantization survival (FP32 -> Q8 -> Q4 -> Q2) on GuppyLM_baseline
    mdl, cfg, tok, _ = load_guppy(guppy_ckpt)
    mdl.eval()
    blocks, _ = fgl00.find_transformer_blocks_and_mlp(mdl)
    block_l5 = blocks[lmap["late"]]

    pairs = fgl04.build_minimal_dev_pairs(seed=202606, n_pairs=32)
    fp32_feats, fp32_lds = collect_causal_feature_activations(mdl, cfg, tok, block_l5, sae_l5, target_ids, pairs)
    fp32_t = torch.tensor(fp32_lds, dtype=torch.float32)

    quant_survival = {}
    for bits in (8, 4, 2):
        qkey = f"Q{bits}"
        backups = apply_pseudo_quantization_inplace(mdl, bits)
        try:
            q_feats, q_lds = collect_causal_feature_activations(mdl, cfg, tok, block_l5, sae_l5, target_ids, pairs)
        finally:
            restore_weights(mdl, backups)

        q_t = torch.tensor(q_lds, dtype=torch.float32)
        geom_cos = float(torch.nn.functional.cosine_similarity(fp32_feats.flatten(), q_feats.flatten(), dim=0).item())
        sign_agree = float(((fp32_t > 0) == (q_t > 0)).float().mean().item())
        ld_corr = float(torch.corrcoef(torch.stack([fp32_t, q_t]))[0, 1].item()) if len(fp32_t) > 1 else 0.0
        if math.isnan(ld_corr):
            ld_corr = 0.0
        quant_survival[qkey] = {
            "geometric_feat_cosine": round(geom_cos, 4),
            "behavioral_logit_diff_corr": round(ld_corr, 4),
            "behavioral_sign_agreement": round(sign_agree, 4),
            "mean_abs_logit_diff_fp32": round(float(fp32_t.abs().mean().item()), 4),
            "mean_abs_logit_diff_quant": round(float(q_t.abs().mean().item()), 4),
        }
        print(f"  [{qkey}] geom_cos={geom_cos:.4f} | beh_corr={ld_corr:.4f} | sign_agree={sign_agree:.4f}", flush=True)

    q8_ok = quant_survival["Q8"]["behavioral_sign_agreement"] >= 0.70 and quant_survival["Q8"]["geometric_feat_cosine"] >= 0.50
    q4_ok = quant_survival["Q4"]["behavioral_sign_agreement"] >= 0.65
    verdict = "SUPPORTED" if (q8_ok and q4_ok) else ("INCONCLUSIVE" if q8_ok else "FALSIFIED")

    report = {
        "repo_version": fp.read_repo_version(),
        "stage": "FGL-06",
        "model": "GuppyLM_baseline",
        "weights_modified": False,
        "heldout_vault_sealed": True,
        "seeds": seeds,
        "target_feature_ids_L5": target_ids,
        "overall_verdict": verdict,
        "cross_layer_tracking": cross_layer,
        "quantization_survival": quant_survival,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== FGL-06 Complete [{report['wall_sec']}s] | overall={verdict} -> {out_p} ===")


if __name__ == "__main__":
    main()
