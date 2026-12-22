#!/usr/bin/env python3
"""
FGL-05: Feature Ablation (Necessity) & Amplification (Sufficiency) on Immutable GuppyLM_baseline.
Tests the top K=8 globally attributed causal SAE features from FGL-04 on L4 (mid) and L5 (late)
across 3 locked seeds [42, 137, 2026]:
  - Necessity: mean-ablation of target features S -> measures |delta_logit_diff|
  - Sufficiency: 2.0x amplification of target features S -> measures |delta_logit_diff|
  - Controls: 10 random alive K=8 feature sets per seed (N=30 total)
  - Side-effect audit: neutral Ukrainian NLL drift (<= 0.30) and distinct-2 drop (<= 0.15)
Model weights remain frozen and HeldOutVault stays sealed.
"""

from __future__ import annotations

import argparse
import json
import random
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

RAND_DRAWS_PER_SEED = 10


def run_logit_diff_with_feature_intervention(
    mdl: nn.Module,
    cfg,
    tok,
    block: nn.Module,
    sae: fgl01.TopKSAE,
    text: str,
    tid_a: int,
    tid_b: int,
    feat_ids: list[int],
    z_mean: torch.Tensor,
    mode: str,  # "base" | "ablate" | "amplify"
) -> float:
    ids = tok.encode(format_chatml(text)).ids[-cfg.max_seq_len:]
    x = torch.tensor([ids], dtype=torch.long)
    idx_t = torch.tensor(feat_ids, dtype=torch.long)
    w_dec = sae.W_dec.detach().float()

    handle = None
    if mode != "base":
        def _hook(_m, _i, o):
            h_full = (o[0] if isinstance(o, tuple) else o).clone()
            h_last = h_full[0, -1].float()
            z, _ = sae.encode(h_last.unsqueeze(0))
            z = z.squeeze(0)
            if mode == "ablate":
                dz = z_mean[idx_t] - z[idx_t]
            else:  # amplify 2.0x -> add +1.0 * z[S]
                dz = z[idx_t]
            delta_h = dz @ w_dec[idx_t]
            h_full[0, -1] = h_full[0, -1] + delta_h.to(h_full.dtype)
            return (h_full,) + o[1:] if isinstance(o, tuple) else h_full

        handle = block.register_forward_hook(_hook)

    try:
        with torch.no_grad():
            out = mdl(x)
            logits = (out[0] if isinstance(out, tuple) else out)[0, -1].detach().float()
    finally:
        if handle is not None:
            handle.remove()
    return float((logits[tid_a] - logits[tid_b]).item())


def audit_neutral_side_effects(
    mdl: nn.Module,
    cfg,
    tok,
    block: nn.Module,
    sae: fgl01.TopKSAE,
    feat_ids: list[int],
    z_mean: torch.Tensor,
    mode: str,
) -> dict:
    idx_t = torch.tensor(feat_ids, dtype=torch.long)
    w_dec = sae.W_dec.detach().float()
    eos_id = getattr(cfg, "eos_token_id", None) or tok.token_to_id("<|im_end|>") or tok.token_to_id("</s>") or 0

    handle = None
    if mode != "base":
        def _hook(_m, _i, o):
            h_full = (o[0] if isinstance(o, tuple) else o).clone()
            h_last = h_full[0, -1].float()
            z, _ = sae.encode(h_last.unsqueeze(0))
            z = z.squeeze(0)
            dz = (z_mean[idx_t] - z[idx_t]) if mode == "ablate" else z[idx_t]
            h_full[0, -1] = h_full[0, -1] + (dz @ w_dec[idx_t]).to(h_full.dtype)
            return (h_full,) + o[1:] if isinstance(o, tuple) else h_full

        handle = block.register_forward_hook(_hook)

    nlls, gens = [], []
    try:
        with torch.no_grad():
            for sent in fgl01.NEUTRAL_EVAL_SENTS:
                ids = tok.encode(format_chatml(sent)).ids[-max(4, cfg.max_seq_len - 16):]
                x = torch.tensor([ids], dtype=torch.long)
                out = mdl(x)
                lg = (out[0] if isinstance(out, tuple) else out)[0, :-1].float()
                nlls.append(float(nn.functional.cross_entropy(lg, x[0, 1:]).item()))
                xc = x.clone()
                gen_ids = []
                for _ in range(16):
                    o = mdl(xc)
                    nxt = int((o[0] if isinstance(o, tuple) else o)[0, -1].argmax().item())
                    if nxt == eos_id:
                        break
                    gen_ids.append(nxt)
                    xc = torch.cat([xc, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
                gens.append(tok.decode(gen_ids).strip())
    finally:
        if handle is not None:
            handle.remove()

    return {
        "neutral_nll": round(sum(nlls) / max(1, len(nlls)), 4),
        "distinct_2": fp.distinct_2(gens),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="FGL-05 Feature Ablation & Amplification (Necessity & Sufficiency)")
    parser.add_argument("--k-target", type=int, default=8)
    parser.add_argument("--n-pairs", type=int, default=20)
    parser.add_argument("--out", default="reports/fgl/FGL05_Ablation_Amplification.json")
    args = parser.parse_args()

    t0 = time.time()
    prereg = fp.verify_fgl_locks(allow_vault_open=False)
    seeds = prereg["seeds"]
    guppy_ckpt = fp.resolve_data_path(prereg["model_weight_hashes"]["GuppyLM_baseline.pt"]["path"])
    cache_pt = fp.resolve_data_path(prereg["activation_cache"]["cache_path"])
    cache = torch.load(cache_pt, map_location="cpu", weights_only=False)

    fgl04_reg_p = fp.FGL_CACHE_DIR / "fgl04_causal_features.json"
    assert fgl04_reg_p.is_file(), f"Missing FGL-04 causal registry: {fgl04_reg_p}"
    fgl04_reg = json.loads(fgl04_reg_p.read_text(encoding="utf-8"))

    gates = next(s["gates"] for s in prereg["stages_roadmap"] if s["id"] == "FGL-05")
    max_nll_drift = float(gates["max_nll_drift"])
    max_d2_drop = float(gates["max_distinct2_drop"])

    mdl, cfg, tok, _ = load_guppy(guppy_ckpt)
    mdl.eval()
    blocks, _ = fgl00.find_transformer_blocks_and_mlp(mdl)

    layers_out = {}

    for lkey, linfo in fgl04_reg.items():
        lname = linfo["layer_name"]
        lidx = int(linfo["layer_idx"])
        block = blocks[lidx]

        ck = torch.load(linfo["sae_ckpt"], map_location="cpu", weights_only=False)
        sae = fgl01.TopKSAE(ck["d_in"], ck["d_dict"], ck["k"], torch.zeros(ck["d_in"]))
        sae.load_state_dict(ck["state_dict"])
        sae.eval()

        # Compute dev mean activation & alive feature mask
        with torch.no_grad():
            z_dev, _ = sae.encode(cache["dev_last_token_res"][lname].float())
            z_mean = z_dev.mean(dim=0)
            alive_ids = torch.where((z_dev > 0).any(dim=0))[0].tolist()

        target_ids = [f["feature_id"] for f in linfo["top_causal_features"][: args.k_target]]
        print(f"\n=== FGL-05 Necessity & Sufficiency on {lkey} (K={len(target_ids)}, features={target_ids}) ===", flush=True)

        # Side-effect audit on neutral Ukrainian text
        se_base = audit_neutral_side_effects(mdl, cfg, tok, block, sae, target_ids, z_mean, "base")
        se_abl = audit_neutral_side_effects(mdl, cfg, tok, block, sae, target_ids, z_mean, "ablate")
        se_amp = audit_neutral_side_effects(mdl, cfg, tok, block, sae, target_ids, z_mean, "amplify")
        nll_drift_abl = abs(se_abl["neutral_nll"] - se_base["neutral_nll"])
        nll_drift_amp = abs(se_amp["neutral_nll"] - se_base["neutral_nll"])
        d2_drop_abl = max(0.0, se_base["distinct_2"] - se_abl["distinct_2"])
        d2_drop_amp = max(0.0, se_base["distinct_2"] - se_amp["distinct_2"])
        max_nll = max(nll_drift_abl, nll_drift_amp)
        max_d2 = max(d2_drop_abl, d2_drop_amp)

        per_seed = {}
        nec_targets, amp_targets = [], []
        nec_rand_all, amp_rand_all = [], []
        nec_pass_flags, amp_pass_flags = [], []

        for s in seeds:
            pairs = fgl04.build_minimal_dev_pairs(seed=s + 500, n_pairs=args.n_pairs)
            rng = random.Random(s * 521 + 11)

            valid = []
            for pr in pairs:
                ta = fgl04.first_tid(tok, pr["clean_ans"])
                tb = fgl04.first_tid(tok, pr["corrupt_ans"])
                if ta == tb:
                    continue
                ld_base = run_logit_diff_with_feature_intervention(
                    mdl, cfg, tok, block, sae, pr["clean"], ta, tb, target_ids, z_mean, "base"
                )
                valid.append((pr["clean"], ta, tb, ld_base))

            # Target necessity & sufficiency
            abl_diffs = [
                abs(run_logit_diff_with_feature_intervention(mdl, cfg, tok, block, sae, txt, ta, tb, target_ids, z_mean, "ablate") - ldb)
                for txt, ta, tb, ldb in valid
            ]
            amp_diffs = [
                abs(run_logit_diff_with_feature_intervention(mdl, cfg, tok, block, sae, txt, ta, tb, target_ids, z_mean, "amplify") - ldb)
                for txt, ta, tb, ldb in valid
            ]
            m_nec = sum(abl_diffs) / max(1, len(abl_diffs))
            m_amp = sum(amp_diffs) / max(1, len(amp_diffs))
            nec_targets.append(m_nec)
            amp_targets.append(m_amp)

            # Random alive controls (10 draws/seed -> 30 total)
            seed_r_nec, seed_r_amp = [], []
            pool = [fid for fid in alive_ids if fid not in target_ids]
            for _ in range(RAND_DRAWS_PER_SEED):
                r_ids = rng.sample(pool, min(args.k_target, len(pool)))
                rn = sum(
                    abs(run_logit_diff_with_feature_intervention(mdl, cfg, tok, block, sae, txt, ta, tb, r_ids, z_mean, "ablate") - ldb)
                    for txt, ta, tb, ldb in valid
                ) / max(1, len(valid))
                ra = sum(
                    abs(run_logit_diff_with_feature_intervention(mdl, cfg, tok, block, sae, txt, ta, tb, r_ids, z_mean, "amplify") - ldb)
                    for txt, ta, tb, ldb in valid
                ) / max(1, len(valid))
                seed_r_nec.append(rn)
                seed_r_amp.append(ra)
                nec_rand_all.append(rn)
                amp_rand_all.append(ra)

            p_nec = m_nec > fp.percentile(seed_r_nec, 0.95) and m_nec > 0.05
            p_amp = m_amp > fp.percentile(seed_r_amp, 0.95) and m_amp > 0.05
            nec_pass_flags.append(p_nec)
            amp_pass_flags.append(p_amp)

            per_seed[str(s)] = {
                "n_valid": len(valid),
                "necessity_ablate_effect": round(m_nec, 4),
                "necessity_rand_p95": round(fp.percentile(seed_r_nec, 0.95), 4),
                "sufficiency_amplify_effect": round(m_amp, 4),
                "sufficiency_rand_p95": round(fp.percentile(seed_r_amp, 0.95), 4),
                "necessity_passed": p_nec,
                "sufficiency_passed": p_amp,
            }
            print(
                f"  [L{lidx} | seed={s}] Nec(ablate)={m_nec:.4f} (randP95={fp.percentile(seed_r_nec, 0.95):.4f}) | "
                f"Suff(amp)={m_amp:.4f} (randP95={fp.percentile(seed_r_amp, 0.95):.4f}) | "
                f"pass=(nec:{p_nec}, suff:{p_amp})",
                flush=True,
            )

        mean_nec = sum(nec_targets) / len(nec_targets)
        mean_amp = sum(amp_targets) / len(amp_targets)

        gate_nec = fp.classify_fgl_gate(
            primary_metric_mean=mean_nec,
            min_threshold=0.05,
            control_values=nec_rand_all,
            seeds_pass_flags=nec_pass_flags,
            side_effect_nll_drift=nll_drift_abl,
            max_nll_drift=max_nll_drift,
            distinct2_drop=d2_drop_abl,
            max_distinct2_drop=max_d2_drop,
        )
        gate_amp = fp.classify_fgl_gate(
            primary_metric_mean=mean_amp,
            min_threshold=0.05,
            control_values=amp_rand_all,
            seeds_pass_flags=amp_pass_flags,
            side_effect_nll_drift=nll_drift_amp,
            max_nll_drift=max_nll_drift,
            distinct2_drop=d2_drop_amp,
            max_distinct2_drop=max_d2_drop,
        )

        if gate_nec["verdict"] == "SUPPORTED" and gate_amp["verdict"] == "SUPPORTED":
            layer_verdict = "SUPPORTED"
        elif gate_nec["verdict"] == "FALSIFIED" and gate_amp["verdict"] == "FALSIFIED":
            layer_verdict = "FALSIFIED"
        else:
            layer_verdict = "INCONCLUSIVE"

        layers_out[lkey] = {
            "layer_name": lname,
            "layer_idx": lidx,
            "target_feature_ids": target_ids,
            "verdict": layer_verdict,
            "necessity_gate": gate_nec,
            "sufficiency_gate": gate_amp,
            "summary_mean": {
                "necessity_ablate_effect": round(mean_nec, 4),
                "necessity_rand_p95": round(fp.percentile(nec_rand_all, 0.95), 4),
                "sufficiency_amplify_effect": round(mean_amp, 4),
                "sufficiency_rand_p95": round(fp.percentile(amp_rand_all, 0.95), 4),
                "max_neutral_nll_drift": round(max_nll, 4),
                "max_distinct2_drop": round(max_d2, 4),
            },
            "side_effect_audit": {"base": se_base, "ablate": se_abl, "amplify": se_amp},
            "per_seed": per_seed,
        }
        print(
            f"  ==> [{lkey}] VERDICT={layer_verdict} (Nec={gate_nec['verdict']}, Suff={gate_amp['verdict']}) | "
            f"nll_drift={max_nll:.4f}, d2_drop={max_d2:.4f}",
            flush=True,
        )

    verdicts = [v["verdict"] for v in layers_out.values()]
    overall = "SUPPORTED" if "SUPPORTED" in verdicts else ("INCONCLUSIVE" if "INCONCLUSIVE" in verdicts else "FALSIFIED")

    report = {
        "repo_version": fp.read_repo_version(),
        "stage": "FGL-05",
        "model": "GuppyLM_baseline",
        "weights_modified": False,
        "heldout_vault_sealed": True,
        "seeds": seeds,
        "k_target": args.k_target,
        "pre_registered_gates": gates,
        "overall_verdict": overall,
        "layers": layers_out,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== FGL-05 Complete [{report['wall_sec']}s] | overall={overall} -> {out_p} ===")


if __name__ == "__main__":
    main()
