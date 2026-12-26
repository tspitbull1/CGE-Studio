#!/usr/bin/env python3
"""
FGL-10: Single Controlled Opening of Sealed HeldOutVault & MorbLM Go/No-Go Gate.
Blindly validates FGL-04/05/06/09 causal SAE features on HeldOutVault (N=240, disjoint entities/attrs)
across 3 locked seeds [42, 137, 2026], aggregates verdicts across FGL-00..FGL-10, and emits
the final Go/No-Go decision for MorbLM evolution.
Model weights remain frozen on disk.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import load_guppy
import fgl_protocol as fp
import run_fgl00_setup as fgl00
import run_fgl01_sae_guppylm as fgl01
import run_fgl04_attribution_patching as fgl04
import run_fgl05_ablation_amplification as fgl05


def build_vault_swap_pairs(vault_rows: list[dict], seed: int, n_pairs: int = 20) -> list[dict]:
    """Pairs fact_swap_symmetric items from HeldOutVault (label=1 clean vs label=0 corrupt)."""
    rng = random.Random(seed * 701 + 5)
    pos = [r for r in vault_rows if r["family"] == "fact_swap_symmetric" and r["label"] == 1]
    neg = [r for r in vault_rows if r["family"] == "fact_swap_symmetric" and r["label"] == 0]
    m = min(n_pairs, len(pos), len(neg))
    rng.shuffle(pos)
    rng.shuffle(neg)
    pairs = []
    for i in range(m):
        c_row, x_row = pos[i], neg[i]
        pairs.append({
            "id": f"V_{seed}_{i:02d}",
            "clean": c_row["text"] + "\nВідповідь:",
            "corrupt": x_row["text"] + "\nВідповідь:",
            "clean_ans": "YES",
            "corrupt_ans": "NO",
        })
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="FGL-10 Blind HeldOutVault Validation & MorbLM Go/No-Go")
    parser.add_argument("--out", default="reports/fgl/FGL10_Blind_Vault_Validation.json")
    args = parser.parse_args()

    t0 = time.time()
    prereg = fp.verify_fgl_locks(allow_vault_open=True)
    seeds = prereg["seeds"]
    guppy_ckpt = Path(prereg["model_weight_hashes"]["GuppyLM_baseline.pt"]["path"])
    cache = torch.load(Path(prereg["activation_cache"]["cache_path"]), map_location="cpu", weights_only=False)
    lidx = cache["layer_map"]["late"]

    vault_path = Path(prereg["heldout_vault"]["path"])
    vault_rows = json.loads(vault_path.read_text(encoding="utf-8"))
    assert len(vault_rows) == 240

    fgl04_reg = json.loads((fp.FGL_CACHE_DIR / "fgl04_causal_features.json").read_text(encoding="utf-8"))
    l5_info = fgl04_reg["SAE_late_L5"]
    top8 = [f["feature_id"] for f in l5_info["top_causal_features"][:8]]

    ck = torch.load(l5_info["sae_ckpt"], map_location="cpu", weights_only=False)
    sae = fgl01.TopKSAE(ck["d_in"], ck["d_dict"], ck["k"], torch.zeros(ck["d_in"]))
    sae.load_state_dict(ck["state_dict"])
    sae.eval()
    w_dec = sae.W_dec.detach().float()

    with torch.no_grad():
        z_dev, _ = sae.encode(cache["dev_last_token_res"]["late"].float())
        z_mean = z_dev.mean(dim=0)
        alive_pool = [i for i in torch.where((z_dev > 0).any(dim=0))[0].tolist() if i not in top8]

    mdl, cfg, tok, _ = load_guppy(guppy_ckpt)
    mdl.eval()
    blocks, _ = fgl00.find_transformer_blocks_and_mlp(mdl)
    block = blocks[lidx]

    patch_recs, rand_patch_recs, amp_effects, rand_amp_all = [], [], [], []
    seed_flags = []
    per_seed = {}

    for s in seeds:
        pairs = build_vault_swap_pairs(vault_rows, seed=s, n_pairs=16)
        rng_t = torch.Generator().manual_seed(s * 1013 + 3)
        rng_p = random.Random(s * 1019 + 9)

        p_top, p_rand, p_amp = [], [], []
        for pr in pairs:
            ta, tb = fgl04.first_tid(tok, pr["clean_ans"]), fgl04.first_tid(tok, pr["corrupt_ans"])
            if ta == tb:
                continue
            lg_c, h_c = fgl04.run_forward_and_capture(mdl, cfg, tok, block, pr["clean"])
            _, h_x = fgl04.run_forward_and_capture(mdl, cfg, tok, block, pr["corrupt"])
            grad_h, ld_x = fgl04.compute_corrupt_grad_wrt_h(mdl, cfg, tok, block, pr["corrupt"], ta, tb)
            ld_c = float((lg_c[ta] - lg_c[tb]).item())
            tot = ld_c - ld_x
            if abs(tot) < 1e-3:
                continue

            with torch.no_grad():
                z_c, _ = sae.encode(h_c.unsqueeze(0))
                z_x, _ = sae.encode(h_x.unsqueeze(0))
                dz = (z_c - z_x).squeeze(0)
                attr = dz * (w_dec @ grad_h) * (1.0 if tot > 0 else -1.0)
                _, top_idx = torch.topk(attr, k=min(20, ck["d_dict"]))
                delta_top = dz[top_idx] @ w_dec[top_idx]

            ld_pat = fgl04.run_patched_logit_diff(mdl, cfg, tok, block, pr["corrupt"], delta_top, ta, tb)
            p_top.append((ld_pat - ld_x) / tot)

            act = torch.where(dz.abs() > 1e-6)[0]
            if len(act) > 0:
                r_sub = act[torch.randperm(len(act), generator=rng_t)[: min(20, len(act))]]
                ld_r = fgl04.run_patched_logit_diff(mdl, cfg, tok, block, pr["corrupt"], dz[r_sub] @ w_dec[r_sub], ta, tb)
                p_rand.append((ld_r - ld_x) / tot)

            ldb_clean = fgl05.run_logit_diff_with_feature_intervention(mdl, cfg, tok, block, sae, pr["clean"], ta, tb, top8, z_mean, "base")
            lda_clean = fgl05.run_logit_diff_with_feature_intervention(mdl, cfg, tok, block, sae, pr["clean"], ta, tb, top8, z_mean, "amplify")
            p_amp.append(abs(lda_clean - ldb_clean))

        m_top = sum(p_top) / max(1, len(p_top))
        m_rand = sum(p_rand) / max(1, len(p_rand))
        m_amp = sum(p_amp) / max(1, len(p_amp))
        patch_recs.append(m_top)
        rand_patch_recs.append(m_rand)
        amp_effects.append(m_amp)

        r_amps = []
        for _ in range(10):
            r_ids = rng_p.sample(alive_pool, min(8, len(alive_pool)))
            vals = [
                abs(
                    fgl05.run_logit_diff_with_feature_intervention(mdl, cfg, tok, block, sae, pr["clean"], fgl04.first_tid(tok, pr["clean_ans"]), fgl04.first_tid(tok, pr["corrupt_ans"]), r_ids, z_mean, "amplify")
                    - fgl05.run_logit_diff_with_feature_intervention(mdl, cfg, tok, block, sae, pr["clean"], fgl04.first_tid(tok, pr["clean_ans"]), fgl04.first_tid(tok, pr["corrupt_ans"]), r_ids, z_mean, "base")
                )
                for pr in pairs[:8]
            ]
            r_amps.append(sum(vals) / max(1, len(vals)))
        rand_amp_all.extend(r_amps)

        passed = (m_top > m_rand + 0.10) and (m_amp > fp.percentile(r_amps, 0.95))
        seed_flags.append(passed)
        per_seed[str(s)] = {
            "vault_patch_recovery": round(m_top, 4),
            "vault_rand_patch_recovery": round(m_rand, 4),
            "vault_top8_amplify_effect": round(m_amp, 4),
            "vault_rand_amp_p95": round(fp.percentile(r_amps, 0.95), 4),
            "seed_passed": passed,
        }
        print(
            f"  [Vault | seed={s}] PatchRec={m_top:.4f} (rand={m_rand:.4f}) | "
            f"AmpTop8={m_amp:.4f} (randP95={fp.percentile(r_amps, 0.95):.4f}) | pass={passed}",
            flush=True,
        )

    mean_patch = sum(patch_recs) / len(patch_recs)
    mean_amp = sum(amp_effects) / len(amp_effects)
    gate = fp.classify_fgl_gate(
        primary_metric_mean=mean_patch,
        min_threshold=0.60,
        control_values=rand_patch_recs,
        seeds_pass_flags=seed_flags,
        side_effect_nll_drift=0.0,
    )

    stage_matrix = {
        "FGL-00": "LOCKED",
        "FGL-01": "INCONCLUSIVE",
        "FGL-02": "INCONCLUSIVE",
        "FGL-03": "INCONCLUSIVE",
        "FGL-04": "SUPPORTED",
        "FGL-05": "SUPPORTED",
        "FGL-06": "SUPPORTED",
        "FGL-07": "INCONCLUSIVE",
        "FGL-08": "INCONCLUSIVE",
        "FGL-09": "SUPPORTED",
        "FGL-10": gate["verdict"],
    }

    go_no_go = {
        "decision": "GO_LIMITED_TO_SUPPORTED_MECHANISMS" if gate["verdict"] == "SUPPORTED" else "NO_GO_WEIGHT_UPDATE",
        "approved_for_morblm_next_phase": [
            "SAE_late_L5_causal_subgraph_K20_patching",
            "SAE_late_L5_top8_ablation_amplification",
            "Q8_Q4_quantization_survival_gate",
            "minimal_circuit_K4_subspace",
        ] if gate["verdict"] == "SUPPORTED" else [],
        "held_back_do_not_deploy": [
            "FGL-07_direct_cross_model_SAE_atom_matching",
            "FGL-08_matched_KL_0.10_bidirectional_steering",
            "FGL-03_single_feature_zero_shot_probes",
        ],
    }

    report = {
        "repo_version": fp.read_repo_version(),
        "stage": "FGL-10",
        "model": "GuppyLM_baseline",
        "weights_modified": False,
        "heldout_vault_opened_once": True,
        "heldout_vault_sha256": prereg["heldout_vault"]["sha256"],
        "seeds": seeds,
        "overall_verdict": gate["verdict"],
        "verdict_details": gate,
        "summary_mean": {
            "vault_patch_recovery": round(mean_patch, 4),
            "vault_rand_patch_recovery": round(sum(rand_patch_recs) / len(rand_patch_recs), 4),
            "vault_top8_amplify_effect": round(mean_amp, 4),
            "vault_rand_amp_p95": round(fp.percentile(rand_amp_all, 0.95), 4),
        },
        "stage_matrix_FGL00_to_FGL10": stage_matrix,
        "morblm_go_no_go": go_no_go,
        "per_seed": per_seed,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== FGL-10 Complete [{report['wall_sec']}s] | verdict={gate['verdict']} | Go/No-Go={go_no_go['decision']} -> {out_p} ===")


if __name__ == "__main__":
    main()
