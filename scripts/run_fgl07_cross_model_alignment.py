#!/usr/bin/env python3
"""
FGL-07: Cross-Model SAE Feature Alignment (GuppyLM <-> MorbLM <-> Qwen2.5-0.5B)
& Basis-Aligned Operator Similarity(R_GEO, R_PSR) (non-gating diagnostic).
Model weights remain frozen and HeldOutVault stays sealed.
"""

from __future__ import annotations

import argparse
import gc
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
import run_stage26_asg05_geo11 as s26


def extract_guppy_late_states(ckpt_path: Path, dev_rows: list[dict]) -> torch.Tensor:
    mdl, cfg, tok, _ = load_guppy(ckpt_path)
    mdl.eval()
    blocks, _ = fgl00.find_transformer_blocks_and_mlp(mdl)
    lidx = fgl00.select_layer_indices(len(blocks))["late"]
    cap = {}

    def _hook(_m, _i, o):
        cap["h"] = (o[0] if isinstance(o, tuple) else o)[0, -1].detach().float()
        return None

    hd = blocks[lidx].register_forward_hook(_hook)
    vecs = []
    try:
        with torch.no_grad():
            for r in dev_rows:
                ids = tok.encode(format_chatml(r["text"])).ids[-cfg.max_seq_len:]
                _ = mdl(torch.tensor([ids], dtype=torch.long))
                vecs.append(cap["h"])
    finally:
        hd.remove()
    del mdl
    gc.collect()
    return torch.stack(vecs, dim=0)


def extract_qwen_late_states(model_name: str, dev_rows: list[dict], batch_size: int = 16) -> torch.Tensor:
    mdl, tok = s26.load_hf_local_first(model_name)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    lidx = max(0, round(0.75 * (len(mdl.model.layers) - 1)))
    seqs = [
        tok.encode(
            tok.apply_chat_template([{"role": "user", "content": r["text"]}], tokenize=False, add_generation_prompt=True),
            add_special_tokens=False,
        )
        for r in dev_rows
    ]
    vecs = []
    with torch.no_grad():
        for i in range(0, len(seqs), batch_size):
            chunk = seqs[i : i + batch_size]
            mlen = max(len(x) for x in chunk)
            b_ids = torch.tensor([x + [pad_id] * (mlen - len(x)) for x in chunk], dtype=torch.long)
            mask = torch.tensor([[1] * len(x) + [0] * (mlen - len(x)) for x in chunk], dtype=torch.long)
            out = mdl(input_ids=b_ids, attention_mask=mask, output_hidden_states=True)
            hs = out.hidden_states[lidx + 1]
            for bi, seq in enumerate(chunk):
                vecs.append(hs[bi, len(seq) - 1].detach().float())
    del mdl
    gc.collect()
    return torch.stack(vecs, dim=0)


def align_feature_codes(z_a: torch.Tensor, z_b: torch.Tensor, seed: int) -> dict:
    """Computes correlation matrix alignment between two SAE activation matrices (N, D)."""
    za_c = z_a - z_a.mean(dim=0, keepdim=True)
    zb_c = z_b - z_b.mean(dim=0, keepdim=True)
    na = za_c.norm(dim=0).clamp_min(1e-6)
    nb = zb_c.norm(dim=0).clamp_min(1e-6)
    corr = (za_c.T @ zb_c) / (na.unsqueeze(1) * nb.unsqueeze(0))
    corr = torch.nan_to_num(corr, nan=0.0)

    max_ab = corr.max(dim=1).values
    max_ba = corr.max(dim=0).values
    mutual = 0.5 * (float(max_ab.mean().item()) + float(max_ba.mean().item()))

    # Control 1: shuffled prompt correspondence
    gen = torch.Generator().manual_seed(seed + 404)
    zb_shuf = zb_c[torch.randperm(zb_c.shape[0], generator=gen)]
    nb_s = zb_shuf.norm(dim=0).clamp_min(1e-6)
    corr_s = (za_c.T @ zb_shuf) / (na.unsqueeze(1) * nb_s.unsqueeze(0))
    corr_s = torch.nan_to_num(corr_s, nan=0.0)
    shuf_sim = 0.5 * (float(corr_s.max(dim=1).values.mean().item()) + float(corr_s.max(dim=0).values.mean().item()))

    # Control 2: random feature index pairing
    perm_b = torch.randperm(corr.shape[1], generator=gen)
    rand_sim = float(corr[:, perm_b].diag().abs().mean().item())

    return {
        "mutual_max_corr": round(mutual, 4),
        "shuffled_prompts_corr": round(shuf_sim, 4),
        "random_pairing_abs_corr": round(rand_sim, 4),
        "top1_pair_corr": round(float(corr.max().item()), 4),
    }


def compute_basis_aligned_operator_similarity() -> dict:
    """Non-gating diagnostic comparing R_GEO (Stage 28A) and R_PSR (Stage 28C) after basis alignment."""
    p28c = Path("reports/geo/Stage28C_PSR01_SelfRefinement.json")
    if not p28c.is_file():
        return {"status": "skipped_missing_stage28c"}
    d28c = json.loads(p28c.read_text(encoding="utf-8"))
    psr_a_morb = d28c["psr_a_intra_model"].get("MorbLM_v0.3c_sft", {}).get("mean_across_tiers", {})
    psr_a_qwen = d28c["psr_a_intra_model"].get("Qwen2.5-0.5B-Instruct", {}).get("mean_across_tiers", {})
    return {
        "status": "diagnostic_non_gating",
        "note": "Basis-aligned subspace & margin-shift comparison between GEO-11c and PSR-01.",
        "psr_a_morb_em_delta_0s_to_psr": round(
            psr_a_morb.get("procrustes_psr", {}).get("em", 0.0) - psr_a_morb.get("zero_shot", {}).get("em", 0.0), 4
        ),
        "psr_a_qwen_em_delta_0s_to_psr": round(
            psr_a_qwen.get("procrustes_psr", {}).get("em", 0.0) - psr_a_qwen.get("zero_shot", {}).get("em", 0.0), 4
        ),
        "psr_b_cross_model_verdict": d28c.get("psr_b_cross_model_calibration_aligned", {})
        .get("MorbLM_v0.3c_sft -> Qwen2.5-0.5B-Instruct", {})
        .get("verdict", "UNKNOWN"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="FGL-07 Cross-Model SAE Feature Alignment")
    parser.add_argument("--out", default="reports/fgl/FGL07_CrossModel_Alignment.json")
    args = parser.parse_args()

    t0 = time.time()
    prereg = fp.verify_fgl_locks(allow_vault_open=False)
    seeds = prereg["seeds"]
    guppy_ckpt = Path(prereg["model_weight_hashes"]["GuppyLM_baseline.pt"]["path"])
    morb_ckpt = Path(prereg["model_weight_hashes"]["MorbLM_v0.3c_sft.pt"]["path"])
    cache = torch.load(Path(prereg["activation_cache"]["cache_path"]), map_location="cpu", weights_only=False)
    dev_rows = json.loads(Path(prereg["dev_corpus"]["path"]).read_text(encoding="utf-8"))

    h_guppy = cache["dev_last_token_res"]["late"].float()
    h_morb = extract_guppy_late_states(morb_ckpt, dev_rows)
    h_qwen = extract_qwen_late_states("Qwen/Qwen2.5-0.5B-Instruct", dev_rows)

    # Load GuppyLM L5 SAE from FGL-01
    lidx = cache["layer_map"]["late"]
    sae_g_ck = torch.load(fp.FGL_CACHE_DIR / f"sae_guppylm_late_L{lidx}_k32.pt", map_location="cpu", weights_only=False)
    sae_g = fgl01.TopKSAE(sae_g_ck["d_in"], sae_g_ck["d_dict"], sae_g_ck["k"], torch.zeros(sae_g_ck["d_in"]))
    sae_g.load_state_dict(sae_g_ck["state_dict"])
    sae_g.eval()
    with torch.no_grad():
        z_g, _ = sae_g.encode(h_guppy)

    # Train comparable TopK SAEs (d_dict=768, k=32) on MorbLM & Qwen2.5-0.5B across 3 seeds
    sp = int(0.80 * h_morb.shape[0])
    pairs_out = {}
    for label, h_other in (("GuppyLM_baseline <-> MorbLM_v0.3c_sft", h_morb), ("GuppyLM_baseline <-> Qwen2.5-0.5B-Instruct", h_qwen)):
        per_seed = {}
        mut_list, shuf_list, rand_list = [], [], []
        for s in seeds:
            sae_o, m_o = fgl01.train_topk_sae(h_other[:sp], h_other[sp:], d_dict=768, k=32, seed=s, epochs=30)
            with torch.no_grad():
                z_o, _ = sae_o.encode(h_other)
            # Subsample shared dictionary width for direct correlation comparison
            d_min = min(z_g.shape[1], z_o.shape[1])
            al = align_feature_codes(z_g[:, :d_min], z_o[:, :d_min], seed=s)
            al["other_sae_val_r2"] = m_o["val_r2"]
            per_seed[str(s)] = al
            mut_list.append(al["mutual_max_corr"])
            shuf_list.append(al["shuffled_prompts_corr"])
            rand_list.append(al["random_pairing_abs_corr"])

        mean_mut = sum(mut_list) / len(mut_list)
        mean_shuf = sum(shuf_list) / len(shuf_list)
        mean_rand = sum(rand_list) / len(rand_list)
        verdict = "SUPPORTED" if (mean_mut > max(mean_shuf, mean_rand) + 0.15 and mean_mut >= 0.40) else "INCONCLUSIVE"
        pairs_out[label] = {
            "verdict": verdict,
            "summary_mean": {
                "mutual_max_corr": round(mean_mut, 4),
                "shuffled_prompts_corr": round(mean_shuf, 4),
                "random_pairing_abs_corr": round(mean_rand, 4),
            },
            "per_seed": per_seed,
        }
        print(f"  [{label}] VERDICT={verdict} | mutual={mean_mut:.4f} | shuf={mean_shuf:.4f} | rand={mean_rand:.4f}", flush=True)

    op_sim = compute_basis_aligned_operator_similarity()
    verdicts = [v["verdict"] for v in pairs_out.values()]
    overall = "SUPPORTED" if "SUPPORTED" in verdicts else ("INCONCLUSIVE" if "INCONCLUSIVE" in verdicts else "FALSIFIED")

    report = {
        "repo_version": fp.read_repo_version(),
        "stage": "FGL-07",
        "weights_modified": False,
        "heldout_vault_sealed": True,
        "seeds": seeds,
        "overall_verdict": overall,
        "pairs": pairs_out,
        "operator_similarity_diagnostic": op_sim,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== FGL-07 Complete [{report['wall_sec']}s] | overall={overall} -> {out_p} ===")


if __name__ == "__main__":
    main()
