#!/usr/bin/env python3
"""Builds and saves the lightweight MorbLM v1.0 runtime bundle (Stage 14.4 organ + Socket + Stage 15b View Adapter)."""

import json
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import load_guppy
from scripts.run_fgl01_sae import SparseAutoencoder
from scripts.run_mem10_blind_benchmark import build_blind_suite
from scripts.run_stage14_2_feature_to_organ import ExtractedFeatureOrgan, fit_organ
from scripts.run_stage14_3_cross_model_transfer import fit_socket
from scripts.run_stage14_4_organ_compiler import compile_spec, extract_texts_acts
from scripts.run_stage15_predictive_geometry import build_view_triplets, extract_reps


def main() -> None:
    t0 = time.time()
    guppy_p = Path("/home/bromidze/CGE_DATA/models/GuppyLM/GuppyLM_baseline.pt")
    morb_p = Path("/home/bromidze/CGE_DATA/validated_models/MorbLM_v0.4b_sft.pt")
    sae_p = Path("/home/bromidze/CGE_DATA/validated_models/FGL01_sae_guppy_L5_4x.pt")
    out_p = Path("/home/bromidze/CGE_DATA/validated_models/MorbLM_v1_0_bundle.pt")

    guppy, cfg, tok, *_ = load_guppy(str(guppy_p))
    morb, _, _, *_ = load_guppy(str(morb_p))
    for m in (guppy, morb):
        for p in m.parameters():
            p.requires_grad_(False)
        m.eval()

    ckpt = torch.load(str(sae_p), map_location="cpu", weights_only=False)
    layer_idx = int(ckpt["layer"])
    sae = SparseAutoencoder(d_model=int(ckpt["d_model"]), expansion=int(ckpt["expansion"]))
    sae.load_state_dict(ckpt["state_dict"])
    sae.eval()

    # 1. Stage 14.4 compiled ABSTAIN organ + MorbLM -> GuppyLM Socket
    abstain_cats = {"insufficient_evidence", "contested_conflict"}
    tr = build_blind_suite(n_per_cat=20, seed=202601)
    tr_texts = [it["user_msg"] for it in tr]
    y_tr = torch.tensor([1 if it["category"] in abstain_cats else 0 for it in tr], dtype=torch.long)

    xg_tr, _ = extract_texts_acts(guppy, tr_texts, tok, cfg, layer_idx)
    xm_tr, _ = extract_texts_acts(morb, tr_texts, tok, cfg, layer_idx)

    with torch.no_grad():
        _, z_tr = sae(xg_tr)
        diff = z_tr[y_tr == 1].mean(dim=0) - z_tr[y_tr == 0].mean(dim=0)
        fids = torch.topk(diff, k=5).indices.tolist() + torch.topk(-diff, k=5).indices.tolist()

    organ = ExtractedFeatureOrgan(sae.b_dec.data, sae.encoder.weight.data[fids], sae.encoder.bias.data[fids])
    fit_organ(organ, xg_tr, y_tr, seed=42)
    spec_str = compile_spec("mem10_abstain", fids, organ)
    sock_morb = fit_socket(xm_tr, xg_tr, seed=42)

    # 2. Stage 15b Contrastive View Adapter (384 -> 64) on frozen MorbLM_v0.4b L5
    trips = build_view_triplets(n=80, seed=202601)
    ra = extract_reps(morb, [t["anchor"] for t in trips], tok, cfg, layer_idx)
    rg = extract_reps(morb, [t["good"] for t in trips], tok, cfg, layer_idx)
    rb = extract_reps(morb, [t["bad"] for t in trips], tok, cfg, layer_idx)

    torch.manual_seed(42)
    view_adapter = nn.Linear(cfg.d_model, 64)
    opt = torch.optim.AdamW(view_adapter.parameters(), lr=1e-2, weight_decay=1e-3)
    for _ in range(200):
        opt.zero_grad()
        za, zg, zb = F.normalize(view_adapter(ra), dim=-1), F.normalize(view_adapter(rg), dim=-1), F.normalize(view_adapter(rb), dim=-1)
        cos_g, cos_b = (za * zg).sum(dim=-1), (za * zb).sum(dim=-1)
        ((1.0 - cos_g).mean() + F.relu(cos_b - cos_g + 0.4).mean()).backward()
        opt.step()
    view_adapter.eval()

    bundle = {
        "version": "MorbLM_v1.0",
        "layer": layer_idx,
        "d_model": cfg.d_model,
        "stage14_4_spec": spec_str,
        "sae_b_dec": sae.b_dec.detach().cpu(),
        "sae_w_rows": sae.encoder.weight.detach().cpu()[fids],
        "sae_b_rows": sae.encoder.bias.detach().cpu()[fids],
        "socket_morb_state": sock_morb.state_dict(),
        "view_adapter_state": view_adapter.state_dict(),
    }
    torch.save(bundle, out_p)
    kb = out_p.stat().st_size / 1024.0
    print(f"Saved {out_p} ({kb:.1f} KB) in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
