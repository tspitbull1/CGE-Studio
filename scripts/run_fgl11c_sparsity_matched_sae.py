#!/usr/bin/env python3
"""
FGL-11c (P1): Sparsity-Matched SAE (TopK vs AuxK vs JumpReLU at L0 <= 32).
Fixes the unfair L0=209.8 vs L0=15.8 comparison from FGL-11b by enforcing
a strict sparsity budget (mean_l0 <= 32.0) across all three SAE variants
on frozen MorbLM_v0.3c_sft L4 activations (3 locked seeds [42, 137, 2026]).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from models.guppy.loader import load_guppy
import fgl_protocol as fp
import run_stage20_portable_organ_transfer2 as s20
import run_stage29_mem_gold_leakage_audit as s29

MAX_L0_BUDGET = 32.0
TARGET_K = 24


def extract_l4_token_activations(mdl, cfg, tok, prompts: list[str]) -> torch.Tensor:
    """Extracts all token activations from layer 4 of frozen MorbLM without modifying weights."""
    chunks = []
    block = mdl.blocks[4] if hasattr(mdl, "blocks") else mdl.transformer.h[4]

    def hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        chunks.append(h.detach().float().reshape(-1, h.shape[-1]).cpu())

    handle = block.register_forward_hook(hook)
    try:
        max_len = getattr(cfg, "max_seq_len", 128)
        with torch.no_grad():
            for p in prompts:
                enc = tok.encode(p); ids = (enc.ids if hasattr(enc, "ids") else list(enc))[:max_len]
                if not ids:
                    continue
                x = torch.tensor([ids], dtype=torch.long)
                mdl(x)
    finally:
        handle.remove()
    return torch.cat(chunks, dim=0)


def calibrate_jumprelu_threshold(pre_acts: torch.Tensor, target_l0: float = 24.0) -> float:
    """Finds a scalar threshold theta such that mean(pre_acts > theta) <= target_l0."""
    n_tok, d_dict = pre_acts.shape
    frac = min(0.99, max(1e-4, target_l0 / float(d_dict)))
    flat = pre_acts.reshape(-1)
    k_idx = max(1, int(round((1.0 - frac) * flat.numel())))
    k_idx = min(flat.numel(), k_idx)
    theta = float(torch.kthvalue(flat, k_idx).values.item())
    return max(0.0, theta)


class SparseAutoencoder(nn.Module):
    def __init__(self, d_in: int, d_dict: int):
        super().__init__()
        self.enc = nn.Linear(d_in, d_dict)
        self.dec = nn.Linear(d_dict, d_in, bias=False)
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        with torch.no_grad():
            self.dec.weight.copy_(F.normalize(self.dec.weight, dim=0))

    def normalize_decoder(self) -> None:
        with torch.no_grad():
            self.dec.weight.copy_(F.normalize(self.dec.weight, dim=0))

    def encode_pre(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.enc(x - self.b_dec))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec(z) + self.b_dec


def apply_topk(pre: torch.Tensor, k: int) -> torch.Tensor:
    vals, idx = torch.topk(pre, k=k, dim=-1)
    z = torch.zeros_like(pre)
    z.scatter_(-1, idx, vals)
    return z


def train_and_eval_variant(
    X_tr: torch.Tensor,
    X_ev: torch.Tensor,
    variant: str,
    seed: int,
    d_dict: int = 1024,
    steps: int = 180,
    batch_size: int = 256,
) -> dict:
    torch.manual_seed(seed)
    d_in = X_tr.shape[1]
    sae = SparseAutoencoder(d_in=d_in, d_dict=d_dict)
    opt = torch.optim.AdamW(sae.parameters(), lr=3e-3, weight_decay=1e-4)

    n_tr = X_tr.shape[0]
    fired_counts = torch.zeros(d_dict, dtype=torch.long)
    theta = 0.25

    for step in range(steps):
        idx = torch.randint(0, n_tr, (min(batch_size, n_tr),))
        xb = X_tr[idx]
        pre = sae.encode_pre(xb)

        if variant == "topk_baseline":
            z = apply_topk(pre, TARGET_K)
            x_hat = sae.decode(z)
            loss = F.mse_loss(x_hat, xb)
        elif variant == "auxk_sae":
            z = apply_topk(pre, TARGET_K)
            x_hat = sae.decode(z)
            recon_loss = F.mse_loss(x_hat, xb)
            fired_counts += (z > 0).sum(dim=0)
            dead_mask = (fired_counts == 0)
            if dead_mask.any() and step >= 10:
                res = (xb - x_hat).detach()
                pre_dead = pre * dead_mask.float().unsqueeze(0)
                k_aux = min(64, int(dead_mask.sum().item()))
                z_aux = apply_topk(pre_dead, k_aux)
                aux_loss = F.mse_loss(sae.dec(z_aux), res)
            else:
                aux_loss = torch.tensor(0.0)
            loss = recon_loss + 0.05 * aux_loss
        elif variant == "jumprelu_l0_matched":
            if step % 15 == 0:
                with torch.no_grad():
                    theta = calibrate_jumprelu_threshold(pre, target_l0=float(TARGET_K))
            mask = (pre > theta).float()
            # Straight-through estimator for JumpReLU gate
            z = pre * mask + (pre - pre.detach()) * 0.1
            x_hat = sae.decode(z)
            loss = F.mse_loss(x_hat, xb) + 1e-3 * pre.mean()
        else:
            raise ValueError(f"Unknown variant: {variant}")

        opt.zero_grad()
        loss.backward()
        opt.step()
        sae.normalize_decoder()

    # Final evaluation on held-out split (calibrate theta strictly on X_tr, never X_ev)
    with torch.no_grad():
        if variant == "jumprelu_l0_matched":
            pre_tr_final = sae.encode_pre(X_tr)
            theta = calibrate_jumprelu_threshold(pre_tr_final, target_l0=float(TARGET_K))
        pre_ev = sae.encode_pre(X_ev)
        if variant == "jumprelu_l0_matched":
            z_ev = pre_ev * (pre_ev > theta).float()
        else:
            z_ev = apply_topk(pre_ev, TARGET_K)
        x_hat_ev = sae.decode(z_ev)

        mean_l0 = float((z_ev > 0).float().sum(dim=-1).mean().item())
        dead_ratio = float(((z_ev > 0).sum(dim=0) == 0).float().mean().item())
        mse = float(F.mse_loss(x_hat_ev, X_ev).item())
        var = float(X_ev.var().item()) + 1e-8
        r2 = max(0.0, 1.0 - mse / var)

    return {
        "mean_l0": round(mean_l0, 2),
        "dead_ratio": round(dead_ratio, 4),
        "r2": round(r2, 4),
        "sparsity_matched": mean_l0 <= MAX_L0_BUDGET,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="FGL-11c (P1): Sparsity-Matched SAE (L0 <= 32)")
    parser.add_argument("--out", default="reports/fgl/FGL11c_Sparsity_Matched_SAE.json")
    args = parser.parse_args()

    t0 = time.time()
    prereg = fp.verify_fgl_locks(allow_vault_open=True)
    seeds = prereg["seeds"]

    ckpt = Path(prereg["model_weight_hashes"]["MorbLM_v0.3c_sft.pt"]["path"])
    mdl, cfg, tok, _ = load_guppy(ckpt)
    mdl.eval()

    prompts, _ = s20.build_dataset(seed=1103, n_per_class=120)
    X_all = extract_l4_token_activations(mdl, cfg, tok, prompts)
    del mdl
    gc.collect()

    n = X_all.shape[0]
    split = int(n * 0.8)
    mu = X_all[:split].mean(dim=0, keepdim=True)
    sd = X_all[:split].std(dim=0, keepdim=True) + 1e-6
    X_tr = (X_all[:split] - mu) / sd
    X_ev = (X_all[split:] - mu) / sd

    variants = ("topk_baseline", "auxk_sae", "jumprelu_l0_matched")
    results = {}
    any_supported = False

    for v in variants:
        runs = [train_and_eval_variant(X_tr, X_ev, v, s) for s in seeds]
        mean_l0 = round(float(np.mean([r["mean_l0"] for r in runs])), 2)
        dead_ratio = round(float(np.mean([r["dead_ratio"] for r in runs])), 4)
        r2 = round(float(np.mean([r["r2"] for r in runs])), 4)
        matched = bool(mean_l0 <= MAX_L0_BUDGET)
        if matched and dead_ratio < 0.10 and r2 >= 0.90:
            any_supported = True
        results[v] = {
            "mean_l0": mean_l0,
            "dead_ratio": dead_ratio,
            "r2": r2,
            "sparsity_matched": matched,
        }
        print(
            f"  [{v:20s}] L0={mean_l0:5.2f} (<=32: {matched}) | dead_ratio={dead_ratio:.4f} | R2={r2:.4f}",
            flush=True,
        )

    verdict = "SUPPORTED" if any_supported else "INCONCLUSIVE"
    report = {
        "repo_version": fp.read_repo_version(),
        "stage": "FGL-11c (Sparsity-Matched SAE — TopK vs AuxK vs JumpReLU at L0 <= 32)",
        "weights_modified": False,
        "max_l0_budget": MAX_L0_BUDGET,
        "n_tokens_total": int(n),
        "seeds": seeds,
        "provenance": {
            "git_commit": s29._git_commit(),
            "script_sha256": s29._sha256_file(Path(__file__).resolve()),
            "reference_model": "MorbLM_v0.3c_sft.pt",
        },
        "overall_verdict": verdict,
        "variants": results,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== FGL-11c Complete [{report['wall_sec']}s] | overall={verdict} -> {out_p} ===")


if __name__ == "__main__":
    main()
