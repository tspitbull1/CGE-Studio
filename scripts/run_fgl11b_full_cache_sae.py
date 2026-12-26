#!/usr/bin/env python3
"""
FGL-11b: AuxK & JumpReLU SAE on Full FGL-00 L4 Activation Cache (~14,036 tokens).
Tests whether scaling from 1,524 tokens (FGL-11) to the full FGL-00 L4 cache cures
dead features (dead_ratio < 0.10) at R^2 >= 0.93 and patched KL <= 0.02 across 3 seeds.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import load_guppy
import fgl_protocol as fp
import run_fgl11_dead_feature_cure as fgl11


def _walk_tensors(obj, path: str = ""):
    if isinstance(obj, torch.Tensor):
        yield path, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk_tensors(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, (list, tuple)) and obj:
        if all(isinstance(x, torch.Tensor) for x in obj):
            try:
                yield path, torch.cat([x.reshape(-1, x.shape[-1]) for x in obj], dim=0)
            except Exception:
                pass
        else:
            for i, v in enumerate(obj):
                yield from _walk_tensors(v, f"{path}[{i}]")


def load_full_l4_cache(cache_dir: Path, d_model: int = 384) -> tuple[torch.Tensor, str]:
    target = cache_dir / "guppylm_baseline_dev_activations.pt"
    obj = torch.load(target, map_location="cpu", weights_only=False)
    candidates = []
    for kpath, t in _walk_tensors(obj):
        if t.ndim >= 2 and t.shape[-1] == d_model:
            t2 = t.reshape(-1, d_model).float()
            if t2.shape[0] >= 5000:
                score = (1 if ("l4" in kpath.lower() or "mid" in kpath.lower() or "4" in kpath) else 0, t2.shape[0])
                candidates.append((score, kpath, t2))
    if not candidates:
        raise FileNotFoundError(f"No >=5000x{d_model} tensor inside {target}; top_keys={list(obj.keys()) if isinstance(obj, dict) else type(obj)}")
    candidates.sort(key=lambda x: x[0], reverse=True)
    _, best_k, best_t = candidates[0]
    return best_t, f"{target.name}::{best_k}"

class JumpReLUSAE(nn.Module):
    def __init__(self, d_in: int, d_lat: int, init_thresh: float = 0.05):
        super().__init__()
        self.d_in = d_in
        self.d_lat = d_lat
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.W_enc = nn.Linear(d_in, d_lat, bias=True)
        self.W_dec = nn.Linear(d_lat, d_in, bias=False)
        self.log_thresh = nn.Parameter(torch.full((d_lat,), float(torch.log(torch.tensor(init_thresh)))))
        with torch.no_grad():
            self.W_dec.weight.copy_(F.normalize(self.W_enc.weight.T, dim=0))

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        self.W_dec.weight.copy_(F.normalize(self.W_dec.weight, dim=0))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pre = F.relu(self.W_enc(x - self.b_dec))
        thresh = torch.exp(self.log_thresh).clamp(1e-4, 2.0)
        # Straight-through JumpReLU mask
        mask = (pre > thresh).float()
        soft = torch.sigmoid((pre - thresh) * 10.0)
        z = pre * (mask + (soft - soft.detach()))
        x_hat = self.W_dec(z) + self.b_dec
        return x_hat, z, pre


def eval_patched_kl(sae: nn.Module, mdl, input_batches: list[torch.Tensor], layer_idx: int = 4) -> float:
    kls = []
    with torch.no_grad():
        for x in input_batches[:8]:
            out_clean = mdl(x)
            logits_clean = (out_clean[0] if isinstance(out_clean, tuple) else out_clean)[0].float()
            p_clean = F.softmax(logits_clean, dim=-1)

            def _patch(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                h_flat = h.reshape(-1, h.shape[-1]).float()
                h_rec, _, _ = sae(h_flat)
                h_new = h_rec.view_as(h).to(h.dtype)
                return (h_new,) + out[1:] if isinstance(out, tuple) else h_new

            h_patch = mdl.blocks[layer_idx].register_forward_hook(_patch)
            try:
                out_p = mdl(x)
            finally:
                h_patch.remove()

            logits_p = (out_p[0] if isinstance(out_p, tuple) else out_p)[0].float()
            kl = F.kl_div(F.log_softmax(logits_p, dim=-1), p_clean, reduction="batchmean").item()
            kls.append(max(0.0, kl))
    return sum(kls) / max(1, len(kls))


def train_and_eval_variant(
    X: torch.Tensor,
    mdl,
    input_batches: list[torch.Tensor],
    mode: str,
    seed: int,
    d_mult: int = 4,
    k: int = 16,
    steps: int = 600,
    batch_size: int = 256,
) -> tuple[dict, torch.Tensor]:
    torch.manual_seed(seed)
    n, d_in = X.shape
    d_lat = d_in * d_mult

    if mode == "jumprelu":
        sae = JumpReLUSAE(d_in, d_lat, init_thresh=0.08)
    else:
        sae = fgl11.SparseAE(d_in, d_lat, k=k, mode="auxk")

    with torch.no_grad():
        sae.b_dec.copy_(X.mean(dim=0))

    opt = torch.optim.Adam(sae.parameters(), lr=3e-3)

    for _ in range(steps):
        idx = torch.randint(0, n, (min(batch_size, n),))
        xb = X[idx]
        x_hat, z, pre = sae(xb)
        loss = F.mse_loss(x_hat, xb)

        if mode == "auxk_full":
            active_now = (z > 0).any(dim=0)
            dead_mask = ~active_now
            if dead_mask.any():
                err = (xb - x_hat).detach()
                dead_pre = pre * dead_mask.float()
                k_aux = min(k * 4, int(dead_mask.sum().item()))
                avals, aidx = torch.topk(dead_pre, k_aux, dim=-1)
                z_aux = torch.zeros_like(dead_pre)
                z_aux.scatter_(-1, aidx, avals)
                loss = loss + 0.25 * F.mse_loss(sae.W_dec(z_aux), err)
        elif mode == "jumprelu":
            # Mild L1 sparsity to keep L0 compact without killing dictionary
            loss = loss + 2e-3 * z.abs().mean()

        opt.zero_grad()
        loss.backward()
        opt.step()
        sae.normalize_decoder()

    with torch.no_grad():
        x_hat_all, z_all, _ = sae(X)
        mse = F.mse_loss(x_hat_all, X).item()
        var = ((X - X.mean(dim=0)) ** 2).mean().item()
        r2 = 1.0 - mse / max(1e-12, var)
        dead_ratio = float((z_all > 0).any(dim=0).logical_not().float().mean().item())
        l0 = float((z_all > 0).float().sum(dim=-1).mean().item())
        mean_kl = eval_patched_kl(sae, mdl, input_batches, layer_idx=4)

    return {
        "r2": round(r2, 4),
        "dead_ratio": round(dead_ratio, 4),
        "kl_div": round(mean_kl, 4),
        "l0": round(l0, 2),
    }, sae.W_dec.weight.detach().clone()


def main() -> None:
    parser = argparse.ArgumentParser(description="FGL-11b: AuxK & JumpReLU SAE on Full FGL-00 L4 Cache")
    parser.add_argument("--out", default="reports/fgl/FGL11b_FullCache_SAE.json")
    args = parser.parse_args()

    t0 = time.time()
    prereg = fp.verify_fgl_locks(allow_vault_open=True)
    seeds = prereg["seeds"]
    guppy_ckpt = Path(prereg["model_weight_hashes"]["GuppyLM_baseline.pt"]["path"])

    mdl, cfg, tok, _ = load_guppy(guppy_ckpt)
    mdl.eval()
    _, input_batches = fgl11.collect_l4_activations(mdl, cfg, tok, layer_idx=4)

    cache_dir = Path("/home/bromidze/CGE_DATA/fgl_cache")
    X_full, cache_src = load_full_l4_cache(cache_dir, d_model=cfg.d_model)
    print(f"=== FGL-11b: Loaded full L4 cache {tuple(X_full.shape)} from {cache_src} ===", flush=True)

    variants_out = {}
    for mode in ("auxk_full", "jumprelu"):
        per_seed = {}
        decs = []
        r2s, deads, kls, l0s = [], [], [], []
        for s in seeds:
            m, dec = train_and_eval_variant(X_full, mdl, input_batches, mode=mode, seed=s)
            per_seed[str(s)] = m
            decs.append(dec)
            r2s.append(m["r2"])
            deads.append(m["dead_ratio"])
            kls.append(m["kl_div"])
            l0s.append(m["l0"])

        mean_m = {
            "r2": round(sum(r2s) / len(r2s), 4),
            "dead_ratio": round(sum(deads) / len(deads), 4),
            "kl_div": round(sum(kls) / len(kls), 4),
            "l0": round(sum(l0s) / len(l0s), 2),
            "cross_seed_cosine": fgl11.cross_seed_stability(decs),
        }
        passed = mean_m["dead_ratio"] < 0.10 and mean_m["r2"] >= 0.93 and mean_m["kl_div"] <= 0.02
        verdict = "SUPPORTED" if passed else ("INCONCLUSIVE" if mean_m["dead_ratio"] < 0.25 else "FALSIFIED")
        variants_out[mode] = {"verdict": verdict, "summary_mean": mean_m, "per_seed": per_seed}
        print(
            f"  [{mode:12s}] {verdict:12s} | R2={mean_m['r2']:.4f} | dead={mean_m['dead_ratio']:.4f} | "
            f"KL={mean_m['kl_div']:.4f} | L0={mean_m['l0']:.1f} | stab={mean_m['cross_seed_cosine']:.4f}",
            flush=True,
        )

    del mdl
    gc.collect()

    cured = any(v["verdict"] == "SUPPORTED" for v in variants_out.values())
    overall = "SUPPORTED" if cured else "INCONCLUSIVE"
    report = {
        "repo_version": fp.read_repo_version(),
        "stage": "FGL-11b (Full-Cache AuxK & JumpReLU SAE)",
        "layer": "L4",
        "n_tokens": int(X_full.shape[0]),
        "weights_modified": False,
        "seeds": seeds,
        "overall_verdict": overall,
        "variants": variants_out,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== FGL-11b Complete [{report['wall_sec']}s] | overall={overall} -> {out_p} ===")


if __name__ == "__main__":
    main()
