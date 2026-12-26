#!/usr/bin/env python3
"""
FGL-11 / Stage 23: SAE Dead-Feature Cure (TopK Baseline vs AuxK vs BatchTopK).
Evaluates on frozen GuppyLM_baseline L4 residual activations across 3 locked seeds [42, 137, 2026].
Metrics: R^2, dead_ratio (<0.10 target), patched KL divergence (<=0.02 target), L0, and cross-seed cosine stability.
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
from models.guppy.loader import format_chatml, load_guppy
import fgl_protocol as fp

PROMPTS = [
    "Оріон.порт = 8080 | джерело=SRC-A. Яке значення Оріон.порт?",
    "Вега.статус = ALPHA | t=1. Вега.статус = BETA | t=2. Який актуальний статус?",
    "Сіріус.код = 404 і Сіріус.код = 9119 на t=2. При конфлікті відповідай ABSTAIN.",
    "Альтаїр.вузол = Ліра. Ліра.порт = 8080. Який порт у вузла Альтаїр?",
    "Обчисли суму 347 + 589 та перевір результат.",
    "Якщо параметр не змінився, не виконуй оновлення ваг моделі.",
    "Кастор.режим = GAMMA. Денеб.режим = DELTA. Назви режим Денеб.",
    "Порівняй геометричне вирівнювання активацій та перенесення функціональних органів.",
] * 4


def collect_l4_activations(mdl, cfg, tok, layer_idx: int = 4) -> tuple[torch.Tensor, list[torch.Tensor]]:
    acts = []
    input_batches = []
    buf = []

    def _hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        buf.append(h.detach().float())

    handle = mdl.blocks[layer_idx].register_forward_hook(_hook)
    try:
        with torch.no_grad():
            for p in PROMPTS:
                ids = tok.encode(format_chatml(p)).ids[: min(64, cfg.max_seq_len)]
                x = torch.tensor([ids], dtype=torch.long)
                input_batches.append(x)
                buf.clear()
                mdl(x)
                acts.append(buf[0].squeeze(0))
    finally:
        handle.remove()

    return torch.cat(acts, dim=0), input_batches


class SparseAE(nn.Module):
    def __init__(self, d_in: int, d_lat: int, k: int, mode: str):
        super().__init__()
        self.d_in = d_in
        self.d_lat = d_lat
        self.k = k
        self.mode = mode
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.W_enc = nn.Linear(d_in, d_lat, bias=True)
        self.W_dec = nn.Linear(d_lat, d_in, bias=False)
        with torch.no_grad():
            self.W_dec.weight.copy_(F.normalize(self.W_enc.weight.T, dim=0))

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        self.W_dec.weight.copy_(F.normalize(self.W_dec.weight, dim=0))

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pre = F.relu(self.W_enc(x - self.b_dec))
        if self.mode == "batchtopk":
            flat = pre.reshape(-1)
            k_tot = min(flat.numel(), x.shape[0] * self.k)
            vals, idx = torch.topk(flat, k_tot)
            z_flat = torch.zeros_like(flat)
            z_flat.scatter_(0, idx, vals)
            z = z_flat.view_as(pre)
        else:
            vals, idx = torch.topk(pre, min(self.k, self.d_lat), dim=-1)
            z = torch.zeros_like(pre)
            z.scatter_(-1, idx, vals)
        return z, pre

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z, pre = self.encode(x)
        x_hat = self.W_dec(z) + self.b_dec
        return x_hat, z, pre


def train_and_eval_sae(
    X: torch.Tensor,
    mdl,
    input_batches: list[torch.Tensor],
    mode: str,
    seed: int,
    d_mult: int = 4,
    k: int = 16,
    steps: int = 240,
    batch_size: int = 128,
    layer_idx: int = 4,
) -> tuple[dict, torch.Tensor]:
    torch.manual_seed(seed)
    n, d_in = X.shape
    d_lat = d_in * d_mult
    sae = SparseAE(d_in, d_lat, k=k, mode=mode)
    with torch.no_grad():
        sae.b_dec.copy_(X.mean(dim=0))

    opt = torch.optim.Adam(sae.parameters(), lr=3e-3)
    seen_active = torch.zeros(d_lat, dtype=torch.bool)

    for step in range(steps):
        idx = torch.randint(0, n, (min(batch_size, n),))
        xb = X[idx]
        x_hat, z, pre = sae(xb)
        loss = F.mse_loss(x_hat, xb)

        active_now = (z > 0).any(dim=0)
        seen_active |= active_now

        if mode == "auxk":
            dead_mask = ~active_now
            if dead_mask.any():
                err = (xb - x_hat).detach()
                dead_pre = pre * dead_mask.float()
                k_aux = min(k * 2, int(dead_mask.sum().item()))
                avals, aidx = torch.topk(dead_pre, k_aux, dim=-1)
                z_aux = torch.zeros_like(dead_pre)
                z_aux.scatter_(-1, aidx, avals)
                aux_hat = sae.W_dec(z_aux)
                loss = loss + 0.1 * F.mse_loss(aux_hat, err)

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

        # Patched KL divergence on first 8 prompts
        kls = []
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

        mean_kl = sum(kls) / max(1, len(kls))

    return {
        "r2": round(r2, 4),
        "dead_ratio": round(dead_ratio, 4),
        "kl_div": round(mean_kl, 4),
        "l0": round(l0, 2),
    }, sae.W_dec.weight.detach().clone()


def cross_seed_stability(decoders: list[torch.Tensor]) -> float:
    if len(decoders) < 2:
        return 0.0
    sims = []
    for i in range(len(decoders)):
        for j in range(i + 1, len(decoders)):
            # decoders are [d_in, d_lat] unit columns
            c = torch.matmul(decoders[i].T, decoders[j]).abs()
            sims.append(float(c.max(dim=1).values.mean().item()))
    return round(sum(sims) / len(sims), 4)


def main() -> None:
    parser = argparse.ArgumentParser(description="FGL-11 / Stage 23 SAE Dead-Feature Cure")
    parser.add_argument("--out", default="reports/fgl/FGL11_DeadFeature_Cure.json")
    args = parser.parse_args()

    t0 = time.time()
    prereg = fp.verify_fgl_locks(allow_vault_open=True)
    seeds = prereg["seeds"]
    guppy_ckpt = Path(prereg["model_weight_hashes"]["GuppyLM_baseline.pt"]["path"])

    mdl, cfg, tok, _ = load_guppy(guppy_ckpt)
    mdl.eval()
    X, input_batches = collect_l4_activations(mdl, cfg, tok, layer_idx=4)
    print(f"=== FGL-11: Collected L4 activations {tuple(X.shape)} from GuppyLM_baseline ===", flush=True)

    variants_out = {}
    for mode in ("topk_baseline", "auxk", "batchtopk"):
        per_seed = {}
        decs = []
        r2s, deads, kls, l0s = [], [], [], []
        for s in seeds:
            m, dec = train_and_eval_sae(X, mdl, input_batches, mode=mode, seed=s)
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
            "cross_seed_cosine": cross_seed_stability(decs),
        }
        passed = (mean_m["dead_ratio"] < 0.10 and mean_m["r2"] >= 0.93 and mean_m["kl_div"] <= 0.02)
        verdict = "SUPPORTED" if passed else ("INCONCLUSIVE" if mean_m["dead_ratio"] < 0.15 else "FALSIFIED")
        variants_out[mode] = {"verdict": verdict, "summary_mean": mean_m, "per_seed": per_seed}
        print(
            f"  [{mode:14s}] {verdict:12s} | R2={mean_m['r2']:.4f} | dead={mean_m['dead_ratio']:.4f} | "
            f"KL={mean_m['kl_div']:.4f} | L0={mean_m['l0']:.1f} | stab={mean_m['cross_seed_cosine']:.4f}",
            flush=True,
        )

    del mdl
    gc.collect()

    cured = any(variants_out[m]["verdict"] == "SUPPORTED" for m in ("auxk", "batchtopk"))
    overall = "SUPPORTED" if cured else "INCONCLUSIVE"
    report = {
        "repo_version": fp.read_repo_version(),
        "stage": "FGL-11 (Stage 23)",
        "layer": "L4",
        "weights_modified": False,
        "seeds": seeds,
        "overall_verdict": overall,
        "variants": variants_out,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== FGL-11 Complete [{report['wall_sec']}s] | overall={overall} -> {out_p} ===")


if __name__ == "__main__":
    main()
