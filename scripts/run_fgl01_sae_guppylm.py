#!/usr/bin/env python3
"""
FGL-01: TopK Sparse Autoencoder (SAE) Discovery on Immutable GuppyLM_baseline.
Trains TopK SAEs (384 -> 1536, 4x overcomplete) on L4 (mid) and L5 (late) residual
streams for k in {16, 32} across 3 locked seeds [42, 137, 2026], comparing against:
  1) PCA(k) linear subspace baseline at the same active dimensionality k
  2) random_dict(k) frozen random 4x dictionary control (scale-matched on train)
Measures val Variance Explained (R^2), dead-feature ratio, live full-sequence &
decision-token reconstruction KL on unseen dev prompts, and neutral NLL drift.
Model weights remain strictly frozen and HeldOutVault stays sealed.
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
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy
import fgl_protocol as fp
import run_fgl00_setup as fgl00

NEUTRAL_EVAL_SENTS = [
    "Київ розташований на берегах Дніпра і має давню історію.",
    "Вода замерзає при нулі градусів Цельсія за нормального тиску.",
    "Програмування вимагає уважності до логіки та перевірки помилок.",
    "Бібліотека зберігає тисячі книжок та історичних архівів.",
    "Сонячна система складається із Сонця та восьми великих планет.",
    "Ранковий поїзд прибув на центральний вокзал точно за розкладом.",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def r2_explained(x_true: torch.Tensor, x_hat: torch.Tensor) -> float:
    mse = float(((x_true - x_hat) ** 2).sum().item())
    var = float(((x_true - x_true.mean(dim=0, keepdim=True)) ** 2).sum().item())
    return 1.0 - (mse / max(var, 1e-12))


class TopKSAE(nn.Module):
    """TopK Sparse Autoencoder with centered residual input and unit-norm decoder atoms."""

    def __init__(self, d_in: int, d_dict: int, k: int, x_mean: torch.Tensor):
        super().__init__()
        self.d_in = d_in
        self.d_dict = d_dict
        self.k = k
        self.register_buffer("x_mean", x_mean.detach().clone().float())

        w_init = nn.functional.normalize(torch.randn(d_dict, d_in), dim=-1)
        self.W_dec = nn.Parameter(w_init.clone())       # (d_dict, d_in)
        self.W_enc = nn.Parameter(w_init.T.clone())     # (d_in, d_dict)
        self.b_enc = nn.Parameter(torch.zeros(d_dict))
        self.b_dec = nn.Parameter(torch.zeros(d_in))

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        self.W_dec.data.copy_(nn.functional.normalize(self.W_dec.data, dim=-1))

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_c = x - self.x_mean - self.b_dec
        pre = torch.relu(x_c @ self.W_enc + self.b_enc)
        top_v, top_i = torch.topk(pre, self.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, top_i, top_v)
        return z, pre

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.W_dec + self.b_dec + self.x_mean

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z, pre = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z, pre


def train_topk_sae(
    x_tr: torch.Tensor,
    x_va: torch.Tensor,
    d_dict: int,
    k: int,
    seed: int,
    epochs: int = 45,
    batch_size: int = 512,
    lr: float = 4e-3,
) -> tuple[TopKSAE, dict]:
    set_seed(seed)
    d_in = x_tr.shape[-1]
    x_mean = x_tr.mean(dim=0)
    sae = TopKSAE(d_in=d_in, d_dict=d_dict, k=k, x_mean=x_mean)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)

    n_tr = x_tr.shape[0]
    steps_since_fire = torch.zeros(d_dict, dtype=torch.long)
    k_aux = min(64, d_dict // 4)

    sae.train()
    for ep in range(epochs):
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, batch_size):
            xb = x_tr[perm[i : i + batch_size]]
            x_hat, z, pre = sae(xb)
            recon_loss = nn.functional.mse_loss(x_hat, xb)

            fired = (z > 0).any(dim=0)
            steps_since_fire = torch.where(fired, torch.zeros_like(steps_since_fire), steps_since_fire + 1)

            # OpenAI Gao et al. auxk loss to revive dead latents without distorting sparsity
            dead_mask = steps_since_fire > 12
            loss = recon_loss
            if dead_mask.any():
                n_dead = int(dead_mask.sum().item())
                ka = min(k_aux, n_dead)
                pre_dead = pre.masked_fill(~dead_mask.unsqueeze(0), -1e9)
                av, ai = torch.topk(pre_dead, ka, dim=-1)
                av = torch.relu(av)
                z_aux = torch.zeros_like(pre)
                z_aux.scatter_(-1, ai, av)
                e_target = (xb - x_hat).detach()
                e_hat = z_aux @ sae.W_dec
                aux_loss = nn.functional.mse_loss(e_hat, e_target)
                loss = recon_loss + (1.0 / 32.0) * aux_loss

            opt.zero_grad()
            loss.backward()
            opt.step()
            sae.normalize_decoder()

    sae.eval()
    with torch.no_grad():
        va_hat, va_z, _ = sae(x_va)
        val_r2 = r2_explained(x_va, va_hat)
        val_mse = float(nn.functional.mse_loss(va_hat, x_va).item())
        fire_counts = (va_z > 0).sum(dim=0)
        dead_ratio = float((fire_counts == 0).float().mean().item())
        mean_l0 = float((va_z > 0).sum(dim=-1).float().mean().item())
        cos_sim = float(nn.functional.cosine_similarity(x_va, va_hat, dim=-1).mean().item())

    metrics = {
        "val_r2": round(val_r2, 4),
        "val_mse": round(val_mse, 6),
        "val_cos": round(cos_sim, 4),
        "dead_ratio": round(dead_ratio, 4),
        "mean_l0": round(mean_l0, 2),
    }
    return sae, metrics


def eval_pca_and_random_controls(x_tr: torch.Tensor, x_va: torch.Tensor, d_dict: int, k: int, seed: int) -> dict:
    mu = x_tr.mean(dim=0, keepdim=True)
    x_tr_c = x_tr - mu
    x_va_c = x_va - mu

    # Control 1: PCA(k) optimal linear subspace of identical active dimension k
    _, _, vh = torch.linalg.svd(x_tr_c, full_matrices=False)
    basis = vh[:k].T
    pca_hat = mu + (x_va_c @ basis) @ basis.T
    pca_r2 = r2_explained(x_va, pca_hat)

    # Control 2: Frozen random 4x dictionary with TopK + train-fitted optimal global gain
    set_seed(seed + 909)
    w_rand = nn.functional.normalize(torch.randn(d_dict, x_tr.shape[-1]), dim=-1)

    def rand_proj(xc: torch.Tensor) -> torch.Tensor:
        pre = torch.relu(xc @ w_rand.T)
        tv, ti = torch.topk(pre, k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, ti, tv)
        return z @ w_rand

    tr_y = rand_proj(x_tr_c)
    gain = float((x_tr_c * tr_y).sum().item() / max(float((tr_y * tr_y).sum().item()), 1e-12))
    va_y = rand_proj(x_va_c) * gain + mu
    rand_r2 = r2_explained(x_va, va_y)

    return {
        "pca_k_val_r2": round(pca_r2, 4),
        "random_dict_val_r2": round(rand_r2, 4),
    }


def eval_live_sae_kl_and_neutral_drift(
    mdl: nn.Module,
    cfg,
    tok,
    block: nn.Module,
    sae: TopKSAE,
    eval_texts: list[str],
) -> dict:
    """Replaces residual stream at block with SAE reconstruction and measures KL & neutral NLL drift."""
    sae.eval()

    def run_logits_and_nll(texts: list[str], use_sae: bool) -> tuple[list[torch.Tensor], list[float]]:
        handle = None
        if use_sae:
            def _hook(_m, _i, o):
                if isinstance(o, tuple):
                    h = o[0]
                    h_rec, _, _ = sae(h.float())
                    return (h_rec.to(h.dtype),) + o[1:]
                h_rec, _, _ = sae(o.float())
                return h_rec.to(o.dtype)
            handle = block.register_forward_hook(_hook)

        lg_list, nll_list = [], []
        try:
            with torch.no_grad():
                for txt in texts:
                    ids = tok.encode(format_chatml(txt)).ids[-cfg.max_seq_len:]
                    x = torch.tensor([ids], dtype=torch.long)
                    out = mdl(x)
                    lg = (out[0] if isinstance(out, tuple) else out)[0].detach().float()
                    lg_list.append(lg)
                    if len(ids) >= 2:
                        nll = float(nn.functional.cross_entropy(lg[:-1], x[0, 1:]).item())
                        nll_list.append(nll)
        finally:
            if handle is not None:
                handle.remove()
        return lg_list, nll_list

    base_lgs, _ = run_logits_and_nll(eval_texts, use_sae=False)
    sae_lgs, _ = run_logits_and_nll(eval_texts, use_sae=True)

    full_kls, last_kls = [], []
    for b_lg, s_lg in zip(base_lgs, sae_lgs):
        p_b = torch.softmax(b_lg, dim=-1).clamp_min(1e-9)
        lp_b = p_b.log()
        lp_s = torch.log_softmax(s_lg, dim=-1)
        kl_seq = (p_b * (lp_b - lp_s)).sum(dim=-1)
        full_kls.append(float(kl_seq.mean().item()))
        last_kls.append(float(kl_seq[-1].item()))

    _, neut_base = run_logits_and_nll(NEUTRAL_EVAL_SENTS, use_sae=False)
    _, neut_sae = run_logits_and_nll(NEUTRAL_EVAL_SENTS, use_sae=True)
    base_nll = sum(neut_base) / max(1, len(neut_base))
    sae_nll = sum(neut_sae) / max(1, len(neut_sae))

    return {
        "recon_kl_full_seq": round(sum(full_kls) / max(1, len(full_kls)), 5),
        "recon_kl_last_token": round(sum(last_kls) / max(1, len(last_kls)), 5),
        "neutral_nll_base": round(base_nll, 4),
        "neutral_nll_sae": round(sae_nll, 4),
        "neutral_nll_drift": round(abs(sae_nll - base_nll), 5),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="FGL-01 TopK SAE on GuppyLM_baseline")
    parser.add_argument("--expansion", type=int, default=4, help="Dictionary expansion factor (4 -> 1536 features)")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--out", default="reports/fgl/FGL01_SAE_GuppyLM.json")
    args = parser.parse_args()

    t0 = time.time()
    prereg = fp.verify_fgl_locks(allow_vault_open=False)
    seeds = prereg["seeds"]
    guppy_ckpt = fp.resolve_data_path(prereg["model_weight_hashes"]["GuppyLM_baseline.pt"]["path"])
    cache_pt = fp.resolve_data_path(prereg["activation_cache"]["cache_path"])
    dev_corpus = json.loads(fp.resolve_data_path(prereg["dev_corpus"]["path"]).read_text(encoding="utf-8"))

    cache = torch.load(cache_pt, map_location="cpu", weights_only=False)
    lmap = cache["layer_map"]
    d_in = int(cache["hidden_dim"])
    d_dict = d_in * args.expansion

    # Unseen tail of DEV prompts (last 20% of dev_corpus) for live KL check
    live_eval_texts = [r["text"] for r in dev_corpus[400:448]]

    mdl, cfg, tok, _ = load_guppy(guppy_ckpt)
    mdl.eval()
    blocks, _ = fgl00.find_transformer_blocks_and_mlp(mdl)

    # Gates from pre-registration
    gates = next(s["gates"] for s in prereg["stages_roadmap"] if s["id"] == "FGL-01")
    min_r2 = float(gates["min_r2"])
    max_dead = float(gates["max_dead_ratio"])
    max_kl = float(gates["max_recon_kl"])

    configs_out = {}
    saved_checkpoints = {}

    for lname in ("mid", "late"):
        lidx = lmap[lname]
        x_all = cache["token_res_fp16"][lname].float()
        split_idx = int(0.80 * x_all.shape[0])
        x_tr, x_va = x_all[:split_idx], x_all[split_idx:]
        print(f"\n=== FGL-01 Layer '{lname}' (L{lidx}) | train={x_tr.shape[0]}, val={x_va.shape[0]}, dict={d_dict} ===", flush=True)

        for k in (16, 32):
            ckey = f"{lname}_L{lidx}_k{k}"
            per_seed = {}
            r2_vals, dead_vals, kl_vals, nll_drifts = [], [], [], []
            pca_ctrls, rand_ctrls = [], []
            seed_pass_flags = []
            best_sae, best_r2 = None, -1e9

            for s in seeds:
                sae, m_tr = train_topk_sae(x_tr, x_va, d_dict=d_dict, k=k, seed=s, epochs=args.epochs)
                ctrls = eval_pca_and_random_controls(x_tr, x_va, d_dict=d_dict, k=k, seed=s)
                live = eval_live_sae_kl_and_neutral_drift(mdl, cfg, tok, blocks[lidx], sae, live_eval_texts)

                passed_seed = (
                    m_tr["val_r2"] >= min_r2
                    and m_tr["val_r2"] > ctrls["random_dict_val_r2"]
                    and m_tr["val_r2"] > ctrls["pca_k_val_r2"]
                    and m_tr["dead_ratio"] <= max_dead
                    and live["recon_kl_full_seq"] <= max_kl
                )
                seed_pass_flags.append(passed_seed)
                r2_vals.append(m_tr["val_r2"])
                dead_vals.append(m_tr["dead_ratio"])
                kl_vals.append(live["recon_kl_full_seq"])
                nll_drifts.append(live["neutral_nll_drift"])
                pca_ctrls.append(ctrls["pca_k_val_r2"])
                rand_ctrls.append(ctrls["random_dict_val_r2"])

                per_seed[str(s)] = {**m_tr, **ctrls, **live, "seed_passed_all_gates": passed_seed}
                if m_tr["val_r2"] > best_r2:
                    best_r2 = m_tr["val_r2"]
                    best_sae = sae

                print(
                    f"  [{ckey} | seed={s}] R2={m_tr['val_r2']:.4f} (PCA={ctrls['pca_k_val_r2']:.4f}, Rand={ctrls['random_dict_val_r2']:.4f}) | "
                    f"dead={m_tr['dead_ratio']:.3f} | KL_full={live['recon_kl_full_seq']:.4f} (last={live['recon_kl_last_token']:.4f}) | "
                    f"nll_drift={live['neutral_nll_drift']:.4f} | pass={passed_seed}",
                    flush=True,
                )

            mean_r2 = sum(r2_vals) / len(r2_vals)
            mean_dead = sum(dead_vals) / len(dead_vals)
            mean_kl = sum(kl_vals) / len(kl_vals)
            mean_nll = sum(nll_drifts) / len(nll_drifts)
            mean_pca = sum(pca_ctrls) / len(pca_ctrls)
            mean_rand = sum(rand_ctrls) / len(rand_ctrls)

            gate_res = fp.classify_fgl_gate(
                primary_metric_mean=mean_r2,
                min_threshold=min_r2,
                control_values=pca_ctrls + rand_ctrls,
                seeds_pass_flags=seed_pass_flags,
                side_effect_nll_drift=mean_nll,
                max_nll_drift=0.30,
            )
            # Enforce explicit dead-feature and KL pre-registered ceilings
            if gate_res["verdict"] == "SUPPORTED" and (mean_dead > max_dead or mean_kl > max_kl):
                gate_res["verdict"] = "INCONCLUSIVE"
                gate_res["reasons"].append(f"dead_or_kl_exceeded (dead={mean_dead:.4f}, kl={mean_kl:.4f})")

            # Persist best trained SAE checkpoint outside git for FGL-03..FGL-09
            sae_path = fp.FGL_CACHE_DIR / f"sae_guppylm_{ckey}.pt"
            torch.save(
                {
                    "layer_name": lname,
                    "layer_idx": lidx,
                    "d_in": d_in,
                    "d_dict": d_dict,
                    "k": k,
                    "state_dict": best_sae.state_dict(),
                    "best_val_r2": best_r2,
                },
                sae_path,
            )
            saved_checkpoints[ckey] = {"path": fp.portable_data_path(sae_path), "sha256": fp.sha256_file(sae_path)}

            configs_out[ckey] = {
                "layer_name": lname,
                "layer_idx": lidx,
                "d_in": d_in,
                "d_dict": d_dict,
                "k": k,
                "verdict": gate_res["verdict"],
                "verdict_details": gate_res,
                "summary_mean": {
                    "val_r2": round(mean_r2, 4),
                    "pca_k_val_r2": round(mean_pca, 4),
                    "random_dict_val_r2": round(mean_rand, 4),
                    "dead_ratio": round(mean_dead, 4),
                    "recon_kl_full_seq": round(mean_kl, 5),
                    "neutral_nll_drift": round(mean_nll, 5),
                },
                "per_seed": per_seed,
            }
            print(f"  ==> [{ckey}] VERDICT = {gate_res['verdict']} | reasons={gate_res['reasons']}", flush=True)

    verdicts = [v["verdict"] for v in configs_out.values()]
    overall_verdict = (
        "SUPPORTED" if "SUPPORTED" in verdicts
        else ("INCONCLUSIVE" if "INCONCLUSIVE" in verdicts else "FALSIFIED")
    )

    report = {
        "repo_version": fp.read_repo_version(),
        "stage": "FGL-01",
        "model": "GuppyLM_baseline",
        "weights_modified": False,
        "heldout_vault_sealed": True,
        "seeds": seeds,
        "pre_registered_gates": gates,
        "overall_verdict": overall_verdict,
        "configs": configs_out,
        "saved_sae_checkpoints": saved_checkpoints,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== FGL-01 Complete [{report['wall_sec']}s] | overall={overall_verdict} -> {out_p} ===")


if __name__ == "__main__":
    main()
