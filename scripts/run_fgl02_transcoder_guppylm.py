#!/usr/bin/env python3
"""
FGL-02: Sparse MLP Transcoder on Immutable GuppyLM_baseline (L4 mid & L5 late).
Decomposes MLP computation (mlp_in -> mlp_out) into sparse TopK features (384 -> 768 -> 384, k=32)
across 3 locked seeds [42, 137, 2026], comparing against:
  1) linear_mlp: optimal linear ridge map X_in -> Y_out
  2) shuffled_io: identical TopKTranscoder trained on permuted (X_in, Y_out) pairs
Measures val MLP-output R^2, dead-feature ratio, live Logit Recovery relative to mean-ablated MLP
(1 - KL(P_base || P_tc) / KL(P_base || P_mean_ablate)), and neutral NLL drift.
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


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


class TopKTranscoder(nn.Module):
    """Sparse MLP Transcoder mapping pre-MLP residual (norm2(x)) to MLP output delta."""

    def __init__(self, d_in: int, d_dict: int, d_out: int, k: int, x_mean: torch.Tensor, y_mean: torch.Tensor):
        super().__init__()
        self.d_in = d_in
        self.d_dict = d_dict
        self.d_out = d_out
        self.k = k
        self.register_buffer("x_mean", x_mean.detach().clone().float())
        self.register_buffer("y_mean", y_mean.detach().clone().float())

        self.W_enc = nn.Parameter(nn.functional.normalize(torch.randn(d_in, d_dict), dim=0) * 0.5)
        self.b_enc = nn.Parameter(torch.zeros(d_dict))
        self.W_dec = nn.Parameter(nn.functional.normalize(torch.randn(d_dict, d_out), dim=-1))
        self.b_dec = nn.Parameter(torch.zeros(d_out))

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        self.W_dec.data.copy_(nn.functional.normalize(self.W_dec.data, dim=-1))

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_c = x - self.x_mean
        pre = torch.relu(x_c @ self.W_enc + self.b_enc)
        top_v, top_i = torch.topk(pre, self.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, top_i, top_v)
        return z, pre

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.W_dec + self.b_dec + self.y_mean

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z, pre = self.encode(x)
        y_hat = self.decode(z)
        return y_hat, z, pre


def train_transcoder(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    d_dict: int,
    k: int,
    seed: int,
    epochs: int = 50,
    batch_size: int = 512,
    lr: float = 4e-3,
    shuffle_targets: bool = False,
) -> tuple[TopKTranscoder, dict]:
    set_seed(seed)
    y_fit = y_tr[torch.randperm(y_tr.shape[0])] if shuffle_targets else y_tr
    tc = TopKTranscoder(
        d_in=x_tr.shape[-1],
        d_dict=d_dict,
        d_out=y_tr.shape[-1],
        k=k,
        x_mean=x_tr.mean(dim=0),
        y_mean=y_fit.mean(dim=0),
    )
    opt = torch.optim.Adam(tc.parameters(), lr=lr)
    n_tr = x_tr.shape[0]
    steps_since_fire = torch.zeros(d_dict, dtype=torch.long)
    k_aux = min(64, d_dict // 4)

    tc.train()
    for _ep in range(epochs):
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = x_tr[idx], y_fit[idx]
            y_hat, z, pre = tc(xb)
            recon_loss = nn.functional.mse_loss(y_hat, yb)

            fired = (z > 0).any(dim=0)
            steps_since_fire = torch.where(fired, torch.zeros_like(steps_since_fire), steps_since_fire + 1)

            dead_mask = steps_since_fire > 10
            loss = recon_loss
            if dead_mask.any():
                ka = min(k_aux, int(dead_mask.sum().item()))
                pre_dead = pre.masked_fill(~dead_mask.unsqueeze(0), -1e9)
                av, ai = torch.topk(pre_dead, ka, dim=-1)
                av = torch.relu(av)
                z_aux = torch.zeros_like(pre)
                z_aux.scatter_(-1, ai, av)
                e_hat = z_aux @ tc.W_dec
                aux_loss = nn.functional.mse_loss(e_hat, (yb - y_hat).detach())
                loss = recon_loss + (1.0 / 32.0) * aux_loss

            opt.zero_grad()
            loss.backward()
            opt.step()
            tc.normalize_decoder()

    tc.eval()
    with torch.no_grad():
        y_va_hat, z_va, _ = tc(x_va)
        val_r2 = fgl01.r2_explained(y_va, y_va_hat)
        val_cos = float(nn.functional.cosine_similarity(y_va, y_va_hat, dim=-1).mean().item())
        dead_ratio = float(((z_va > 0).sum(dim=0) == 0).float().mean().item())

    return tc, {
        "val_r2": round(val_r2, 4),
        "val_cos": round(val_cos, 4),
        "dead_ratio": round(dead_ratio, 4),
    }


def fit_linear_mlp_control(x_tr: torch.Tensor, y_tr: torch.Tensor, x_va: torch.Tensor, y_va: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Exact Ridge linear approximation X_in -> Y_out."""
    n_tr, d_in = x_tr.shape
    ones = torch.ones(n_tr, 1)
    xa = torch.cat([x_tr, ones], dim=-1)
    eye = torch.eye(d_in + 1)
    eye[-1, -1] = 0.0
    w_aug = torch.linalg.solve(xa.T @ xa + 1e-2 * eye, xa.T @ y_tr)
    w_lin = w_aug[:-1]
    b_lin = w_aug[-1]
    y_hat = x_va @ w_lin + b_lin
    r2 = fgl01.r2_explained(y_va, y_hat)
    return w_lin, b_lin, round(r2, 4)


def run_live_mlp_eval(
    mdl: nn.Module,
    cfg,
    tok,
    mlp_mod: nn.Module,
    eval_texts: list[str],
    replace_fn=None,
) -> tuple[list[torch.Tensor], float]:
    handle = None
    if replace_fn is not None:
        def _hook(_m, inp, out):
            x_in = inp[0].float()
            rep = replace_fn(x_in)
            if isinstance(out, tuple):
                return (rep.to(out[0].dtype),) + out[1:]
            return rep.to(out.dtype)
        handle = mlp_mod.register_forward_hook(_hook)

    lgs = []
    nlls = []
    try:
        with torch.no_grad():
            for txt in eval_texts:
                ids = tok.encode(format_chatml(txt)).ids[-cfg.max_seq_len:]
                x = torch.tensor([ids], dtype=torch.long)
                out = mdl(x)
                lg = (out[0] if isinstance(out, tuple) else out)[0].detach().float()
                lgs.append(lg)
                if len(ids) >= 2:
                    nlls.append(float(nn.functional.cross_entropy(lg[:-1], x[0, 1:]).item()))
    finally:
        if handle is not None:
            handle.remove()
    return lgs, (sum(nlls) / max(1, len(nlls)))


def mean_kl_against_base(base_lgs: list[torch.Tensor], test_lgs: list[torch.Tensor]) -> float:
    kls = []
    for b_lg, t_lg in zip(base_lgs, test_lgs):
        p_b = torch.softmax(b_lg, dim=-1).clamp_min(1e-9)
        lp_b = p_b.log()
        lp_t = torch.log_softmax(t_lg, dim=-1)
        kls.append(float((p_b * (lp_b - lp_t)).sum(dim=-1).mean().item()))
    return sum(kls) / max(1, len(kls))


def main() -> None:
    parser = argparse.ArgumentParser(description="FGL-02 Sparse MLP Transcoder on GuppyLM_baseline")
    parser.add_argument("--expansion", type=int, default=2, help="Transcoder expansion factor (2 -> 768 features)")
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--out", default="reports/fgl/FGL02_Transcoder_GuppyLM.json")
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

    live_eval_texts = [r["text"] for r in dev_corpus[400:448]]
    neutral_texts = fgl01.NEUTRAL_EVAL_SENTS

    mdl, cfg, tok, _ = load_guppy(guppy_ckpt)
    mdl.eval()
    _, mlps = fgl00.find_transformer_blocks_and_mlp(mdl)

    gates = next(s["gates"] for s in prereg["stages_roadmap"] if s["id"] == "FGL-02")
    min_rec = float(gates["min_logit_recovery"])

    base_eval_lgs, _ = run_live_mlp_eval(mdl, cfg, tok, mlps[lmap["mid"]], live_eval_texts, replace_fn=None)
    _, base_neut_nll = run_live_mlp_eval(mdl, cfg, tok, mlps[lmap["mid"]], neutral_texts, replace_fn=None)

    layers_out = {}
    saved_ckpts = {}

    for lname in ("mid", "late"):
        lidx = lmap[lname]
        mlp_mod = mlps[lidx]
        assert mlp_mod is not None, f"Missing MLP module at layer {lidx}"

        x_all = cache["token_mlp_in_fp16"][lname].float()
        y_all = cache["token_mlp_out_fp16"][lname].float()
        sp = int(0.80 * x_all.shape[0])
        x_tr, x_va = x_all[:sp], x_all[sp:]
        y_tr, y_va = y_all[:sp], y_all[sp:]
        y_tr_mean = y_tr.mean(dim=0)

        print(f"\n=== FGL-02 MLP Transcoder Layer '{lname}' (L{lidx}) | train={x_tr.shape[0]}, val={x_va.shape[0]}, dict={d_dict}, k={args.k} ===", flush=True)

        # Reference denominator: mean-ablated MLP
        mean_lgs, _ = run_live_mlp_eval(
            mdl, cfg, tok, mlp_mod, live_eval_texts,
            replace_fn=lambda x, ym=y_tr_mean: ym.view(1, 1, -1).expand_as(x),
        )
        kl_mean_ablate = mean_kl_against_base(base_eval_lgs, mean_lgs)

        # Control 1: Linear MLP approximation
        w_lin, b_lin, lin_r2 = fit_linear_mlp_control(x_tr, y_tr, x_va, y_va)
        lin_lgs, _ = run_live_mlp_eval(
            mdl, cfg, tok, mlp_mod, live_eval_texts,
            replace_fn=lambda x, wl=w_lin, bl=b_lin: x @ wl + bl,
        )
        kl_lin = mean_kl_against_base(base_eval_lgs, lin_lgs)
        lin_rec = 1.0 - (kl_lin / max(kl_mean_ablate, 1e-8))
        print(f"  [Control linear_mlp] val_R2={lin_r2:.4f} | KL={kl_lin:.5f} (ablate_KL={kl_mean_ablate:.5f}) | logit_rec={lin_rec:.4f}", flush=True)

        per_seed = {}
        tc_r2s, tc_recs, tc_kls, tc_deads, tc_drifts = [], [], [], [], []
        shuf_r2s, shuf_recs = [], []
        seed_pass_flags = []
        best_tc, best_rec = None, -1e9

        for s in seeds:
            tc, m_tc = train_transcoder(x_tr, y_tr, x_va, y_va, d_dict=d_dict, k=args.k, seed=s, epochs=args.epochs, shuffle_targets=False)
            tc_lgs, _ = run_live_mlp_eval(mdl, cfg, tok, mlp_mod, live_eval_texts, replace_fn=lambda x, m=tc: m(x)[0])
            _, tc_neut_nll = run_live_mlp_eval(mdl, cfg, tok, mlp_mod, neutral_texts, replace_fn=lambda x, m=tc: m(x)[0])
            kl_tc = mean_kl_against_base(base_eval_lgs, tc_lgs)
            tc_rec = 1.0 - (kl_tc / max(kl_mean_ablate, 1e-8))
            nll_drift = abs(tc_neut_nll - base_neut_nll)

            # Control 2: Shuffled I/O Transcoder
            tc_shuf, m_shuf = train_transcoder(x_tr, y_tr, x_va, y_va, d_dict=d_dict, k=args.k, seed=s + 777, epochs=args.epochs, shuffle_targets=True)
            shuf_lgs, _ = run_live_mlp_eval(mdl, cfg, tok, mlp_mod, live_eval_texts, replace_fn=lambda x, m=tc_shuf: m(x)[0])
            kl_shuf = mean_kl_against_base(base_eval_lgs, shuf_lgs)
            shuf_rec = 1.0 - (kl_shuf / max(kl_mean_ablate, 1e-8))

            passed_seed = (
                tc_rec >= min_rec
                and tc_rec > lin_rec
                and tc_rec > shuf_rec
                and m_tc["val_r2"] > lin_r2
                and m_tc["val_r2"] > m_shuf["val_r2"]
            )
            seed_pass_flags.append(passed_seed)
            tc_r2s.append(m_tc["val_r2"])
            tc_recs.append(tc_rec)
            tc_kls.append(kl_tc)
            tc_deads.append(m_tc["dead_ratio"])
            tc_drifts.append(nll_drift)
            shuf_r2s.append(m_shuf["val_r2"])
            shuf_recs.append(shuf_rec)

            per_seed[str(s)] = {
                "transcoder_val_r2": m_tc["val_r2"],
                "transcoder_val_cos": m_tc["val_cos"],
                "transcoder_dead_ratio": m_tc["dead_ratio"],
                "transcoder_kl": round(kl_tc, 5),
                "transcoder_logit_recovery": round(tc_rec, 4),
                "neutral_nll_drift": round(nll_drift, 5),
                "shuffled_io_val_r2": m_shuf["val_r2"],
                "shuffled_io_logit_recovery": round(shuf_rec, 4),
                "seed_passed_all_gates": passed_seed,
            }
            if tc_rec > best_rec:
                best_rec = tc_rec
                best_tc = tc

            print(
                f"  [L{lidx} | seed={s}] R2={m_tc['val_r2']:.4f} (lin={lin_r2:.4f}, shuf={m_shuf['val_r2']:.4f}) | "
                f"dead={m_tc['dead_ratio']:.3f} | logit_rec={tc_rec:.4f} (lin={lin_rec:.4f}, shuf={shuf_rec:.4f}) | "
                f"KL={kl_tc:.5f} | nll_drift={nll_drift:.4f} | pass={passed_seed}",
                flush=True,
            )

        mean_rec = sum(tc_recs) / len(tc_recs)
        mean_r2 = sum(tc_r2s) / len(tc_r2s)
        mean_nll = sum(tc_drifts) / len(tc_drifts)

        gate = fp.classify_fgl_gate(
            primary_metric_mean=mean_rec,
            min_threshold=min_rec,
            control_values=[lin_rec] * len(seeds) + shuf_recs,
            seeds_pass_flags=seed_pass_flags,
            side_effect_nll_drift=mean_nll,
            max_nll_drift=0.30,
        )

        ckey = f"{lname}_L{lidx}_k{args.k}"
        ckpt_p = fp.FGL_CACHE_DIR / f"transcoder_guppylm_{ckey}.pt"
        torch.save(
            {
                "layer_name": lname,
                "layer_idx": lidx,
                "d_in": d_in,
                "d_dict": d_dict,
                "d_out": d_in,
                "k": args.k,
                "state_dict": best_tc.state_dict(),
                "best_logit_recovery": round(best_rec, 4),
            },
            ckpt_p,
        )
        saved_ckpts[ckey] = {"path": fp.portable_data_path(ckpt_p), "sha256": fp.sha256_file(ckpt_p)}

        layers_out[ckey] = {
            "layer_name": lname,
            "layer_idx": lidx,
            "d_in": d_in,
            "d_dict": d_dict,
            "k": args.k,
            "verdict": gate["verdict"],
            "verdict_details": gate,
            "summary_mean": {
                "val_r2": round(mean_r2, 4),
                "linear_mlp_val_r2": lin_r2,
                "shuffled_io_val_r2": round(sum(shuf_r2s) / len(shuf_r2s), 4),
                "logit_recovery": round(mean_rec, 4),
                "linear_mlp_logit_recovery": round(lin_rec, 4),
                "shuffled_io_logit_recovery": round(sum(shuf_recs) / len(shuf_recs), 4),
                "mean_ablate_kl": round(kl_mean_ablate, 5),
                "transcoder_kl": round(sum(tc_kls) / len(tc_kls), 5),
                "dead_ratio": round(sum(tc_deads) / len(tc_deads), 4),
                "neutral_nll_drift": round(mean_nll, 5),
            },
            "per_seed": per_seed,
        }
        print(f"  ==> [{ckey}] VERDICT = {gate['verdict']} | reasons={gate['reasons']}", flush=True)

    verdicts = [v["verdict"] for v in layers_out.values()]
    overall = "SUPPORTED" if "SUPPORTED" in verdicts else ("INCONCLUSIVE" if "INCONCLUSIVE" in verdicts else "FALSIFIED")

    report = {
        "repo_version": fp.read_repo_version(),
        "stage": "FGL-02",
        "model": "GuppyLM_baseline",
        "weights_modified": False,
        "heldout_vault_sealed": True,
        "seeds": seeds,
        "pre_registered_gates": gates,
        "overall_verdict": overall,
        "layers": layers_out,
        "saved_transcoder_checkpoints": saved_ckpts,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== FGL-02 Complete [{report['wall_sec']}s] | overall={overall} -> {out_p} ===")


if __name__ == "__main__":
    main()
