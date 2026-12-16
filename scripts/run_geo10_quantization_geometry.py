#!/usr/bin/env python3
"""
GEO-10 (Stage 25) — Quantization Geometry:
Compares FP32, Q4, Q2, Ternary, and Ternary + Orthogonal Basis Rotation (block Walsh-Hadamard)
across GuppyLM (reference), MorbLM_v0.3c_sft, and Qwen2.5-0.5B-Instruct.
Measures weight error, hidden-state CKA vs FP32, Procrustes distance, survival of frozen FP32
decision boundaries (MEM-10 & ASG-04 Fact-Swap), and output logit drift (argmax agreement & KL).
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy
import run_asg04_relational_jet as asg04
import run_geo09_cross_model_invariance as geo09
import run_mem10_blind_benchmark as mem10


def hadamard_matrix(n: int, device=None, dtype=torch.float32) -> torch.Tensor:
    h = torch.tensor([[1.0]], device=device, dtype=dtype)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0) / math.sqrt(2.0)
    return h


def largest_pow2_divisor(n: int, cap: int = 64) -> int:
    b = 1
    while (b * 2) <= cap and (n % (b * 2) == 0):
        b *= 2
    return b


def quantize_weight_tensor(w: torch.Tensor, regime: str) -> torch.Tensor:
    if regime == "FP32":
        return w.clone()

    if regime == "Q4":
        scale = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
        q = torch.clamp(torch.round(w / scale), -7, 7)
        return q * scale

    if regime == "Q2":
        # 4-level symmetric mid-riser quantization: {-1.5, -0.5, +0.5, +1.5}
        scale = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 1.5
        q = torch.clamp(torch.floor(w / scale) + 0.5, -1.5, 1.5)
        return q * scale

    if regime == "Ternary":
        # Absmean BitNet-style ternary {-1, 0, +1}
        gamma = w.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
        q = torch.clamp(torch.round(w / gamma), -1.0, 1.0)
        return q * gamma

    if regime == "Ternary_Rotated":
        # Orthogonal block Walsh-Hadamard basis rotation -> Ternary -> inverse rotation
        out_f, in_f = w.shape
        b = largest_pow2_divisor(in_f, cap=64)
        if b <= 1:
            return quantize_weight_tensor(w, "Ternary")
        h = hadamard_matrix(b, device=w.device, dtype=w.dtype)
        w_blk = w.view(out_f, in_f // b, b)
        w_rot = torch.matmul(w_blk, h).view(out_f, in_f)
        gamma = w_rot.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
        q_rot = torch.clamp(torch.round(w_rot / gamma), -1.0, 1.0) * gamma
        w_rec = torch.matmul(q_rot.view(out_f, in_f // b, b), h).view(out_f, in_f)
        return w_rec

    raise ValueError(f"Unknown quantization regime: {regime}")


def get_quantizable_linears(mdl: nn.Module) -> list[tuple[str, nn.Linear]]:
    layers = []
    for name, mod in mdl.named_modules():
        if isinstance(mod, nn.Linear):
            low = name.lower()
            if any(k in low for k in ("lm_head", "embed")) or mod.out_features >= 8000:
                continue
            layers.append((name, mod))
    return layers


def apply_quant_regime(linears: list[tuple[str, nn.Linear]], backup: dict[str, torch.Tensor], regime: str) -> float:
    rel_errs = []
    with torch.no_grad():
        for name, mod in linears:
            w0 = backup[name]
            wq = quantize_weight_tensor(w0, regime)
            mod.weight.copy_(wq)
            err = float((torch.linalg.norm(wq - w0) / torch.linalg.norm(w0).clamp_min(1e-8)).item())
            rel_errs.append(err)
    return sum(rel_errs) / max(1, len(rel_errs))


def procrustes_rel_dist(x_ref: torch.Tensor, x_q: torch.Tensor, k_dim: int = 24) -> float:
    k = min(k_dim, x_ref.shape[0] - 1, x_ref.shape[1])
    mu_r, br = geo09.fit_pca_basis(x_ref, k)
    mu_q, bq = geo09.fit_pca_basis(x_q, k)
    zr = (x_ref - mu_r) @ br
    zq = (x_q - mu_q) @ bq
    zr = zr / torch.linalg.norm(zr).clamp_min(1e-8)
    zq = zq / torch.linalg.norm(zq).clamp_min(1e-8)
    u, _, vh = torch.linalg.svd(zq.T @ zr, full_matrices=False)
    r = u @ vh
    return float(torch.linalg.norm(zq @ r - zr).item())


def extract_model_states_and_logits(
    mtype: str,
    mdl: nn.Module,
    tok,
    cfg,
    texts: list[str],
    batch_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (mid_late_hidden [N, D], last_token_logits [N, V])."""
    if mtype == "guppy":
        block_list, best_len = None, 0
        for _, mod in mdl.named_modules():
            if isinstance(mod, nn.ModuleList) and len(mod) > best_len:
                best_len = len(mod)
                block_list = mod
        target_idx = max(0, round(0.70 * (best_len - 1)))
        captured = []
        handle = block_list[target_idx].register_forward_hook(
            lambda _m, _i, o: captured.append((o[0] if isinstance(o, tuple) else o)[0, -1].detach())
        )
        hs_list, lg_list = [], []
        try:
            with torch.no_grad():
                for txt in texts:
                    ids = tok.encode(format_chatml(txt)).ids[-cfg.max_seq_len:]
                    captured.clear()
                    out = mdl(torch.tensor([ids], dtype=torch.long))
                    logits = out[0] if isinstance(out, tuple) else out
                    hs_list.append(captured[-1].float())
                    lg_list.append(logits[0, -1].detach().float())
        finally:
            handle.remove()
        return torch.stack(hs_list, dim=0), torch.stack(lg_list, dim=0)

    # Qwen batched
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    encoded = []
    for txt in texts:
        p = tok.apply_chat_template(
            [{"role": "system", "content": mem10.SYS_MSG}, {"role": "user", "content": txt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        encoded.append(tok.encode(p, add_special_tokens=False))

    hs_list, lg_list = [], []
    with torch.no_grad():
        for i in range(0, len(encoded), batch_size):
            chunk = encoded[i : i + batch_size]
            max_len = max(len(x) for x in chunk)
            b_ids = torch.tensor([x + [pad_id] * (max_len - len(x)) for x in chunk], dtype=torch.long)
            mask = torch.tensor([[1] * len(x) + [0] * (max_len - len(x)) for x in chunk], dtype=torch.long)
            out = mdl(input_ids=b_ids, attention_mask=mask, output_hidden_states=True)
            t_layer = round(0.75 * (len(out.hidden_states) - 1))
            h_sel = out.hidden_states[t_layer]
            for b_idx, seq in enumerate(chunk):
                li = len(seq) - 1
                hs_list.append(h_sel[b_idx, li].detach().float())
                lg_list.append(out.logits[b_idx, li].detach().float())
    return torch.stack(hs_list, dim=0), torch.stack(lg_list, dim=0)


def eval_model_quantization(
    mlabel: str,
    mtype: str,
    ref,
    tasks: dict[str, dict],
) -> dict:
    print(f"Loading {mlabel} for GEO-10 quantization sweep...", flush=True)
    if mtype == "guppy":
        mdl, cfg, tok, _ = load_guppy(ref)
    else:
        tok = AutoTokenizer.from_pretrained(ref)
        mdl = AutoModelForCausalLM.from_pretrained(ref, dtype=torch.float32)
        cfg = None
    mdl.eval()

    linears = get_quantizable_linears(mdl)
    backup = {name: mod.weight.detach().clone() for name, mod in linears}

    # Pre-unpack texts & labels
    mem_tr_txt = [x[0] for x in tasks["MEM10_ValueVsAbstain"]["train"]]
    mem_ho_txt = [x[0] for x in tasks["MEM10_ValueVsAbstain"]["heldout"]]
    mem_y_tr = torch.tensor([x[1] for x in tasks["MEM10_ValueVsAbstain"]["train"]], dtype=torch.long)
    mem_y_ho = torch.tensor([x[1] for x in tasks["MEM10_ValueVsAbstain"]["heldout"]], dtype=torch.long)

    sw_tr_txt = [x[0] for x in tasks["ASG04_SymmetricFactSwap"]["train"]]
    sw_ho_txt = [x[0] for x in tasks["ASG04_SymmetricFactSwap"]["heldout"]]
    sw_y_tr = torch.tensor([x[1] for x in tasks["ASG04_SymmetricFactSwap"]["train"]], dtype=torch.long)
    sw_y_ho = torch.tensor([x[1] for x in tasks["ASG04_SymmetricFactSwap"]["heldout"]], dtype=torch.long)

    # Fit frozen FP32 geometry & decision boundaries on train
    h_mem_tr_fp, _ = extract_model_states_and_logits(mtype, mdl, tok, cfg, mem_tr_txt)
    h_mem_ho_fp, lg_mem_ho_fp = extract_model_states_and_logits(mtype, mdl, tok, cfg, mem_ho_txt)
    h_sw_tr_fp, _ = extract_model_states_and_logits(mtype, mdl, tok, cfg, sw_tr_txt)
    h_sw_ho_fp, lg_sw_ho_fp = extract_model_states_and_logits(mtype, mdl, tok, cfg, sw_ho_txt)

    mu_m = h_mem_tr_fp.mean(dim=0, keepdim=True)
    sd_m = h_mem_tr_fp.std(dim=0, keepdim=True).clamp_min(1e-5)
    clf_mem_fp = geo09.fit_linear_classifier((h_mem_tr_fp - mu_m) / sd_m, mem_y_tr, seed=42)

    mu_s = h_sw_tr_fp.mean(dim=0, keepdim=True)
    sd_s = h_sw_tr_fp.std(dim=0, keepdim=True).clamp_min(1e-5)
    clf_sw_fp = geo09.fit_linear_classifier((h_sw_tr_fp - mu_s) / sd_s, sw_y_tr, seed=42)

    p_mem_fp = torch.softmax(lg_mem_ho_fp, dim=-1).clamp_min(1e-9)
    top_mem_fp = lg_mem_ho_fp.argmax(dim=-1)

    regimes = ["FP32", "Q4", "Q2", "Ternary", "Ternary_Rotated"]
    out_regimes = {}

    for reg in regimes:
        w_err = apply_quant_regime(linears, backup, reg)
        h_mem_ho_q, lg_mem_ho_q = extract_model_states_and_logits(mtype, mdl, tok, cfg, mem_ho_txt)
        h_sw_ho_q, _ = extract_model_states_and_logits(mtype, mdl, tok, cfg, sw_ho_txt)

        cka_mem = geo09.linear_cka(h_mem_ho_fp, h_mem_ho_q)
        cka_sw = geo09.linear_cka(h_sw_ho_fp, h_sw_ho_q)
        proc_dist = procrustes_rel_dist(h_mem_ho_fp, h_mem_ho_q, k_dim=24)

        with torch.no_grad():
            mem_bal = geo09.balanced_acc(mem_y_ho, clf_mem_fp((h_mem_ho_q - mu_m) / sd_m).argmax(dim=-1))
            sw_bal = geo09.balanced_acc(sw_y_ho, clf_sw_fp((h_sw_ho_q - mu_s) / sd_s).argmax(dim=-1))
            p_mem_q = torch.softmax(lg_mem_ho_q, dim=-1).clamp_min(1e-9)
            kl_div = float((p_mem_fp * (p_mem_fp.log() - p_mem_q.log())).sum(dim=-1).mean().item())
            argmax_agree = float((lg_mem_ho_q.argmax(dim=-1) == top_mem_fp).float().mean().item())

        out_regimes[reg] = {
            "weight_rel_err": round(w_err, 4),
            "cka_mem10": round(cka_mem, 4),
            "cka_factswap": round(cka_sw, 4),
            "procrustes_dist": round(proc_dist, 4),
            "fp32_boundary_mem10_bal": round(mem_bal, 4),
            "fp32_boundary_factswap_bal": round(sw_bal, 4),
            "logit_argmax_agree": round(argmax_agree, 4),
            "logit_kl_div": round(kl_div, 4),
        }
        print(
            f"  [{mlabel} | {reg:15s}] w_err={w_err:.3f} | CKA={cka_mem:.4f} | "
            f"MEM_bal={mem_bal:.4f} | Swap_bal={sw_bal:.4f} | agree={argmax_agree:.4f} | KL={kl_div:.3f}",
            flush=True,
        )

    # Restore FP32 weights cleanly
    apply_quant_regime(linears, backup, "FP32")
    return {"quantized_linear_layers": len(linears), "regimes": out_regimes}


def main() -> None:
    parser = argparse.ArgumentParser(description="GEO-10 Quantization Geometry Benchmark")
    parser.add_argument("--out", default="reports/geo/Stage25_GEO10_QuantizationGeometry.json")
    args = parser.parse_args()

    t0 = time.time()
    tasks = geo09.build_two_tasks(seed=42)
    local_models = mem10.find_local_guppy_models()
    model_specs = [(lbl, "guppy", ckpt) for lbl, ckpt in local_models]
    model_specs.append(("Qwen2.5-0.5B-Instruct", "qwen", "Qwen/Qwen2.5-0.5B-Instruct"))

    models_out = {}
    for mlabel, mtype, ref in model_specs:
        models_out[mlabel] = eval_model_quantization(mlabel, mtype, ref, tasks)

    report = {
        "repo_version": "v1.23.0",
        "version": "geo-10.0",
        "regimes": ["FP32", "Q4", "Q2", "Ternary", "Ternary_Rotated"],
        "models": models_out,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== Stage 25: GEO-10 Quantization Geometry Summary [{report['wall_sec']}s] ===")
    for mlabel, mres in models_out.items():
        print(f"\n[{mlabel}] ({mres['quantized_linear_layers']} linear layers quantized)")
        print("| Режим | Weight Err | CKA (`MEM10` / `Swap`) | Procrustes Dist | Frozen FP32 Boundary (`MEM10` / `Swap`) | Logit Agree / `KL` |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for reg, r in mres["regimes"].items():
            print(
                f"| **{reg}** | `{r['weight_rel_err']}` | `{r['cka_mem10']}` / `{r['cka_factswap']}` | "
                f"`{r['procrustes_dist']}` | **`{r['fp32_boundary_mem10_bal']}` / `{r['fp32_boundary_factswap_bal']}`** | "
                f"`{r['logit_argmax_agree']}` / `{r['logit_kl_div']}` |"
            )
    print(f"\nSaved report: {out_p}")


if __name__ == "__main__":
    main()
