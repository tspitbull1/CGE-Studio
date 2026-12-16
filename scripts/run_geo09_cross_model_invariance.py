#!/usr/bin/env python3
"""
GEO-09 (Stage 24) — Cross-Model Geometry & Decision-Boundary Transfer:
Compares Linear CKA, Orthogonal Procrustes, QP (Ridge-constrained quadratic alignment),
and Random Orthogonal controls across pairs:
  GuppyLM -> MorbLM_v0.3c, GuppyLM -> Qwen2.5-0.5B, MorbLM_v0.3c -> Qwen2.5-0.5B,
  and Qwen2.5-0.5B -> Qwen2.5-1.5B
across 3 relative depths (early, mid, late) and 2 independent tasks (MEM-10 & ASG-04 Fact-Swap).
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
import run_mem10_blind_benchmark as mem10


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def balanced_acc(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    pos = (y_true == 1)
    neg = (y_true == 0)
    tpr = float((y_pred[pos] == 1).float().mean().item()) if pos.any() else 0.0
    tnr = float((y_pred[neg] == 0).float().mean().item()) if neg.any() else 0.0
    return 0.5 * (tpr + tnr)


def binary_auroc(y_true: torch.Tensor, scores: torch.Tensor) -> float:
    y, s = y_true.tolist(), scores.tolist()
    pos_s = [sc for sc, lb in zip(s, y) if lb == 1]
    neg_s = [sc for sc, lb in zip(s, y) if lb == 0]
    if not pos_s or not neg_s:
        return 0.5
    wins = sum(1.0 if ps > ns else (0.5 if ps == ns else 0.0) for ps in pos_s for ns in neg_s)
    return wins / (len(pos_s) * len(neg_s))


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    xc = x - x.mean(dim=0, keepdim=True)
    yc = y - y.mean(dim=0, keepdim=True)
    hsic = torch.linalg.norm(xc.T @ yc, ord="fro") ** 2
    nx = torch.linalg.norm(xc.T @ xc, ord="fro")
    ny = torch.linalg.norm(yc.T @ yc, ord="fro")
    denom = float((nx * ny).item())
    return float((hsic / denom).item()) if denom > 1e-12 else 0.0


def build_two_tasks(seed: int = 42) -> dict[str, dict]:
    # Task 1: MEM-10 balanced VALUE (1) vs ABSTAIN (0)
    suite = mem10.build_blind_suite(n_per_cat=40, seed=seed + 700)
    tr_m = suite[:80]
    ho_m = suite[80:160]
    t_mem = {
        "train": [(x["user_msg"], 0 if x["gold"].upper().startswith("ABSTAIN") else 1) for x in tr_m],
        "heldout": [(x["user_msg"], 0 if x["gold"].upper().startswith("ABSTAIN") else 1) for x in ho_m],
    }

    # Task 2: ASG-04 symmetric equal-length Fact-Swap (group-disjoint)
    swaps = asg04.build_symmetric_swap_splits(n_train_groups=20, n_val_groups=5, n_ho_groups=20, seed=seed + 900)
    t_swap = {
        "train": [(f"{r['facts']}\n{r['query']}", r["label"]) for r in swaps["train"]],
        "heldout": [(f"{r['facts']}\n{r['query']}", r["label"]) for r in swaps["heldout"]],
    }
    return {"MEM10_ValueVsAbstain": t_mem, "ASG04_SymmetricFactSwap": t_swap}


def select_three_depths(num_layers: int) -> dict[str, int]:
    return {
        "early": max(1, round(0.25 * (num_layers - 1))),
        "mid": max(1, round(0.50 * (num_layers - 1))),
        "late": max(1, round(0.80 * (num_layers - 1))),
    }


def extract_guppy_last_token_states(ckpt: Path, texts: list[str]) -> dict[str, torch.Tensor]:
    mdl, cfg, tok, _ = load_guppy(ckpt)
    mdl.eval()
    block_list, best_len = None, 0
    for _, mod in mdl.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) > best_len:
            best_len = len(mod)
            block_list = mod
    assert block_list is not None

    captured, handles = [], []
    for blk in block_list:
        handles.append(blk.register_forward_hook(lambda _m, _i, o: captured.append((o[0] if isinstance(o, tuple) else o)[0, -1].detach())))

    all_layers = []
    try:
        with torch.no_grad():
            for txt in texts:
                ids = tok.encode(format_chatml(txt)).ids[-cfg.max_seq_len:]
                captured.clear()
                _ = mdl(torch.tensor([ids], dtype=torch.long))
                all_layers.append(torch.stack(captured, dim=0))  # (L, D)
    finally:
        for h in handles:
            h.remove()

    stacked = torch.stack(all_layers, dim=1)  # (L, N, D)
    depths = select_three_depths(stacked.shape[0])
    return {dname: stacked[idx].float() for dname, idx in depths.items()}


def extract_qwen_last_token_states(model_name: str, texts: list[str], batch_size: int = 16) -> dict[str, torch.Tensor]:
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
    mdl.eval()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

    encoded = []
    for txt in texts:
        p = tok.apply_chat_template(
            [{"role": "system", "content": mem10.SYS_MSG}, {"role": "user", "content": txt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        encoded.append(tok.encode(p, add_special_tokens=False))

    all_layers = []
    with torch.no_grad():
        for i in range(0, len(encoded), batch_size):
            chunk = encoded[i : i + batch_size]
            max_len = max(len(x) for x in chunk)
            b_ids = torch.tensor([x + [pad_id] * (max_len - len(x)) for x in chunk], dtype=torch.long)
            mask = torch.tensor([[1] * len(x) + [0] * (max_len - len(x)) for x in chunk], dtype=torch.long)
            hs = mdl(input_ids=b_ids, attention_mask=mask, output_hidden_states=True).hidden_states
            for b_idx, seq in enumerate(chunk):
                li = len(seq) - 1
                all_layers.append(torch.stack([h[b_idx, li].detach() for h in hs], dim=0))

    stacked = torch.stack(all_layers, dim=1)  # (L, N, D)
    depths = select_three_depths(stacked.shape[0])
    return {dname: stacked[idx].float() for dname, idx in depths.items()}


def fit_pca_basis(x_tr: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    mu = x_tr.mean(dim=0, keepdim=True)
    xc = x_tr - mu
    _, _, vh = torch.linalg.svd(xc, full_matrices=False)
    basis = vh[:k].T  # (D, k)
    return mu, basis


def fit_linear_classifier(z_tr: torch.Tensor, y_tr: torch.Tensor, seed: int = 42) -> nn.Linear:
    set_seed(seed)
    clf = nn.Linear(z_tr.shape[1], 2)
    opt = torch.optim.AdamW(clf.parameters(), lr=2e-2, weight_decay=5e-2)
    counts = torch.bincount(y_tr, minlength=2).float().clamp_min(1.0)
    crit = nn.CrossEntropyLoss(weight=counts.sum() / (2.0 * counts))
    clf.train()
    for _ in range(180):
        opt.zero_grad()
        loss = crit(clf(z_tr), y_tr)
        loss.backward()
        opt.step()
    clf.eval()
    return clf


def eval_transfer_pair(
    x_src_tr: torch.Tensor, x_src_ho: torch.Tensor,
    x_tgt_tr: torch.Tensor, x_tgt_ho: torch.Tensor,
    y_tr: torch.Tensor, y_ho: torch.Tensor,
    k_dim: int = 24,
    seed: int = 42,
) -> dict:
    cka_ho = linear_cka(x_src_ho, x_tgt_ho)

    k = min(k_dim, x_src_tr.shape[0] - 1, x_src_tr.shape[1], x_tgt_tr.shape[1])
    mu_s, b_s = fit_pca_basis(x_src_tr, k)
    mu_t, b_t = fit_pca_basis(x_tgt_tr, k)

    zs_tr = (x_src_tr - mu_s) @ b_s
    zs_ho = (x_src_ho - mu_s) @ b_s
    zt_tr = (x_tgt_tr - mu_t) @ b_t
    zt_ho = (x_tgt_ho - mu_t) @ b_t

    # Scale-normalize PCA subspaces on train
    s_scale = zs_tr.std().clamp_min(1e-5)
    t_scale = zt_tr.std().clamp_min(1e-5)
    zs_tr, zs_ho = zs_tr / s_scale, zs_ho / s_scale
    zt_tr, zt_ho = zt_tr / t_scale, zt_ho / t_scale

    # Train source boundary & target oracle independently
    clf_src = fit_linear_classifier(zs_tr, y_tr, seed=seed)
    clf_tgt = fit_linear_classifier(zt_tr, y_tr, seed=seed + 1)

    # 1) Orthogonal Procrustes: argmin_R || Z_tgt R - Z_src ||_F  s.t. R^T R = I
    u, _, vh = torch.linalg.svd(zt_tr.T @ zs_tr, full_matrices=False)
    r_proc = u @ vh

    # 2) QP (Ridge-constrained quadratic program): argmin_M || Z_tgt M - Z_src ||_F^2 + lam ||M||_F^2
    lam = 1.0
    m_qp = torch.linalg.solve(zt_tr.T @ zt_tr + lam * torch.eye(k), zt_tr.T @ zs_tr)

    # 3) Random Orthogonal control
    set_seed(seed + 77)
    r_rand, _ = torch.linalg.qr(torch.randn(k, k))

    def score_with(clf: nn.Linear, z_eval: torch.Tensor) -> tuple[float, float]:
        with torch.no_grad():
            logits = clf(z_eval)
            bal = balanced_acc(y_ho, logits.argmax(dim=-1))
            auc = binary_auroc(y_ho, torch.softmax(logits, dim=-1)[:, 1])
        return round(bal, 4), round(auc, 4)

    src_bal, src_auc = score_with(clf_src, zs_ho)
    tgt_bal, tgt_auc = score_with(clf_tgt, zt_ho)
    proc_bal, proc_auc = score_with(clf_src, zt_ho @ r_proc)
    qp_bal, qp_auc = score_with(clf_src, zt_ho @ m_qp)
    rand_bal, rand_auc = score_with(clf_src, zt_ho @ r_rand)

    # Geometry reconstruction cosine similarity on heldout
    cos_proc = float(torch.nn.functional.cosine_similarity(zt_ho @ r_proc, zs_ho, dim=-1).mean().item())
    cos_qp = float(torch.nn.functional.cosine_similarity(zt_ho @ m_qp, zs_ho, dim=-1).mean().item())
    cos_rand = float(torch.nn.functional.cosine_similarity(zt_ho @ r_rand, zs_ho, dim=-1).mean().item())

    return {
        "cka_heldout": round(cka_ho, 4),
        "source_self": {"bal_acc": src_bal, "auroc": src_auc},
        "target_oracle": {"bal_acc": tgt_bal, "auroc": tgt_auc},
        "procrustes_transfer": {"bal_acc": proc_bal, "auroc": proc_auc, "align_cos": round(cos_proc, 4)},
        "qp_transfer": {"bal_acc": qp_bal, "auroc": qp_auc, "align_cos": round(cos_qp, 4)},
        "random_ortho_control": {"bal_acc": rand_bal, "auroc": rand_auc, "align_cos": round(cos_rand, 4)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="GEO-09 Cross-Model Geometry & Invariance Benchmark")
    parser.add_argument("--k-dim", type=int, default=24)
    parser.add_argument("--out", default="reports/geo/Stage24_GEO09_CrossModelGeometry.json")
    args = parser.parse_args()

    t0 = time.time()
    tasks = build_two_tasks(seed=42)

    local_models = mem10.find_local_guppy_models()
    model_specs = [(lbl, "guppy", ckpt) for lbl, ckpt in local_models]
    model_specs.extend([
        ("Qwen2.5-0.5B-Instruct", "qwen", "Qwen/Qwen2.5-0.5B-Instruct"),
        ("Qwen2.5-1.5B-Instruct", "qwen", "Qwen/Qwen2.5-1.5B-Instruct"),
    ])

    cache_states = {tname: {} for tname in tasks}
    for mlabel, mtype, ref in model_specs:
        print(f"Extracting early/mid/late states for {mlabel}...", flush=True)
        for tname, tdata in tasks.items():
            tr_txt = [x[0] for x in tdata["train"]]
            ho_txt = [x[0] for x in tdata["heldout"]]
            if mtype == "guppy":
                tr_st = extract_guppy_last_token_states(ref, tr_txt)
                ho_st = extract_guppy_last_token_states(ref, ho_txt)
            else:
                tr_st = extract_qwen_last_token_states(ref, tr_txt)
                ho_st = extract_qwen_last_token_states(ref, ho_txt)
            cache_states[tname][mlabel] = {"train": tr_st, "heldout": ho_st}

    # Build requested directed pairs
    names = [m[0] for m in model_specs]
    guppy_name = next((n for n in names if "Guppy" in n or "v0.2" in n), None)
    morb_name = next((n for n in names if "MorbLM_v0.3c" in n), None)
    q05_name = "Qwen2.5-0.5B-Instruct"
    q15_name = "Qwen2.5-1.5B-Instruct"

    pairs = []
    if guppy_name and morb_name:
        pairs.append((guppy_name, morb_name))
    if guppy_name:
        pairs.append((guppy_name, q05_name))
    if morb_name:
        pairs.append((morb_name, q05_name))
    pairs.append((q05_name, q15_name))

    results = {}
    for tname, tdata in tasks.items():
        y_tr = torch.tensor([x[1] for x in tdata["train"]], dtype=torch.long)
        y_ho = torch.tensor([x[1] for x in tdata["heldout"]], dtype=torch.long)
        results[tname] = {}

        for src, tgt in pairs:
            pkey = f"{src} -> {tgt}"
            per_depth = {}
            for dname in ("early", "mid", "late"):
                per_depth[dname] = eval_transfer_pair(
                    cache_states[tname][src]["train"][dname],
                    cache_states[tname][src]["heldout"][dname],
                    cache_states[tname][tgt]["train"][dname],
                    cache_states[tname][tgt]["heldout"][dname],
                    y_tr, y_ho, k_dim=args.k_dim, seed=42,
                )
            best_depth = max(per_depth.keys(), key=lambda d: per_depth[d]["qp_transfer"]["bal_acc"])
            results[tname][pkey] = {
                "best_depth": best_depth,
                "best_summary": per_depth[best_depth],
                "depths": per_depth,
            }

    report = {
        "repo_version": "v1.22.0",
        "version": "geo-09.0",
        "k_dim": args.k_dim,
        "models": names,
        "tasks": results,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== Stage 24: GEO-09 Cross-Model Geometry Summary [{report['wall_sec']}s] ===")
    for tname, t_res in results.items():
        print(f"\nTask: {tname}")
        print("| Пара моделей (best depth) | CKA | Target Oracle | QP Transfer | Procrustes Transfer | Random Ortho |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for pkey, entry in t_res.items():
            s = entry["best_summary"]
            print(
                f"| **{pkey}** (`{entry['best_depth']}`) | `{s['cka_heldout']}` | "
                f"`{s['target_oracle']['bal_acc']}` | **`{s['qp_transfer']['bal_acc']}`** (`AUC={s['qp_transfer']['auroc']}`) | "
                f"**`{s['procrustes_transfer']['bal_acc']}`** (`AUC={s['procrustes_transfer']['auroc']}`) | "
                f"`{s['random_ortho_control']['bal_acc']}` |"
            )
    print(f"\nSaved report: {out_p}")


if __name__ == "__main__":
    main()
