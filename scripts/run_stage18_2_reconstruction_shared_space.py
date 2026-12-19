#!/usr/bin/env python3
"""
Stage 18.2 — Reconstruction-Preserving Shared Space (64d / 128d) & Orthogonal Procrustes Alignment
Tests whether preserving activation geometry (via reconstruction loss or SVD Procrustes)
enables zero-shot transfer of a NEW unseen organ (negation_detect) from GuppyLM to MorbLM
without seeing negation during shared-space alignment.
"""

import json
import os
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.run_stage18_1_shared_latent_space import build_tasks, extract_guppy_family


def find_guppy_ckpt(data_dir: Path) -> Path:
    for c in [
        data_dir / "GuppyLM_baseline.pt",
        Path.home() / "CGE_DATA/GuppyLM_baseline.pt",
        Path.home() / "guppylm/checkpoints/best_model.pt",
        *list((Path.home() / "CGE_DATA").rglob("*Guppy*.pt")),
    ]:
        if c.exists():
            return c
    raise FileNotFoundError("GuppyLM_baseline.pt not found")


def eval_zero_shot_organ(z_g_neg: torch.Tensor, z_m_neg: torch.Tensor, y_neg: torch.Tensor) -> dict:
    torch.manual_seed(42)
    organ = nn.Linear(z_g_neg.size(1), 2)
    opt = torch.optim.AdamW(organ.parameters(), lr=2e-2, weight_decay=1e-3)
    for _ in range(250):
        opt.zero_grad()
        F.cross_entropy(organ(z_g_neg), y_neg).backward()
        opt.step()
    organ.eval()
    with torch.no_grad():
        acc_g = float((organ(z_g_neg).argmax(dim=-1) == y_neg).float().mean().item())
        acc_m = float((organ(z_m_neg).argmax(dim=-1) == y_neg).float().mean().item())
        acc_rand = float((organ(torch.randn_like(z_m_neg)).argmax(dim=-1) == y_neg).float().mean().item())
    return {
        "guppy_acc": round(acc_g, 4),
        "morblm_zeroshot_acc": round(acc_m, 4),
        "random_control_acc": round(acc_rand, 4),
    }


def run_recon_ae(xg_tr, xm_tr, xg_neg, xm_neg, y_abs, y_rea, y_neg, n_abs: int, d_lat: int) -> dict:
    torch.manual_seed(42)
    d_in = xg_tr.size(1)
    enc_g = nn.Sequential(nn.Linear(d_in, d_lat), nn.LayerNorm(d_lat))
    enc_m = nn.Sequential(nn.Linear(d_in, d_lat), nn.LayerNorm(d_lat))
    dec_g = nn.Linear(d_lat, d_in)
    dec_m = nn.Linear(d_lat, d_in)
    h_abs, h_rea = nn.Linear(d_lat, 2), nn.Linear(d_lat, 2)

    params = (
        list(enc_g.parameters()) + list(enc_m.parameters())
        + list(dec_g.parameters()) + list(dec_m.parameters())
        + list(h_abs.parameters()) + list(h_rea.parameters())
    )
    opt = torch.optim.AdamW(params, lr=1e-2, weight_decay=1e-3)
    for _ in range(300):
        opt.zero_grad()
        zg, zm = enc_g(xg_tr), enc_m(xm_tr)
        l_rec = F.mse_loss(dec_g(zg), xg_tr) + F.mse_loss(dec_m(zm), xm_tr)
        l_align = F.mse_loss(zg, zm)
        l_sup = (
            F.cross_entropy(h_abs(zg[:n_abs]), y_abs) + F.cross_entropy(h_abs(zm[:n_abs]), y_abs)
            + F.cross_entropy(h_rea(zg[n_abs:]), y_rea) + F.cross_entropy(h_rea(zm[n_abs:]), y_rea)
        )
        (l_rec + l_align + 0.25 * l_sup).backward()
        opt.step()

    enc_g.eval()
    enc_m.eval()
    with torch.no_grad():
        zg_n, zm_n = enc_g(xg_neg), enc_m(xm_neg)
    return eval_zero_shot_organ(zg_n, zm_n, y_neg)


def run_procrustes(xg_tr, xm_tr, xg_neg, xm_neg, y_neg) -> dict:
    # Fit orthogonal rotation R purely on {abstain, reasoning} (unseen negation_detect)
    mu_g, mu_m = xg_tr.mean(dim=0, keepdim=True), xm_tr.mean(dim=0, keepdim=True)
    xg_c, xm_c = xg_tr - mu_g, xm_tr - mu_m
    u, _, vt = torch.linalg.svd(xm_c.T @ xg_c, full_matrices=False)
    r_mat = u @ vt  # Maps centered MorbLM -> centered GuppyLM
    return eval_zero_shot_organ(xg_neg - mu_g, (xm_neg - mu_m) @ r_mat, y_neg)


def main() -> None:
    t0 = time.time()
    repo_ver = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    data_dir = Path(os.environ.get("CGE_DATA_DIR", str(Path.home() / "CGE_DATA"))) / "validated_models"

    tasks = build_tasks()
    all_texts = [t for lst in tasks.values() for t, _ in lst]
    n_abs, n_rea = len(tasks["abstain"]), len(tasks["reasoning"])
    n_tr = n_abs + n_rea

    xg = extract_guppy_family(find_guppy_ckpt(data_dir), all_texts)
    xm = extract_guppy_family(data_dir / "MorbLM_v0.4b_sft.pt", all_texts)

    y_abs = torch.tensor([y for _, y in tasks["abstain"]], dtype=torch.long)
    y_rea = torch.tensor([y for _, y in tasks["reasoning"]], dtype=torch.long)
    y_neg = torch.tensor([y for _, y in tasks["negation_unseen"]], dtype=torch.long)

    results = {
        "recon_ae_64d": run_recon_ae(xg[:n_tr], xm[:n_tr], xg[n_tr:], xm[n_tr:], y_abs, y_rea, y_neg, n_abs, d_lat=64),
        "recon_ae_128d": run_recon_ae(xg[:n_tr], xm[:n_tr], xg[n_tr:], xm[n_tr:], y_abs, y_rea, y_neg, n_abs, d_lat=128),
        "orthogonal_procrustes_384d": run_procrustes(xg[:n_tr], xm[:n_tr], xg[n_tr:], xm[n_tr:], y_neg),
    }

    best_zeroshot = max(v["morblm_zeroshot_acc"] for v in results.values())
    verdict = "PASS" if best_zeroshot >= 0.80 else "PARTIAL"

    report = {
        "repo_version": repo_ver,
        "experiment": "Stage 18.2 — Reconstruction-Preserving Shared Space (64d/128d) & Orthogonal Procrustes",
        "stage18_1_supervised_8d_zeroshot_acc": 0.5,
        "results": results,
        "best_morblm_zeroshot_acc": best_zeroshot,
        "overall_verdict": verdict,
        "wall_sec": round(time.time() - t0, 2),
    }

    out = ROOT / "reports/stage18_2_reconstruction_shared_space.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": verdict, "best_morblm_zeroshot_acc": best_zeroshot, "results": results}, indent=2))


if __name__ == "__main__":
    main()
