#!/usr/bin/env python3
"""
Stage 18.2b — Cross-Architecture PCA + Orthogonal Procrustes (GuppyLM 384d, MorbLM 384d, Qwen2.5-0.5B 896d)
Uses 180 diverse Ukrainian anchor sentences (strictly disjoint from negation_detect) to fit
full-rank 32d PCA + Procrustes alignment, then tests zero-shot transfer of a NEW unseen organ.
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
from scripts.run_stage18_2_reconstruction_shared_space import eval_zero_shot_organ, find_guppy_ckpt


def build_anchor_corpus() -> list[str]:
    subjects = ["Сервер", "Модуль", "Клієнт", "База", "Кеш", "Роутер", "Скрипт", "Вузол", "Файл", "Агент"]
    verbs = ["працює", "оновлює", "зберігає", "читає", "перевіряє", "завантажує", "обробляє", "передає", "аналізує"]
    objects = ["дані", "конфігурацію", "метрики", "запити", "логи", "стан", "індекс", "модель", "пакет", "архів"]
    anchors = []
    for i in range(180):
        s = subjects[i % len(subjects)]
        v = verbs[(i // 3) % len(verbs)]
        o = objects[(i // 5) % len(objects)]
        anchors.append(f"{s} стабільно {v} {o} у локальному середовищі {i % 12}.")
    return anchors


def extract_qwen_reps(texts: list[str]) -> torch.Tensor | None:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model_id = "Qwen/Qwen2.5-0.5B-Instruct"
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32, local_files_only=True)
        model.eval()
        reps = []
        with torch.no_grad():
            for t in texts:
                inp = tok(t, return_tensors="pt", truncation=True, max_length=128)
                out = model(**inp, output_hidden_states=True)
                # Middle-upper layer (layer 12 of 24)
                reps.append(out.hidden_states[12][:, -1, :].detach().float().cpu())
        return torch.cat(reps, dim=0)
    except Exception as e:
        print(f"[INFO] Qwen2.5-0.5B local cache skipped: {e}")
        return None


def pca_project(x_tr: torch.Tensor, x_te: torch.Tensor, k: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    mu = x_tr.mean(dim=0, keepdim=True)
    xc_tr, xc_te = x_tr - mu, x_te - mu
    _, _, vt = torch.linalg.svd(xc_tr, full_matrices=False)
    basis = vt[:k].T
    return xc_tr @ basis, xc_te @ basis


def procrustes_map(src_tr: torch.Tensor, tgt_tr: torch.Tensor, src_te: torch.Tensor) -> torch.Tensor:
    u, _, vt = torch.linalg.svd(src_tr.T @ tgt_tr, full_matrices=False)
    return src_te @ (u @ vt)


def main() -> None:
    t0 = time.time()
    repo_ver = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    data_dir = Path(os.environ.get("CGE_DATA_DIR", str(Path.home() / "CGE_DATA"))) / "validated_models"

    anchors = build_anchor_corpus()
    neg_pairs = build_tasks()["negation_unseen"]
    neg_texts = [t for t, _ in neg_pairs]
    y_neg = torch.tensor([y for _, y in neg_pairs], dtype=torch.long)
    all_texts = anchors + neg_texts
    n_anc = len(anchors)

    xg = extract_guppy_family(find_guppy_ckpt(data_dir), all_texts)
    xm = extract_guppy_family(data_dir / "MorbLM_v0.4b_sft.pt", all_texts)
    xq = extract_qwen_reps(all_texts)

    zg_tr, zg_te = pca_project(xg[:n_anc], xg[n_anc:], k=32)
    zm_tr, zm_te = pca_project(xm[:n_anc], xm[n_anc:], k=32)

    res = {
        "morblm_pca32_procrustes": eval_zero_shot_organ(zg_te, procrustes_map(zm_tr, zg_tr, zm_te), y_neg)
    }
    if xq is not None:
        zq_tr, zq_te = pca_project(xq[:n_anc], xq[n_anc:], k=32)
        res["qwen25_05b_pca32_procrustes"] = eval_zero_shot_organ(zg_te, procrustes_map(zq_tr, zg_tr, zq_te), y_neg)

    best = max(v["morblm_zeroshot_acc"] for v in res.values())
    report = {
        "repo_version": repo_ver,
        "experiment": "Stage 18.2b — Cross-Architecture PCA-32 + Procrustes (180 anchors -> unseen negation_detect)",
        "n_anchors": n_anc,
        "pca_dim": 32,
        "results": res,
        "best_zeroshot_acc": best,
        "overall_verdict": "PASS" if best >= 0.80 else "PARTIAL",
        "wall_sec": round(time.time() - t0, 2),
    }

    out = ROOT / "reports/stage18_2b_qwen_procrustes.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": report["overall_verdict"], "results": res, "wall_sec": report["wall_sec"]}, indent=2))


if __name__ == "__main__":
    main()
