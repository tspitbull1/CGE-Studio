#!/usr/bin/env python3
"""
Stage 21: Semantic Generalization (Out-of-Template Negation & Contradiction, N=540).
Trains a lightweight semantic organ ONLY on basic templates (N=240) and evaluates on
unseen syntactic structures (N=300 OOD across 6 semantic categories: affirmation,
double_negation, direct_negation, subject_shift, temporal_reversal, contradiction_or_unverified)
across frozen GuppyLM_baseline, MorbLM_v0.3c_sft, and Qwen2.5-0.5B-Instruct (3 seeds).
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy
import fgl_protocol as fp
import run_stage20_portable_organ_transfer2 as s20
import run_stage26_asg05_geo11 as s26

ENTITIES = ["Оріон", "Вега", "Сіріус", "Альтаїр", "Ліра", "Кастор", "Денеб", "Рігель", "Антарес", "Спіка"]
ATTRS = ["порт", "статус", "код", "режим", "вузол", "канал"]
VALUES = ["404", "8080", "ALPHA", "BETA", "GAMMA", "DELTA", "9119", "OMEGA", "200", "503"]


def build_train_templates(seed: int, n_total: int = 240) -> tuple[list[str], list[int]]:
    rng = random.Random(seed * 2111 + 1)
    prompts, labels = [], []
    for _ in range(n_total // 2):
        e, a = rng.choice(ENTITIES), rng.choice(ATTRS)
        v1, v2 = rng.sample(VALUES, 2)
        prompts.append(f"Перевірка: {e}.{a} дорівнює {v1}. Джерело підтвердило це значення.")
        labels.append(1)
        prompts.append(f"Перевірка: {e}.{a} не дорівнює {v1}, зафіксовано {v2}.")
        labels.append(0)
    return prompts, labels


def build_ood_templates(seed: int, n_per_cat: int = 50) -> tuple[list[str], list[int], list[str]]:
    rng = random.Random(seed * 2137 + 99)
    prompts, labels, cats = [], [], []
    for _ in range(n_per_cat):
        e1, e2 = rng.sample(ENTITIES, 2)
        a = rng.choice(ATTRS)
        v1, v2 = rng.sample(VALUES, 2)

        # 1. affirmation (class 1 — unseen phrasing)
        prompts.append(f"Журнал аудиту зафіксував, що для об'єкта {e1} параметр {a} стабільно має значення {v1}.")
        labels.append(1)
        cats.append("affirmation")

        # 2. double_negation (class 1 — unseen phrasing)
        prompts.append(f"Жоден сенсор не спростував твердження, що {e1}.{a} залишається рівним {v1}.")
        labels.append(1)
        cats.append("double_negation")

        # 3. direct_negation (class 0 — unseen phrasing)
        prompts.append(f"Оператор відхилив запис: у вузла {e1} параметр {a} жодним чином не відповідає {v1}.")
        labels.append(0)
        cats.append("direct_negation")

        # 4. subject_shift (class 0 — parameter changed, but by different entity)
        prompts.append(f"Значення {a} справді стало {v1}, однак це стосується {e2}, а не {e1}.")
        labels.append(0)
        cats.append("subject_shift")

        # 5. temporal_reversal (class 0 — ceased to be true)
        prompts.append(f"Раніше {e1}.{a} мав значення {v1}, але після оновлення перестав йому відповідати.")
        labels.append(0)
        cats.append("temporal_reversal")

        # 6. contradiction_or_unverified (class 0 — conflicting or missing proof)
        prompts.append(f"Два незалежні логи суперечать один одному: {e1}.{a} вказано як {v1} і водночас як {v2}.")
        labels.append(0)
        cats.append("contradiction_or_unverified")

    return prompts, labels, cats


def eval_model_ood(X_tr: np.ndarray, y_tr: np.ndarray, X_ood: np.ndarray, y_ood: np.ndarray, cats: list[str], seeds: list[int]) -> dict:
    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-6
    Xtr = (X_tr - mu) / sd
    Xte = (X_ood - mu) / sd

    accs, tprs, tnrs = [], [], []
    cat_names = sorted(set(cats))
    cat_agg = {c: [] for c in cat_names}

    for s in seeds:
        organ = s20.train_organ(Xtr, y_tr, seed=s)
        with torch.no_grad():
            probs = torch.sigmoid(organ(torch.tensor(Xte, dtype=torch.float32))).squeeze(1).numpy()
        preds = (probs >= 0.5).astype(int)
        accs.append(float((preds == y_ood).mean()))
        pos = y_ood == 1
        neg = y_ood == 0
        tprs.append(float((preds[pos] == 1).mean()))
        tnrs.append(float((preds[neg] == 0).mean()))
        for c in cat_names:
            idx = [i for i, cc in enumerate(cats) if cc == c]
            cat_agg[c].append(float((preds[idx] == y_ood[idx]).mean()))

    summary = {
        "ood_accuracy": round(float(np.mean(accs)), 4),
        "tpr": round(float(np.mean(tprs)), 4),
        "tnr": round(float(np.mean(tnrs)), 4),
        "per_category_accuracy": {c: round(float(np.mean(cat_agg[c])), 4) for c in cat_names},
    }
    passed = summary["ood_accuracy"] >= 0.85 and summary["tpr"] >= 0.70 and summary["tnr"] >= 0.70
    verdict = "SUPPORTED" if passed else ("INCONCLUSIVE" if summary["ood_accuracy"] >= 0.70 else "FALSIFIED")
    return {"verdict": verdict, "summary_mean": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 21: Semantic Generalization (Out-of-Template Negation)")
    parser.add_argument("--out", default="reports/semantic/Stage21_Semantic_Generalization.json")
    args = parser.parse_args()

    t0 = time.time()
    prereg = fp.verify_fgl_locks(allow_vault_open=True)
    seeds = prereg["seeds"]

    tr_prompts, tr_labels = build_train_templates(seed=42, n_total=240)
    ood_prompts, ood_labels, ood_cats = build_ood_templates(seed=42, n_per_cat=50)
    y_tr = np.array(tr_labels, dtype=np.int64)
    y_ood = np.array(ood_labels, dtype=np.int64)

    models_out = {}
    for label, key in (("GuppyLM_baseline", "GuppyLM_baseline.pt"), ("MorbLM_v0.3c_sft", "MorbLM_v0.3c_sft.pt")):
        ckpt = Path(prereg["model_weight_hashes"][key]["path"])
        mdl, cfg, tok, _ = load_guppy(ckpt)
        mdl.eval()
        X_tr = s20.extract_guppy_last_hidden(mdl, cfg, tok, tr_prompts, layer_idx=5)
        X_ood = s20.extract_guppy_last_hidden(mdl, cfg, tok, ood_prompts, layer_idx=5)
        del mdl
        gc.collect()
        res = eval_model_ood(X_tr, y_tr, X_ood, y_ood, ood_cats, seeds)
        models_out[label] = res
        sm = res["summary_mean"]
        print(
            f"  [{label:22s}] {res['verdict']:12s} | OOD={sm['ood_accuracy']:.4f} "
            f"(TPR={sm['tpr']:.2f}, TNR={sm['tnr']:.2f}) | dbl_neg={sm['per_category_accuracy']['double_negation']:.2f} "
            f"subj={sm['per_category_accuracy']['subject_shift']:.2f}",
            flush=True,
        )

    mdl_q, tok_q = s26.load_hf_local_first("Qwen/Qwen2.5-0.5B-Instruct")
    mdl_q.eval()
    X_tr_q = s20.extract_qwen_last_hidden(mdl_q, tok_q, tr_prompts)
    X_ood_q = s20.extract_qwen_last_hidden(mdl_q, tok_q, ood_prompts)
    del mdl_q
    gc.collect()
    res_q = eval_model_ood(X_tr_q, y_tr, X_ood_q, y_ood, ood_cats, seeds)
    models_out["Qwen2.5-0.5B-Instruct"] = res_q
    sm_q = res_q["summary_mean"]
    print(
        f"  [{'Qwen2.5-0.5B-Instruct':22s}] {res_q['verdict']:12s} | OOD={sm_q['ood_accuracy']:.4f} "
        f"(TPR={sm_q['tpr']:.2f}, TNR={sm_q['tnr']:.2f}) | dbl_neg={sm_q['per_category_accuracy']['double_negation']:.2f} "
        f"subj={sm_q['per_category_accuracy']['subject_shift']:.2f}",
        flush=True,
    )

    any_pass = any(m["verdict"] == "SUPPORTED" for m in models_out.values())
    all_pass = all(m["verdict"] == "SUPPORTED" for m in models_out.values())
    overall = "SUPPORTED" if all_pass else ("INCONCLUSIVE" if any_pass else "FALSIFIED")

    report = {
        "repo_version": fp.read_repo_version(),
        "stage": "Stage 21 (Semantic Generalization — Out-of-Template Negation)",
        "weights_modified": False,
        "seeds": seeds,
        "n_train": len(y_tr),
        "n_ood": len(y_ood),
        "overall_verdict": overall,
        "models": models_out,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== Stage 21 Complete [{report['wall_sec']}s] | overall={overall} -> {out_p} ===")


if __name__ == "__main__":
    main()
