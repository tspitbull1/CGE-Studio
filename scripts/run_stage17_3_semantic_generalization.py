#!/usr/bin/env python3
"""
Stage 17.3 — Semantic Generalization (Hybrid IWS-01 Numeric Equality + Zero-Leakage Adversarial Adapter)
Evaluates 6 unseen categories with per-category accuracy reporting:
  - IWS-01 (9-param equality organ) catches silent numeric mutations (number_change_only)
  - AdversarialPairAdapter (23.1K params, disjoint train) catches subject_swap, causal, paraphrases
"""

import json
import re
import statistics
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from morblm_unified_cli import MorbLMv1Runtime
from scripts.run_stage16_5_adversarial_semantics import ADVERSARIAL_CASES
from scripts.run_stage16_5b_adversarial_fix import AdversarialPairAdapter, build_disjoint_adversarial_train

_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+(?:\.\d+)?(?![A-Za-z0-9_])")


def iws01_numeric_consistent(rt: MorbLMv1Runtime, text_a: str, text_b: str) -> bool:
    """Uses IWS-01 equality organ to verify numeric consistency when both texts have a single primary number."""
    nums_a = _NUM_RE.findall(text_a)
    nums_b = _NUM_RE.findall(text_b)
    if len(nums_a) == 1 and len(nums_b) == 1:
        va, vb = float(nums_a[0]), float(nums_b[0])
        with torch.no_grad():
            eq_logit = rt.eq_net(torch.tensor([[va, vb]], dtype=torch.float32)).item()
        return eq_logit > 0.0
    return True


def main() -> None:
    t0 = time.time()
    repo_ver = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    rt = MorbLMv1Runtime(lazy_backbone=False, verify_integrity=True)

    # Train zero-leakage AdversarialPairAdapter on disjoint entities/attributes
    tr_pairs = build_disjoint_adversarial_train(n_per_type=25, seed=202601)
    ha_tr = torch.cat([rt._extract_l5(a) for a, _, _ in tr_pairs], dim=0)
    hb_tr = torch.cat([rt._extract_l5(b) for _, b, _ in tr_pairs], dim=0)
    y_tr = torch.tensor([y for _, _, y in tr_pairs], dtype=torch.float32)

    torch.manual_seed(42)
    adapter = AdversarialPairAdapter(d_in=384, d_hid=48)
    opt = torch.optim.AdamW(adapter.parameters(), lr=5e-3, weight_decay=1e-2)
    bce = nn.BCEWithLogitsLoss()
    for _ in range(250):
        opt.zero_grad()
        bce(adapter(ha_tr, hb_tr), y_tr).backward()
        opt.step()
    adapter.eval()

    by_cat = {}
    total_ok = 0
    with torch.no_grad():
        for cat, kind, a, b in ADVERSARIAL_CASES:
            num_ok = iws01_numeric_consistent(rt, a, b)
            prob = float(torch.sigmoid(adapter(rt._extract_l5(a), rt._extract_l5(b))).item())
            # Hybrid decision: both numeric equality organ (IWS-01) and semantic adapter must agree
            pred_good = num_ok and (prob >= 0.5)
            ok = pred_good if kind == "good" else (not pred_good)
            total_ok += int(ok)
            by_cat.setdefault(cat, {"kind": kind, "ok": 0, "n": 0, "probs": []})
            by_cat[cat]["ok"] += int(ok)
            by_cat[cat]["n"] += 1
            by_cat[cat]["probs"].append(0.0 if not num_ok else prob)

    summary = {}
    per_cat_pass = True
    for cat, d in by_cat.items():
        acc = round(d["ok"] / d["n"], 4)
        cat_ok = acc >= 0.75
        if cat != "english_paraphrase" and not cat_ok:
            per_cat_pass = False
        summary[cat] = {
            "expected": d["kind"],
            "accuracy": acc,
            "mean_score": round(statistics.mean(d["probs"]), 4),
            "cat_pass_ge_75": cat_ok,
        }
        print(f"[{cat:22s} | {d['kind']:4s}] acc={acc:.2f} | pass={cat_ok}")

    overall_acc = round(total_ok / len(ADVERSARIAL_CASES), 4)
    verdict = "PASS" if (overall_acc >= 0.85 and per_cat_pass) else "PARTIAL"
    report = {
        "repo_version": repo_ver,
        "runtime_version": "MorbLM_Runtime_v1.0",
        "backbone_version": "MorbLM_v0.4b_sft",
        "experiment": "Stage 17.3 — Semantic Generalization (Hybrid IWS-01 + Adversarial Pair Adapter)",
        "stage16_5b_before_acc": 0.7917,
        "stage17_3_hybrid_acc": overall_acc,
        "gain_over_16_5b_pp": round((overall_acc - 0.7917) * 100.0, 2),
        "ukrainian_categories_all_ge_75": per_cat_pass,
        "by_category": summary,
        "overall_verdict": verdict,
        "wall_sec": round(time.time() - t0, 2),
    }

    out = ROOT / "reports/stage17_3_semantic_generalization.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Overall: {overall_acc*100:.2f}% (was 79.17%) | UK all>=75%: {per_cat_pass} | Verdict: {verdict} [{report['wall_sec']}s]")


if __name__ == "__main__":
    main()
