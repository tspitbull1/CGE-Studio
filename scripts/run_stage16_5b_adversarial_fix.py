#!/usr/bin/env python3
"""
Stage 16.5b — Adversarial Contrastive Training (Zero-Leakage Fix for Stage 16.5 Overfit)
Trains a lightweight pair-aware adapter on frozen MorbLM_v0.4b_sft L5 (0% base weights modified)
using DISJOINT train entities/attributes/templates with hard negatives (subject_swap,
number_change_only, causal_contradiction), then evaluates on the exact 24 heldout
ADVERSARIAL_CASES from Stage 16.5.
"""

import json
import random
import statistics
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from morblm_unified_cli import MorbLMv1Runtime
from scripts.run_stage16_5_adversarial_semantics import ADVERSARIAL_CASES


class AdversarialPairAdapter(nn.Module):
    """Lightweight pair-difference adapter on frozen L5: [proj(a), proj(b), |proj(a)-proj(b)|] -> logit."""
    def __init__(self, d_in: int = 384, d_hid: int = 48):
        super().__init__()
        self.proj = nn.Linear(d_in, d_hid)
        self.head = nn.Sequential(
            nn.Linear(d_hid * 3, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, ha: torch.Tensor, hb: torch.Tensor) -> torch.Tensor:
        za = F.normalize(self.proj(ha), dim=-1)
        zb = F.normalize(self.proj(hb), dim=-1)
        feat = torch.cat([za, zb, torch.abs(za - zb)], dim=-1)
        return self.head(feat).squeeze(-1)


def build_disjoint_adversarial_train(n_per_type: int = 25, seed: int = 202601) -> list[tuple[str, str, int]]:
    """Strictly disjoint entities, attributes, and causal verbs from ADVERSARIAL_CASES."""
    rng = random.Random(seed)
    entities = ["AlphaSvc", "BetaGate", "GammaWorker", "DeltaQueue", "SigmaProxy", "OmegaStore"]
    attrs = ["max_conn", "ping_ms", "buf_kb", "threads", "port_id", "sync_rate"]
    causal_pairs = [
        ("Оптимізація індексу скоротила час запиту в {e}.", "Оптимізація індексу подовжила час запиту в {e}."),
        ("Стиснення трафіку зменшило обсяг передачі {e}.", "Стиснення трафіку збільшило обсяг передачі {e}."),
        ("Додавання репліки підвищило відмовостійкість {e}.", "Додавання репліки знизило відмовостійкість {e}."),
        ("Перезапуск вузла очистив чергу {e}.", "Перезапуск вузла заблокував чергу {e}."),
    ]

    pairs = []
    for _ in range(n_per_type):
        e1, e2 = rng.sample(entities, 2)
        a = rng.choice(attrs)
        v1 = rng.randint(10, 400)
        v2 = v1 + rng.randint(25, 250)
        anc = f"Факт: {e1}.{a} = {v1}."

        # Good-views (label = 1): uk paraphrase, en paraphrase, double negation
        pairs.append((anc, f"Значення налаштування {e1}.{a} зафіксовано на рівні {v1}.", 1))
        pairs.append((anc, f"The setting {e1}.{a} is configured to {v1}.", 1))
        pairs.append((anc, f"Неправда, що {e1}.{a} не становить {v1}.", 1))

        # Hard Bad-views (label = 0): subject swap, number change only, causal contradiction
        pairs.append((anc, f"Факт: {e2}.{a} = {v1}.", 0))
        pairs.append((anc, f"Актуальне значення параметра {e1}.{a} дорівнює {v2}.", 0))
        c_pos, c_neg = rng.choice(causal_pairs)
        pairs.append((c_pos.format(e=e1), c_neg.format(e=e1), 0))
    return pairs


def main() -> None:
    t0 = time.time()
    rt = MorbLMv1Runtime(lazy_backbone=False, verify_integrity=True)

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
            ha, hb = rt._extract_l5(a), rt._extract_l5(b)
            prob = float(torch.sigmoid(adapter(ha, hb)).item())
            ok = (prob >= 0.5) if kind == "good" else (prob < 0.5)
            total_ok += int(ok)
            by_cat.setdefault(cat, {"kind": kind, "ok": 0, "n": 0, "probs": []})
            by_cat[cat]["ok"] += int(ok)
            by_cat[cat]["n"] += 1
            by_cat[cat]["probs"].append(prob)

    summary = {}
    for cat, d in by_cat.items():
        summary[cat] = {
            "expected": d["kind"],
            "accuracy": round(d["ok"] / d["n"], 4),
            "mean_prob": round(statistics.mean(d["probs"]), 4),
        }
        print(f"[{cat:22s} | {d['kind']:4s}] acc={summary[cat]['accuracy']:.2f} | mean_prob={summary[cat]['mean_prob']:.4f}")

    overall_acc = round(total_ok / len(ADVERSARIAL_CASES), 4)
    n_params = sum(p.numel() for p in adapter.parameters())
    report = {
        "repo_version": "v1.26.0",
        "experiment": "Stage 16.5b — Adversarial Contrastive Training (Zero-Leakage Fix)",
        "adapter_params": n_params,
        "base_weights_modified_pct": 0.0,
        "stage16_5_before_acc": 0.4583,
        "stage16_5b_after_acc": overall_acc,
        "gain_pp": round((overall_acc - 0.4583) * 100.0, 2),
        "by_category": summary,
        "overall_verdict": "PASS" if overall_acc >= 0.80 else "PARTIAL",
        "wall_sec": round(time.time() - t0, 2),
    }
    out = Path("reports/stage16_5b_adversarial_fix.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Before: 45.83% -> After: {overall_acc*100:.2f}% (+{report['gain_pp']} pp) | "
          f"Params: {n_params} | Verdict: {report['overall_verdict']} | Saved: {out} [{report['wall_sec']}s]")


if __name__ == "__main__":
    main()
