#!/usr/bin/env python3
"""
Stage 13 (IWS-01): Interpretable Weight-Space Programming Pilot
Task: Exact equality check (a == b -> 1 else 0) on integers.
Compares 3 identical 12-parameter 2-layer ReLU networks:
  1. iWSP (weights programmed analytically in code, 0% backprop)
  2. Gradient-trained (AdamW on train split)
  3. Random control (untrained)
Evaluates on In-Distribution Blind (N=1000) and Out-of-Distribution Blind (10x scale, N=1000).
"""

import hashlib
import json
import math
import random
import time
from pathlib import Path
import torch
import torch.nn as nn


class TinyEqualityNet(nn.Module):
    """Exact 12-parameter 2-layer ReLU network: 2 -> 2 -> 1."""
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 2)  # 4 weights + 2 biases = 6
        self.fc2 = nn.Linear(2, 1)  # 2 weights + 1 bias  = 3 (total 9 params)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.fc1(x))
        return self.fc2(h).squeeze(-1)


def build_iwsp_net() -> TinyEqualityNet:
    """
    Analytical weight-space program (0 backprop):
      h1 = ReLU(a - b)
      h2 = ReLU(b - a)
      |a - b| = h1 + h2
      logit = 10 * (0.5 - (h1 + h2)) -> +5 if a == b, <= -5 if |a - b| >= 1
    """
    net = TinyEqualityNet()
    with torch.no_grad():
        net.fc1.weight.copy_(torch.tensor([[1.0, -1.0], [-1.0, 1.0]]))
        net.fc1.bias.copy_(torch.tensor([0.0, 0.0]))
        net.fc2.weight.copy_(torch.tensor([[-10.0, -10.0]]))
        net.fc2.bias.copy_(torch.tensor([5.0]))
    return net


def make_dataset(n: int, lo: int, hi: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    rng = random.Random(seed)
    xs, ys = [], []
    for i in range(n):
        a = rng.randint(lo, hi)
        if i % 2 == 0:
            b, y = a, 1.0
        else:
            delta = rng.choice([-25, -7, -2, -1, 1, 2, 7, 25])
            b, y = a + delta, 0.0
        xs.append([float(a), float(b)])
        ys.append(y)
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.float32)


def eval_net(net: nn.Module, x: torch.Tensor, y: torch.Tensor) -> dict:
    net.eval()
    with torch.no_grad():
        logits = net(x)
        preds = (logits > 0.0).float()
        acc = float((preds == y).float().mean().item())
        c1 = float((preds[y == 1] == 1).float().mean().item())
        c0 = float((preds[y == 0] == 0).float().mean().item())
        n = len(y)
        ci = 1.96 * math.sqrt(max(acc * (1.0 - acc), 1e-12) / n)
        out_hash = hashlib.sha256(preds.numpy().tobytes()).hexdigest()[:16]
    return {
        "accuracy": round(acc, 4),
        "ci_95": round(ci, 4),
        "per_class_accuracy": {"equal_1": round(c1, 4), "not_equal_0": round(c0, 4)},
        "output_hash": out_hash,
        "n": n,
    }


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)

    x_tr, y_tr = make_dataset(1000, 10, 950, seed=101)
    x_blind, y_blind = make_dataset(1000, 10, 950, seed=202)
    x_ood, y_ood = make_dataset(1000, 1000, 9500, seed=303)

    # 1. iWSP (0% backprop)
    iwsp = build_iwsp_net()

    # 2. Gradient-trained (same architecture, 9 params)
    grad_net = TinyEqualityNet()
    opt = torch.optim.AdamW(grad_net.parameters(), lr=5e-2)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(400):
        opt.zero_grad()
        loss = loss_fn(grad_net(x_tr), y_tr)
        loss.backward()
        opt.step()

    # 3. Random control
    rand_net = TinyEqualityNet()

    n_params = sum(p.numel() for p in iwsp.parameters())
    report = {
        "experiment": "Stage 13 — IWS-01 Interpretable Weight-Space Programming Pilot",
        "task": "exact_integer_equality (a == b)",
        "trainable_params": n_params,
        "control_trainable_params": n_params,
        "blind_seen_during_training": False,
        "results": {
            "iwsp_programmed_0_backprop": {
                "blind_in_dist": eval_net(iwsp, x_blind, y_blind),
                "blind_ood_10x": eval_net(iwsp, x_ood, y_ood),
            },
            "gradient_trained_adamw": {
                "blind_in_dist": eval_net(grad_net, x_blind, y_blind),
                "blind_ood_10x": eval_net(grad_net, x_ood, y_ood),
            },
            "random_control": {
                "blind_in_dist": eval_net(rand_net, x_blind, y_blind),
                "blind_ood_10x": eval_net(rand_net, x_ood, y_ood),
            },
        },
        "wall_sec": round(time.time() - t0, 2),
    }

    out = Path("reports/stage13_iws01_pilot.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
