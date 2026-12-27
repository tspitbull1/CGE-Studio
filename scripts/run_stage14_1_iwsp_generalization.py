#!/usr/bin/env python3
"""
Stage 14.1 (PPI-01) — iWSP Generalization on 4 Unseen Operations
Operations: min(a,b), abs_diff(a,b), clamp_0_100(a), threshold_ge(a,b)
Compares across 3 seeds on In-Dist and 10x OOD:
  - iwsp_programmed (0% backprop, exact ReLU/Linear construction)
  - adamw_matched   (identical architecture trained via AdamW on In-Dist)
  - random_init     (identical architecture, untrained)
  - symbolic_oracle (exact Python baseline)
"""

import json
import statistics
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyReLUOrgan(nn.Module):
    def __init__(self, d_in: int, d_hid: int, d_out: int = 1):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.fc2 = nn.Linear(d_hid, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))


def build_programmed(op: str) -> nn.Module:
    with torch.no_grad():
        if op == "min":
            # min(a, b) = a - ReLU(a - b) = ReLU(a) - ReLU(-a) - ReLU(a - b)
            net = TinyReLUOrgan(2, 3, 1)
            net.fc1.weight.copy_(torch.tensor([[1.0, 0.0], [-1.0, 0.0], [1.0, -1.0]]))
            net.fc1.bias.zero_()
            net.fc2.weight.copy_(torch.tensor([[1.0, -1.0, -1.0]]))
            net.fc2.bias.zero_()
            return net
        if op == "abs_diff":
            # |a - b| = ReLU(a - b) + ReLU(b - a)
            net = TinyReLUOrgan(2, 2, 1)
            net.fc1.weight.copy_(torch.tensor([[1.0, -1.0], [-1.0, 1.0]]))
            net.fc1.bias.zero_()
            net.fc2.weight.copy_(torch.tensor([[1.0, 1.0]]))
            net.fc2.bias.zero_()
            return net
        if op == "clamp_0_100":
            # clamp(a, 0, 100) = ReLU(a) - ReLU(a - 100)
            net = TinyReLUOrgan(1, 2, 1)
            net.fc1.weight.copy_(torch.tensor([[1.0], [1.0]]))
            net.fc1.bias.copy_(torch.tensor([0.0, -100.0]))
            net.fc2.weight.copy_(torch.tensor([[1.0, -1.0]]))
            net.fc2.bias.zero_()
            return net
        # threshold_ge: a >= b  (exact for integers via logit = 10*(a - b) + 5)
        net = nn.Linear(2, 1)
        net.weight.copy_(torch.tensor([[10.0, -10.0]]))
        net.bias.copy_(torch.tensor([5.0]))
        return net


def make_op_data(op: str, n: int, lo: int, hi: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    if op == "clamp_0_100":
        a = torch.randint(lo, hi, (n, 1), generator=g).float()
        y = torch.clamp(a, 0.0, 100.0)
        return a, y
    x = torch.randint(lo, hi, (n, 2), generator=g).float()
    if op == "min":
        y = torch.minimum(x[:, 0:1], x[:, 1:2])
    elif op == "abs_diff":
        y = torch.abs(x[:, 0:1] - x[:, 1:2])
    else:
        y = (x[:, 0:1] >= x[:, 1:2]).float()
    return x, y


def eval_exact(op: str, net: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    net.eval()
    with torch.no_grad():
        out = net(x)
        if op == "threshold_ge":
            return float(((out > 0.0).float() == y).float().mean().item())
        return float((torch.round(out) == y).float().mean().item())


def train_adamw_matched(op: str, x_tr: torch.Tensor, y_tr: torch.Tensor, seed: int) -> nn.Module:
    torch.manual_seed(seed)
    if op == "min":
        net = TinyReLUOrgan(2, 3, 1)
    elif op == "abs_diff":
        net = TinyReLUOrgan(2, 2, 1)
    elif op == "clamp_0_100":
        net = TinyReLUOrgan(1, 2, 1)
    else:
        net = nn.Linear(2, 1)

    opt = torch.optim.AdamW(net.parameters(), lr=5e-2)
    loss_fn = nn.BCEWithLogitsLoss() if op == "threshold_ge" else nn.MSELoss()
    for _ in range(300):
        opt.zero_grad()
        loss_fn(net(x_tr), y_tr).backward()
        opt.step()
    return net


def main() -> None:
    t0 = time.time()
    seeds = [42, 43, 44]
    ops = ["min", "abs_diff", "clamp_0_100", "threshold_ge"]

    results = {}
    for op in ops:
        prog = build_programmed(op)
        n_params = sum(p.numel() for p in prog.parameters())
        lo_in, hi_in = (-150, 250) if op == "clamp_0_100" else (0, 500)
        lo_ood, hi_ood = (-2000, 2000) if op == "clamp_0_100" else (500, 5000)

        prog_in, prog_ood = [], []
        adam_in, adam_ood = [], []
        rand_in, rand_ood = [], []

        for sd in seeds:
            x_tr, y_tr = make_op_data(op, 1000, lo_in, hi_in, seed=sd)
            x_in, y_in = make_op_data(op, 1000, lo_in, hi_in, seed=sd + 100)
            x_ood, y_ood = make_op_data(op, 1000, lo_ood, hi_ood, seed=sd + 200)

            prog_in.append(eval_exact(op, prog, x_in, y_in))
            prog_ood.append(eval_exact(op, prog, x_ood, y_ood))

            adam_net = train_adamw_matched(op, x_tr, y_tr, seed=sd)
            adam_in.append(eval_exact(op, adam_net, x_in, y_in))
            adam_ood.append(eval_exact(op, adam_net, x_ood, y_ood))

            torch.manual_seed(sd + 999)
            rand_net = nn.Linear(2, 1) if op == "threshold_ge" else TinyReLUOrgan(
                1 if op == "clamp_0_100" else 2, 3 if op == "min" else 2, 1
            )
            rand_in.append(eval_exact(op, rand_net, x_in, y_in))
            rand_ood.append(eval_exact(op, rand_net, x_ood, y_ood))

        results[op] = {
            "params": n_params,
            "iwsp_programmed_in": round(statistics.mean(prog_in), 4),
            "iwsp_programmed_ood10x": round(statistics.mean(prog_ood), 4),
            "adamw_matched_in": round(statistics.mean(adam_in), 4),
            "adamw_matched_ood10x": round(statistics.mean(adam_ood), 4),
            "random_init_ood10x": round(statistics.mean(rand_ood), 4),
            "symbolic_oracle_ood10x": 1.0,
        }
        r = results[op]
        print(
            f"[{op:12s} | {n_params:2d}p] iWSP OOD={r['iwsp_programmed_ood10x']:.4f} | "
            f"AdamW OOD={r['adamw_matched_ood10x']:.4f} | Rand OOD={r['random_init_ood10x']:.4f}"
        )

    all_iwsp_ood_100 = all(v["iwsp_programmed_ood10x"] == 1.0 for v in results.values())
    report = {
        "repo_version": "v1.26.0",
        "experiment": "Stage 14.1 (PPI-01) — iWSP Generalization on 4 Unseen Operations (3 seeds)",
        "seeds": seeds,
        "total_params_all_4_ops": sum(v["params"] for v in results.values()),
        "results": results,
        "overall_verdict": "PASS" if all_iwsp_ood_100 else "FAIL",
        "wall_sec": round(time.time() - t0, 2),
    }
    out = Path("reports/stage14_1_iwsp_generalization.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Verdict: {report['overall_verdict']} | Saved: {out} [{report['wall_sec']}s]")


if __name__ == "__main__":
    main()
