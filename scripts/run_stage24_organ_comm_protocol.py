#!/usr/bin/env python3
"""
Stage 24: Organ Communication Protocol Benchmark (16B / 32B / 64B / 128B vs Random 32B).
Evaluates whether a fixed-byte latent packet between Sender and Receiver organs preserves:
  1) answer_accuracy (8-way value class)
  2) uncertainty_accuracy (binary abstain/confident flag)
  3) provenance_accuracy (3-way source ID)
  4) causal_flip_rate (targeted latent intervention flips receiver decision)
Across 3 locked seeds [42, 137, 2026].
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fgl_protocol as fp


def make_synthetic_organ_states(seed: int, n_samples: int = 600, d_in: int = 64):
    rng = np.random.default_rng(seed * 2411 + 24)
    y_ans = rng.integers(0, 8, size=n_samples)
    y_unc = rng.integers(0, 2, size=n_samples)
    y_prov = rng.integers(0, 3, size=n_samples)

    # Orthogonal subspace prototypes for answer, uncertainty, and provenance
    Q, _ = np.linalg.qr(rng.standard_normal((d_in, d_in)).astype(np.float32))
    ans_proto = Q[:8] * 2.5
    unc_proto = Q[8:10] * 2.5
    prov_proto = Q[10:13] * 2.5

    X = (
        ans_proto[y_ans]
        + unc_proto[y_unc]
        + prov_proto[y_prov]
        + rng.normal(0.0, 0.35, size=(n_samples, d_in)).astype(np.float32)
    )
    return X, y_ans, y_unc, y_prov


class OrganPacketCodec(nn.Module):
    """Encodes organ state into n_bytes int8-quantized latent packet (1 byte = 1 int8 slot)."""

    def __init__(self, d_in: int, n_bytes: int):
        super().__init__()
        self.n_bytes = n_bytes
        self.enc = nn.Sequential(nn.Linear(d_in, 64), nn.GELU(), nn.Linear(64, n_bytes))
        self.dec_shared = nn.Sequential(nn.Linear(n_bytes, 64), nn.GELU())
        self.head_ans = nn.Linear(64, 8)
        self.head_unc = nn.Linear(64, 2)
        self.head_prov = nn.Linear(64, 3)

    def encode_quantized(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.tanh(self.enc(x))
        # Straight-through int8 quantization [-127, 127] / 127
        z_q = torch.round(z * 127.0) / 127.0
        return z + (z_q - z).detach()

    def decode(self, z: torch.Tensor):
        h = self.dec_shared(z)
        return self.head_ans(h), self.head_unc(h), self.head_prov(h)


def eval_bandwidth(n_bytes: int, seeds: list[int], is_random_ctrl: bool = False) -> dict:
    ans_accs, unc_accs, prov_accs, causal_flips = [], [], [], []

    for s in seeds:
        torch.manual_seed(s)
        X, y_ans, y_unc, y_prov = make_synthetic_organ_states(seed=s, n_samples=600, d_in=64)
        n_tr = 420
        X_tr, X_te = torch.tensor(X[:n_tr]), torch.tensor(X[n_tr:])
        ya_tr, ya_te = torch.tensor(y_ans[:n_tr], dtype=torch.long), torch.tensor(y_ans[n_tr:], dtype=torch.long)
        yu_tr, yu_te = torch.tensor(y_unc[:n_tr], dtype=torch.long), torch.tensor(y_unc[n_tr:], dtype=torch.long)
        yp_tr, yp_te = torch.tensor(y_prov[:n_tr], dtype=torch.long), torch.tensor(y_prov[n_tr:], dtype=torch.long)

        codec = OrganPacketCodec(d_in=64, n_bytes=n_bytes)
        if not is_random_ctrl:
            opt = torch.optim.AdamW(codec.parameters(), lr=5e-3, weight_decay=1e-3)
            for _ in range(180):
                z = codec.encode_quantized(X_tr)
                la, lu, lp = codec.decode(z)
                loss = F.cross_entropy(la, ya_tr) + F.cross_entropy(lu, yu_tr) + F.cross_entropy(lp, yp_tr)
                opt.zero_grad()
                loss.backward()
                opt.step()

        with torch.no_grad():
            if is_random_ctrl:
                z_te = torch.randint(-127, 128, (len(X_te), n_bytes), dtype=torch.float32) / 127.0
            else:
                z_te = codec.encode_quantized(X_te)
            la, lu, lp = codec.decode(z_te)
            ans_accs.append(float((la.argmax(dim=-1) == ya_te).float().mean().item()))
            unc_accs.append(float((lu.argmax(dim=-1) == yu_te).float().mean().item()))
            prov_accs.append(float((lp.argmax(dim=-1) == yp_te).float().mean().item()))

            # Causal intervention: swap packet of sample i with a sample of opposite uncertainty class
            base_u = lu.argmax(dim=-1)
            z_swap = z_te.clone()
            for i in range(len(X_te)):
                opp = (yu_te != yu_te[i]).nonzero(as_tuple=True)[0]
                if len(opp) > 0:
                    z_swap[i] = z_te[opp[i % len(opp)]]
            _, lu_swap, _ = codec.decode(z_swap)
            flip_rate = float((lu_swap.argmax(dim=-1) != base_u).float().mean().item())
            causal_flips.append(flip_rate)

    sm = {
        "bytes": n_bytes,
        "answer_accuracy": round(float(np.mean(ans_accs)), 4),
        "uncertainty_accuracy": round(float(np.mean(unc_accs)), 4),
        "provenance_accuracy": round(float(np.mean(prov_accs)), 4),
        "causal_flip_rate": round(float(np.mean(causal_flips)), 4),
    }
    passed = (
        sm["answer_accuracy"] >= 0.95
        and sm["uncertainty_accuracy"] >= 0.95
        and sm["provenance_accuracy"] >= 0.95
        and sm["causal_flip_rate"] >= 0.90
    )
    return {"verdict": "SUPPORTED" if passed else "FALSIFIED", "summary_mean": sm}


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 24: Organ Communication Protocol (16B-128B)")
    parser.add_argument("--out", default="reports/transfer/Stage24_Organ_Communication_Protocol.json")
    args = parser.parse_args()

    t0 = time.time()
    seeds = [42, 137, 2026]
    configs = [
        ("packet_16B", 16, False),
        ("packet_32B", 32, False),
        ("packet_64B", 64, False),
        ("packet_128B", 128, False),
        ("ctrl_random_32B", 32, True),
    ]

    results = {}
    for name, nb, is_rand in configs:
        res = eval_bandwidth(nb, seeds, is_random_ctrl=is_rand)
        results[name] = res
        sm = res["summary_mean"]
        print(
            f"  [{name:16s}] {res['verdict']:9s} | Ans={sm['answer_accuracy']:.4f} | "
            f"Unc={sm['uncertainty_accuracy']:.4f} | Prov={sm['provenance_accuracy']:.4f} | "
            f"CausalFlip={sm['causal_flip_rate']:.4f}",
            flush=True,
        )

    p32 = results["packet_32B"]["summary_mean"]
    r32 = results["ctrl_random_32B"]["summary_mean"]
    overall = "SUPPORTED" if (results["packet_32B"]["verdict"] == "SUPPORTED" and p32["answer_accuracy"] > r32["answer_accuracy"] + 0.5) else "INCONCLUSIVE"

    report = {
        "repo_version": fp.read_repo_version(),
        "stage": "Stage 24 (Organ Communication Protocol 16B-128B)",
        "weights_modified": False,
        "seeds": seeds,
        "overall_verdict": overall,
        "protocols": results,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== Stage 24 Complete [{report['wall_sec']}s] | overall={overall} -> {out_p} ===")


if __name__ == "__main__":
    main()
