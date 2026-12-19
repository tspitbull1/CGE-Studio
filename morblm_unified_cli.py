#!/usr/bin/env python3
"""
MorbLM v1.0 Unified Runtime CLI (CPU-first)
Combines:
  - Frozen Backbone: MorbLM_v0.4b_sft (10.3M, 0% base weights modified)
  - Stage 13 iWSP Organs: IWS-01 (eq), IWS-02 (max/delta), IWS-03 (add/sub), IWS-08 (MEM-10)
  - Stage 14.4 Compiled Organ: 10-neuron ABSTAIN detector + Unsupervised MorbLM->GuppyLM Socket
  - Stage 15b Contrastive View Adapter: 384->64 negation-aware semantic similarity
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from models.guppy.loader import format_chatml, load_guppy
from scripts.run_iws07_text_bottleneck import SPECS, reconstruct_from_spec
from scripts.run_iws08_mem10_hybrid import solve_mem10_item
from scripts.run_stage14_2_feature_to_organ import ExtractedFeatureOrgan


class MorbLMv1Runtime:
    """Unified CPU-first runtime for MorbLM v1.0."""

    def __init__(
        self,
        model_path: str = "/home/bromidze/CGE_DATA/validated_models/MorbLM_v0.4b_sft.pt",
        bundle_path: str = "/home/bromidze/CGE_DATA/validated_models/MorbLM_v1_0_bundle.pt",
        onnx_l5_path: str = "/home/bromidze/CGE_DATA/validated_models/MorbLM_v0.4b_L5_int8.onnx",
        lazy_backbone: bool = True,
    ):
        self.model_path = Path(model_path)
        self.bundle_path = Path(bundle_path)
        self.onnx_l5_path = Path(onnx_l5_path)
        self.ort_session = None

        # Stage 13 iWSP organs (reconstructed deterministically from text specs)
        self.eq_net = reconstruct_from_spec("iws01_equality", SPECS["iws01_equality"])
        self.arith_net = reconstruct_from_spec("iws02_max_delta", SPECS["iws02_max_delta"])
        self.addsub_net = reconstruct_from_spec("iws03_add_sub", SPECS["iws03_add_sub"])

        # Lazy-loaded frozen backbone + Stage 14.4 organ + Stage 15b View Adapter
        self._backbone_loaded = False
        self.model = None
        self.cfg = None
        self.tok = None
        self.layer_idx = 5
        self.abstain_organ = None
        self.socket = None
        self.view_adapter = None

        if not lazy_backbone:
            self._ensure_backbone()

    def _ensure_backbone(self) -> None:
        if self._backbone_loaded:
            return
        self.model, self.cfg, self.tok, *_ = load_guppy(str(self.model_path))
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()

        if self.bundle_path.exists():
            b = torch.load(str(self.bundle_path), map_location="cpu", weights_only=False)
            self.layer_idx = int(b["layer"])
            spec = json.loads(b["stage14_4_spec"])

            organ = ExtractedFeatureOrgan(b["sae_b_dec"], b["sae_w_rows"], b["sae_b_rows"])
            with torch.no_grad():
                organ.head.weight.copy_(torch.tensor([spec["head_weight"]], dtype=torch.float32))
                organ.head.bias.copy_(torch.tensor([spec["head_bias"]], dtype=torch.float32))
            organ.eval()
            self.abstain_organ = organ

            sock = nn.Linear(b["d_model"], b["d_model"])
            sock.load_state_dict(b["socket_morb_state"])
            sock.eval()
            self.socket = sock

            va = nn.Linear(b["d_model"], 64)
            va.load_state_dict(b["view_adapter_state"])
            va.eval()
            self.view_adapter = va

        if self.onnx_l5_path.exists():
            try:
                import onnxruntime as ort
                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                opts.intra_op_num_threads = 4
                self.ort_session = ort.InferenceSession(
                    str(self.onnx_l5_path), sess_options=opts, providers=["CPUExecutionProvider"]
                )
            except Exception:
                self.ort_session = None

        self._backbone_loaded = True

    def _extract_l5(self, text: str) -> torch.Tensor:
        self._ensure_backbone()
        ids = self.tok.encode(format_chatml(text)).ids[-self.cfg.max_seq_len:]
        if self.ort_session is not None:
            import numpy as np
            out = self.ort_session.run(None, {"input_ids": np.array([ids], dtype=np.int64)})[0]
            return torch.from_numpy(out)
        rep = []

        def hook(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            rep.append(h[:, -1, :].detach().float().cpu())

        h_reg = self.model.blocks[self.layer_idx].register_forward_hook(hook)
        with torch.no_grad():
            ids = self.tok.encode(format_chatml(text)).ids[-self.cfg.max_seq_len:]
            self.model(torch.tensor([ids], dtype=torch.long))
        h_reg.remove()
        return rep[0]

    def abstain_probability(self, text: str) -> float:
        """Uses Stage 14.4 compiled organ + Socket on frozen MorbLM L5."""
        h = self._extract_l5(text)
        if self.abstain_organ is None or self.socket is None:
            return -1.0
        with torch.no_grad():
            logit = self.abstain_organ(self.socket(h))
            return round(float(torch.sigmoid(logit).item()), 4)

    def compare_views(self, text_a: str, text_b: str) -> dict:
        """Uses Stage 15b Contrastive View Adapter (384->64) to measure negation-aware similarity."""
        ha = self._extract_l5(text_a)
        hb = self._extract_l5(text_b)
        raw_cos = float(F.cosine_similarity(ha, hb, dim=-1).item())
        with torch.no_grad():
            za = F.normalize(self.view_adapter(ha), dim=-1)
            zb = F.normalize(self.view_adapter(hb), dim=-1)
            jepa_cos = float((za * zb).sum(dim=-1).item())
        verdict = "EQUIVALENT (Good-view)" if jepa_cos >= 0.5 else "CONTRADICTORY / DIFFERENT (Bad-view)"
        return {
            "raw_l5_cosine": round(raw_cos, 4),
            "stage15b_adapter_cosine": round(jepa_cos, 4),
            "verdict": verdict,
        }

    def route_and_answer(self, query: str, with_abstain_audit: bool = False) -> dict:
        t0 = time.perf_counter()
        q = query.strip()

        # 1. Structured MEM-10 facts -> IWS-08 solver
        if "Факти:" in q and "Питання:" in q:
            ans = solve_mem10_item(q, self.eq_net, self.arith_net)
            res = {"route": "iws08_mem10", "answer": ans}
            if with_abstain_audit:
                res["stage14_4_abstain_prob"] = self.abstain_probability(q)
            res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return res

        # 2. Arithmetic / comparison micro-queries -> IWS-01/02/03
        m_add = re.search(r"(-?\d+(?:\.\d+)?)\s*([+\-])\s*(-?\d+(?:\.\d+)?)", q)
        if m_add:
            a, op, b = float(m_add.group(1)), m_add.group(2), float(m_add.group(3))
            with torch.no_grad():
                out = self.addsub_net(torch.tensor([[a, b]]))[0]
                val = out[0].item() if op == "+" else out[1].item()
            return {
                "route": "iws03_add_sub",
                "answer": str(int(round(val)) if abs(val - round(val)) < 1e-4 else round(val, 4)),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        m_cmp = re.search(r"(?:max|delta|порівняй)\s*\(?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)?", q, re.I)
        if m_cmp:
            a, b = float(m_cmp.group(1)), float(m_cmp.group(2))
            with torch.no_grad():
                out = self.arith_net(torch.tensor([[a, b]]))[0]
                eq = self.eq_net(torch.tensor([[a, b]])).item() > 0.0
            return {
                "route": "iws01_02_cmp",
                "answer": f"max={round(out[0].item(), 4)}, delta={round(out[1].item(), 4)}, equal={eq}",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # 3. Fallback: Stage 14.4 ABSTAIN audit on frozen backbone
        prob = self.abstain_probability(q)
        return {
            "route": "stage14_4_abstain_audit",
            "stage14_4_abstain_prob": prob,
            "answer": "ABSTAIN (insufficient structured evidence)" if prob >= 0.5 else "PASS_TO_GENERATION",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def info(self) -> dict:
        return {
            "runtime": "MorbLM v1.0 Unified Runtime",
            "frozen_backbone": str(self.model_path),
            "base_weights_modified_pct": 0.0,
            "iwsp_organs": ["iws01_equality (11p)", "iws02_max_delta (15p)", "iws03_add_sub (6p)", "iws08_mem10"],
            "bundle_loaded": self.bundle_path.exists(),
            "bundle_path": str(self.bundle_path),
            "components": ["Stage 14.4 Compiled ABSTAIN Organ + Socket", "Stage 15b Contrastive View Adapter (384->64)"],
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="MorbLM v1.0 Unified Runtime CLI")
    parser.add_argument("--info", action="store_true", help="Show MorbLM v1.0 runtime passport")
    parser.add_argument("--query", type=str, help="Run a single query through MorbLM v1.0")
    parser.add_argument("--abstain-audit", action="store_true", help="Attach Stage 14.4 ABSTAIN probability")
    parser.add_argument("--compare-views", nargs=2, metavar=("TEXT_A", "TEXT_B"), help="Compare two texts via Stage 15b View Adapter")
    args = parser.parse_args()

    rt = MorbLMv1Runtime(lazy_backbone=True)
    if args.info:
        print(json.dumps(rt.info(), indent=2, ensure_ascii=False))
        return
    if args.compare_views:
        print(json.dumps(rt.compare_views(args.compare_views[0], args.compare_views[1]), indent=2, ensure_ascii=False))
        return
    if args.query:
        print(json.dumps(rt.route_and_answer(args.query, with_abstain_audit=args.abstain_audit), indent=2, ensure_ascii=False))
        return

    print("MorbLM v1.0 Interactive CLI (type 'exit' to quit)")
    while True:
        try:
            q = input("\n> ").strip()
        except EOFError:
            break
        if not q or q.lower() in ("exit", "quit"):
            break
        print(json.dumps(rt.route_and_answer(q, with_abstain_audit=args.abstain_audit), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
