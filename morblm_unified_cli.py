#!/usr/bin/env python3
"""
MorbLM Runtime v1.0 Unified CLI (CGE Studio, CPU-first; version read from VERSION)
- Frozen Backbone: MorbLM_v0.4b_sft (10.3M, 0% base weights modified, SHA-256 verified)
- Stage 13 iWSP Organs: IWS-01 (eq), IWS-02 (max/delta), IWS-03 (add/sub), IWS-08 (MEM-10)
- Stage 14.4 Compiled Organ: 10-neuron ABSTAIN detector + Unsupervised Socket (SHA-256 verified)
- Stage 15b JEPA-inspired Contrastive View Adapter (384->64, SHA-256 verified)
- Real autoregressive generative fallback for open-ended queries
"""

import argparse
import hashlib
import json
import os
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


def _repo_version() -> str:
    vf = ROOT / "VERSION"
    return vf.read_text(encoding="utf-8").strip() if vf.exists() else "unknown"


def _default_data_dir() -> Path:
    return Path(os.environ.get("CGE_DATA_DIR", str(Path.home() / "CGE_DATA")))


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _tensors_sha256(state_dict: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(state_dict.keys()):
        h.update(k.encode("utf-8"))
        h.update(state_dict[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class MorbLMv1Runtime:
    """Unified CPU-first runtime for MorbLM Runtime v1.0 with full SHA-256 integrity verification."""

    _STRICT_ARITH_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*([+\-])\s*(-?\d+(?:\.\d+)?)\s*=?\s*$")
    _STRICT_CMP_RE = re.compile(
        r"^\s*(?:max|delta|порівняй)\s*\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)\s*$", re.I
    )
    _STRICT_MEM10_FACT_LINE_RE = re.compile(r"[A-Za-zА-Яа-яІіЇїЄє0-9_]+\.[A-Za-zА-Яа-яІіЇїЄє0-9_]+\s*=\s*[^\s;\n]+")

    def __init__(
        self,
        model_path: str | Path | None = None,
        bundle_path: str | Path | None = None,
        onnx_l5_path: str | Path | None = None,
        lazy_backbone: bool = True,
        verify_integrity: bool = True,
    ):
        data_dir = _default_data_dir()
        self.model_path = Path(model_path) if model_path else data_dir / "validated_models/MorbLM_v0.4b_sft.pt"
        self.bundle_path = Path(bundle_path) if bundle_path else data_dir / "validated_models/MorbLM_v1_0_bundle.pt"
        self.onnx_l5_path = Path(onnx_l5_path) if onnx_l5_path else data_dir / "validated_models/MorbLM_v0.4b_L5_int8.onnx"
        self.verify_integrity = verify_integrity

        # Stage 13 iWSP organs (reconstructed deterministically from text specs)
        self.eq_net = reconstruct_from_spec("iws01_equality", SPECS["iws01_equality"])
        self.arith_net = reconstruct_from_spec("iws02_max_delta", SPECS["iws02_max_delta"])
        self.addsub_net = reconstruct_from_spec("iws03_add_sub", SPECS["iws03_add_sub"])

        self._backbone_loaded = False
        self.model = None
        self.cfg = None
        self.tok = None
        self.layer_idx = 5
        self.abstain_organ = None
        self.socket = None
        self.view_adapter = None
        self.ort_session = None
        self.bundle_verified = False
        self.backbone_verified = False
        self.onnx_verified = False

        if not lazy_backbone:
            self._ensure_backbone()

    @classmethod
    def is_valid_mem10_schema(cls, text: str) -> bool:
        q = (text or "").strip()
        if "Факти:" not in q or "Питання:" not in q:
            return False
        after_facts = q.split("Факти:", 1)[1]
        if "Питання:" not in after_facts:
            return False
        facts_block, q_block = after_facts.split("Питання:", 1)
        clauses = [c.strip().lstrip("-").strip() for c in re.split(r"[;\n]+", facts_block) if c.strip()]
        if not clauses:
            return False
        if not all(cls._STRICT_MEM10_FACT_LINE_RE.search(c) for c in clauses):
            return False
        return bool(re.search(r"[A-Za-zА-Яа-яІіЇїЄє0-9_]+\.[A-Za-zА-Яа-яІіЇїЄє0-9_]+", q_block.strip()))

    def _verify_bundle(self, b: dict) -> None:
        m = b.get("manifest")
        if not m:
            raise ValueError("Runtime bundle is missing SHA-256 manifest (rebuild via build_morblm_v1_bundle.py)")

        # 1. Verify frozen backbone file SHA-256 against manifest
        if not self.model_path.exists():
            raise FileNotFoundError(f"Backbone file not found: {self.model_path}")
        got_backbone = _file_sha256(self.model_path)
        exp_backbone = m.get("backbone_sha256")
        if not exp_backbone or got_backbone != exp_backbone:
            raise ValueError(f"Backbone SHA-256 mismatch: {got_backbone} != {exp_backbone}")
        self.backbone_verified = True

        # 2. Verify all bundle tensor & spec hashes
        sae_slice = {"b_dec": b["sae_b_dec"], "w_rows": b["sae_w_rows"], "b_rows": b["sae_b_rows"]}
        checks = [
            ("sae_slice", _tensors_sha256(sae_slice), m["sae_slice_sha256"]),
            ("socket", _tensors_sha256(b["socket_morb_state"]), m["socket_sha256"]),
            ("view_adapter", _tensors_sha256(b["view_adapter_state"]), m["view_adapter_sha256"]),
            ("stage14_4_spec", hashlib.sha256(b["stage14_4_spec"].encode("utf-8")).hexdigest(), m["stage14_4_spec_sha256"]),
        ]
        for name, got, expected in checks:
            if got != expected:
                raise ValueError(f"Bundle integrity check failed for {name}: {got} != {expected}")
        self.bundle_verified = True

    def verify_integrity_only(self) -> dict:
        """Runs SHA-256 verification of backbone + bundle without loading full model weights."""
        if not self.bundle_path.exists():
            return {"ok": False, "error": f"bundle_not_found: {self.bundle_path}"}
        try:
            b = torch.load(str(self.bundle_path), map_location="cpu", weights_only=False)
            self._verify_bundle(b)
            return {"ok": True, "backbone_verified_sha256": self.backbone_verified, "bundle_verified_sha256": self.bundle_verified}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def _verify_external_manifest(self) -> None:
        ext_p = ROOT / "artifacts_manifest.json"
        sig_p = ROOT / "artifacts_manifest.json.sig"
        pub_p = ROOT / "artifacts_manifest.pub"
        if not ext_p.exists():
            raise FileNotFoundError(f"Fail-closed: external manifest missing: {ext_p}")
        raw_bytes = ext_p.read_bytes()
        if sig_p.exists() and pub_p.exists():
            import base64
            from cryptography.hazmat.primitives import serialization
            pub = serialization.load_pem_public_key(pub_p.read_bytes())
            pub.verify(base64.b64decode(sig_p.read_text(encoding="utf-8").strip()), raw_bytes)
        else:
            raise FileNotFoundError("Fail-closed: Ed25519 signature or public key missing for artifacts_manifest.json")

        ext = json.loads(raw_bytes.decode("utf-8")).get("artifacts_sha256", {})
        checks = [
            ("backbone", self.model_path, True),
            ("bundle", self.bundle_path, True),
            ("onnx_l5", getattr(self, "data_dir", self.model_path.parent.parent) / "validated_models/MorbLM_v0.4b_L5_int8.onnx", False),
            ("stage17_3_adv_adapter", getattr(self, "data_dir", self.model_path.parent.parent) / "validated_models/MorbLM_stage17_3_adv_adapter.pt", False),
        ]
        for key, fpath, required in checks:
            expected = ext.get(key)
            if not expected:
                continue
            if not fpath.exists():
                if required:
                    raise FileNotFoundError(f"Fail-closed: required artifact missing: {fpath}")
                continue
            got = _file_sha256(fpath)
            if got != expected:
                raise ValueError(f"External manifest {key} SHA-256 mismatch: {got} != {expected}")
            if key == "backbone":
                self.backbone_verified = True
            elif key == "bundle":
                self.bundle_verified = True

    def _ensure_backbone(self) -> None:
        if self._backbone_loaded:
            return
        if self.verify_integrity:
            self._verify_external_manifest()
        self.model, self.cfg, self.tok, *_ = load_guppy(str(self.model_path))
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()

        manifest = {}
        if self.bundle_path.exists():
            b = torch.load(str(self.bundle_path), map_location="cpu", weights_only=False)
            manifest = b.get("manifest", {})
            if self.verify_integrity:
                self._verify_bundle(b)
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

        # Only load ONNX L5 if its SHA-256 is explicitly pinned & verified in manifest
        exp_onnx = manifest.get("onnx_l5_sha256")
        if self.onnx_l5_path.exists() and exp_onnx and _file_sha256(self.onnx_l5_path) == exp_onnx:
            try:
                import onnxruntime as ort
                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                opts.intra_op_num_threads = 4
                self.ort_session = ort.InferenceSession(
                    str(self.onnx_l5_path), sess_options=opts, providers=["CPUExecutionProvider"]
                )
                self.onnx_verified = True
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
        try:
            with torch.no_grad():
                self.model(torch.tensor([ids], dtype=torch.long))
        finally:
            h_reg.remove()
        return rep[0]

    def generate_fallback(self, text: str, max_new_tokens: int = 24) -> str:
        """Real autoregressive greedy fallback on frozen MorbLM_v0.4b_sft."""
        self._ensure_backbone()
        ids = self.tok.encode(format_chatml(text)).ids[-self.cfg.max_seq_len:]
        x = torch.tensor([ids], dtype=torch.long)
        gen_ids = []
        eos_id = self.tok.token_to_id("<|im_end|>")
        with torch.no_grad():
            for _ in range(max_new_tokens):
                out = self.model(x[:, -self.cfg.max_seq_len:])
                logits = out[0] if isinstance(out, tuple) else out
                nxt = int(logits[:, -1, :].argmax(dim=-1).item())
                if eos_id is not None and nxt == eos_id:
                    break
                gen_ids.append(nxt)
                x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
        return self.tok.decode(gen_ids).strip()

    def abstain_probability(self, text: str) -> float:
        h = self._extract_l5(text)
        if self.abstain_organ is None or self.socket is None:
            return -1.0
        with torch.no_grad():
            logit = self.abstain_organ(self.socket(h))
            return round(float(torch.sigmoid(logit).item()), 4)

    def compare_views(self, text_a: str, text_b: str) -> dict:
        self._ensure_backbone()
        if self.view_adapter is None:
            return {"error": "view_adapter_unavailable", "verdict": "UNAVAILABLE"}
        ha = self._extract_l5(text_a)
        hb = self._extract_l5(text_b)
        raw_cos = float(F.cosine_similarity(ha, hb, dim=-1).item())
        with torch.no_grad():
            za = F.normalize(self.view_adapter(ha), dim=-1)
            zb = F.normalize(self.view_adapter(hb), dim=-1)
            jepa_cos = float((za * zb).sum(dim=-1).item())
        verdict = "EQUIVALENT (Good-view)" if jepa_cos >= 0.5 else "DIFFERENT_OR_UNRELATED (Use Stage 17.3 hybrid check for contradiction)"
        return {
            "raw_l5_cosine": round(raw_cos, 4),
            "stage15b_adapter_cosine": round(jepa_cos, 4),
            "verdict": verdict,
        }

    def route_and_answer(self, query: str, with_abstain_audit: bool = False, max_new_tokens: int = 24) -> dict:
        t0 = time.perf_counter()
        q = query.strip()

        # 1. Strict structured MEM-10 facts -> IWS-08 solver
        if self.is_valid_mem10_schema(q):
            ans = solve_mem10_item(q, self.eq_net, self.arith_net)
            res = {"route": "iws08_mem10", "answer": ans}
            if with_abstain_audit:
                res["stage14_4_abstain_prob"] = self.abstain_probability(q)
            res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return res

        # 2. Strict pure arithmetic / comparison micro-queries -> IWS-01/02/03
        m_add = self._STRICT_ARITH_RE.match(q)
        if m_add:
            a, op, b = float(m_add.group(1)), m_add.group(2), float(m_add.group(3))
            if abs(a) <= 1e7 and abs(b) <= 1e7:
                with torch.no_grad():
                    out = self.addsub_net(torch.tensor([[a, b]]))[0]
                    val = out[0].item() if op == "+" else out[1].item()
                return {
                    "route": "iws03_add_sub",
                    "answer": str(int(round(val)) if abs(val - round(val)) < 1e-4 else round(val, 4)),
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

        m_cmp = self._STRICT_CMP_RE.match(q)
        if m_cmp:
            a, b = float(m_cmp.group(1)), float(m_cmp.group(2))
            if abs(a) <= 1e7 and abs(b) <= 1e7:
                with torch.no_grad():
                    out = self.arith_net(torch.tensor([[a, b]]))[0]
                    eq = self.eq_net(torch.tensor([[a, b]])).item() > 0.0
                return {
                    "route": "iws01_02_cmp",
                    "answer": f"max={round(out[0].item(), 4)}, delta={round(out[1].item(), 4)}, equal={eq}",
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

        # 3. Stage 14.4 ABSTAIN gate + real autoregressive generative fallback
        prob = self.abstain_probability(q)
        if prob >= 0.75:
            return {
                "route": "stage14_4_abstain_gate",
                "stage14_4_abstain_prob": prob,
                "answer": "ABSTAIN (insufficient structured evidence)",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        gen_text = self.generate_fallback(q, max_new_tokens=max_new_tokens)
        return {
            "route": "backbone_generative_fallback",
            "stage14_4_abstain_prob": prob,
            "answer": gen_text,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def info(self, run_verify: bool = True) -> dict:
        if run_verify and self.verify_integrity and not self.bundle_verified:
            self.verify_integrity_only()
        eq_p = sum(p.numel() for p in self.eq_net.parameters())
        ar_p = sum(p.numel() for p in self.arith_net.parameters())
        as_p = sum(p.numel() for p in self.addsub_net.parameters())
        bundle_kb = round(self.bundle_path.stat().st_size / 1024.0, 2) if self.bundle_path.exists() else 0.0
        model_kb = round(self.model_path.stat().st_size / 1024.0, 2) if self.model_path.exists() else 0.0
        return {
            "repo_version": _repo_version(),
            "runtime_version": "MorbLM Runtime v1.0",
            "backbone_version": "MorbLM v0.4b_sft (frozen, 0% modified)",
            "backbone_size_kb": model_kb,
            "bundle_size_kb": bundle_kb,
            "bundle_overhead_pct": round((bundle_kb / max(model_kb, 1e-6)) * 100.0, 2),
            "iwsp_organs_exact_params": {
                "iws01_equality": eq_p,
                "iws02_max_delta": ar_p,
                "iws03_add_sub": as_p,
                "total_iwsp_params": eq_p + ar_p + as_p,
            },
            "bundle_loaded": self.bundle_path.exists(),
            "backbone_verified_sha256": self.backbone_verified,
            "bundle_verified_sha256": self.bundle_verified,
            "onnx_int8_l5_verified": self.onnx_verified,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=f"MorbLM Runtime v1.0 Unified CLI ({_repo_version()})")
    parser.add_argument("--model", type=str, default=None, help="Path to frozen MorbLM backbone .pt")
    parser.add_argument("--bundle", type=str, default=None, help="Path to MorbLM v1.0 bundle .pt")
    parser.add_argument("--info", action="store_true", help="Show MorbLM Runtime v1.0 passport & verify SHA-256")
    parser.add_argument("--query", type=str, help="Run a single query through MorbLM Runtime v1.0")
    parser.add_argument("--abstain-audit", action="store_true", help="Attach Stage 14.4 ABSTAIN probability")
    parser.add_argument("--compare-views", nargs=2, metavar=("TEXT_A", "TEXT_B"), help="Compare two texts via Stage 15b adapter")
    args = parser.parse_args()

    rt = MorbLMv1Runtime(model_path=args.model, bundle_path=args.bundle, lazy_backbone=True)
    if args.info:
        print(json.dumps(rt.info(run_verify=True), indent=2, ensure_ascii=False))
        return
    if args.compare_views:
        print(json.dumps(rt.compare_views(args.compare_views[0], args.compare_views[1]), indent=2, ensure_ascii=False))
        return
    if args.query:
        print(json.dumps(rt.route_and_answer(args.query, with_abstain_audit=args.abstain_audit), indent=2, ensure_ascii=False))
        return

    print("MorbLM Runtime v1.0 Interactive CLI (type 'exit' to quit)")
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
