#!/usr/bin/env python3
"""
MorbLM Modular Cognitive Runtime CLI (v2.2.0).
Integrates verified CGE-Studio organs under NO_GO_WEIGHT_UPDATE:
  - Cognitive Router (strict prose guard)
  - Arithmetic Organ (Stage 22 iWSP Decimal AST + Units + Percentages)
  - Semantic Verifier Organ (Stage 21b OOD Negation & Contradiction)
  - Evidence Memory Organ (Stage 19 / MEM-12d Temporal + Provenance + Multi-hop)
  - 32-Byte Organ Communication Packet (Stage 24)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stage21b_structured_semantic_verifier as s21b
import run_stage22_iwsp_generalization as s22

ROUTE_CODES = {"PROSE_PASS_TO_LLM": 0, "ARITHMETIC": 1, "SEMANTIC_VERIFY": 2, "MEMORY_QUERY": 3}


def encode_32b_packet(route: str, answer: str, abstain: bool, confidence: float = 1.0, prov_id: int = 0) -> bytes:
    """Packs organ output metadata into an exact 32-byte binary frame."""
    r_code = ROUTE_CODES.get(route, 0)
    conf_u8 = max(0, min(255, int(round(confidence * 255))))
    header = struct.pack(">BBBB", r_code, 1 if abstain else 0, conf_u8, prov_id & 0xFF)
    digest = hashlib.sha256(f"{route}|{answer}|{abstain}|{prov_id}".encode("utf-8")).digest()[:28]
    pkt = header + digest
    assert len(pkt) == 32
    return pkt


def decode_32b_header(pkt: bytes) -> dict:
    assert len(pkt) == 32
    r_code, abstain, conf_u8, prov_id = struct.unpack(">BBBB", pkt[:4])
    inv = {v: k for k, v in ROUTE_CODES.items()}
    return {
        "route": inv.get(r_code, "UNKNOWN"),
        "abstain": bool(abstain),
        "confidence": round(conf_u8 / 255.0, 4),
        "prov_id": prov_id,
        "packet_hex": pkt.hex(),
    }


def solve_memory_graph(query: str, facts: list[str]) -> tuple[str, bool, int]:
    """
    Parses structured facts: 't=<int> | <E>.<A> = <V> | джерело=<SRC>'
    Supports latest-timestamp resolution, contradiction -> ABSTAIN, and 2-hop lookup.
    """
    records = []
    pat = re.compile(r"t=(\d+)\s*\|\s*([^\.\s]+)\.([^\s=]+)\s*=\s*([^\|\s]+)\s*\|\s*джерело=([^\s]+)")
    for line in facts:
        m = pat.search(line)
        if m:
            records.append({"t": int(m.group(1)), "e": m.group(2), "a": m.group(3), "v": m.group(4), "src": m.group(5)})

    def _lookup(ent: str, attr: str) -> tuple[str, bool, int]:
        hits = [r for r in records if r["e"] == ent and r["a"] == attr]
        if not hits:
            return "ABSTAIN", True, 0
        max_t = max(r["t"] for r in hits)
        latest = [r for r in hits if r["t"] == max_t]
        vals = {(r["v"], r["src"]) for r in latest}
        if len({r["v"] for r in latest}) > 1:
            return "ABSTAIN", True, 0
        v, src = next(iter(vals))
        prov_id = {"SRC-A": 1, "SRC-B": 2, "SRC-C": 3}.get(src, 0)
        return f"{v} | {src}", False, prov_id

    # Multi-hop query: "Яке значення <attr> має вузол, на який вказує <ent>?"
    m_hop = re.search(r"значення\s+([^\s]+)\s+має\s+вузол,\s+на\s+який\s+вказує\s+([^\?\.\s]+)", query)
    if m_hop:
        attr, e1 = m_hop.group(1), m_hop.group(2)
        hop1, abst1, _ = _lookup(e1, "вузол")
        if abst1:
            return "ABSTAIN", True, 0
        e2 = hop1.split("|")[0].strip()
        return _lookup(e2, attr)

    # Direct query: "<Entity>.<Attr>"
    m_dir = re.search(r"([A-Za-zА-Яа-яІіЇїЄєҐґ0-9_-]+)\.([A-Za-zА-Яа-яІіЇїЄєҐґ0-9_-]+)", query)
    if m_dir:
        return _lookup(m_dir.group(1), m_dir.group(2))

    return "ABSTAIN", True, 0


def run_modular_runtime(query: str, memory_facts: list[str] | None = None, verify_mode: bool = False) -> dict:
    # 1. Explicit memory query if facts provided
    if memory_facts is not None:
        ans, abst, prov_id = solve_memory_graph(query, memory_facts)
        pkt = encode_32b_packet("MEMORY_QUERY", ans, abst, confidence=1.0, prov_id=prov_id)
        return {"route": "MEMORY_QUERY", "answer": ans, "abstain": abst, "packet": decode_32b_header(pkt)}

    # 2. Explicit semantic verification mode
    if verify_mode:
        lbl, reason = s21b.verify_semantic_claim(query)
        ans = f"{'VERIFIED' if lbl == 1 else 'REJECTED'} ({reason})"
        pkt = encode_32b_packet("SEMANTIC_VERIFY", ans, abstain=(lbl == 0), confidence=1.0)
        return {"route": "SEMANTIC_VERIFY", "label": lbl, "reason": reason, "answer": ans, "packet": decode_32b_header(pkt)}

    # 3. Strict Arithmetic Organ (Stage 22 iWSP + Prose Guard)
    routed, ans = s22.iwsp_router_and_verifier(query)
    if routed:
        pkt = encode_32b_packet("ARITHMETIC", ans, abstain=(ans == "ABSTAIN"), confidence=1.0)
        return {"route": "ARITHMETIC", "answer": ans, "abstain": (ans == "ABSTAIN"), "packet": decode_32b_header(pkt)}

    # 4. Prose Guard -> Pass through to base LLM without interference
    pkt = encode_32b_packet("PROSE_PASS_TO_LLM", "PASS_TO_LLM", abstain=False, confidence=1.0)
    return {"route": "PROSE_PASS_TO_LLM", "answer": "PASS_TO_LLM", "abstain": False, "packet": decode_32b_header(pkt)}


def main() -> None:
    parser = argparse.ArgumentParser(description="MorbLM Modular Cognitive Runtime CLI")
    parser.add_argument("query", help="User query or expression")
    parser.add_argument("--fact", action="append", default=None, help="Structured memory fact (repeatable)")
    parser.add_argument("--verify", action="store_true", help="Run Stage 21b Semantic Verifier")
    args = parser.parse_args()
    res = run_modular_runtime(args.query, memory_facts=args.fact, verify_mode=args.verify)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
