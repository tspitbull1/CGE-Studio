#!/usr/bin/env python3
"""
MorbLM Runtime v1.0 Adapter for GuppyLM Desktop Companion (pokemon_companion_app.py).
Acts as a thread-safe Tier-0 fast router before heavy local LLMs (Qwen / Lapa):
  - iWSP Fast Path (0.1–0.8 ms): exact arithmetic, comparisons, structured MEM-10
  - Stage 14.4 ABSTAIN & Stage 15b View Check: fast L5 audit without generation
  - Escalation: returns handled=False for open-ended chat so Qwen/Lapa takes over
"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from typing import Any


def _ensure_cge_path(cge_studio_dir: str | Path | None = None) -> Path:
    root = Path(cge_studio_dir or os.environ.get("CGE_STUDIO_DIR", str(Path.home() / "CGE-Studio"))).expanduser().resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


class MorbLMCompanionAdapter:
    """Drop-in Tier-0 adapter connecting MorbLMv1Runtime to pokemon_companion_app.py."""

    def __init__(
        self,
        cge_studio_dir: str | Path | None = None,
        escalate_open_ended: bool = True,
        lazy_backbone: bool = True,
        abstain_threshold: float = 0.75,
    ):
        self.cge_root = _ensure_cge_path(cge_studio_dir)
        self.escalate_open_ended = escalate_open_ended
        self.abstain_threshold = abstain_threshold
        self._lock = threading.Lock()

        from morblm_unified_cli import MorbLMv1Runtime

        self.rt = MorbLMv1Runtime(lazy_backbone=lazy_backbone, verify_integrity=True)

    def handle_message(
        self,
        user_text: str,
        memory_fact: str | None = None,
        audit_before_escalate: bool = False,
    ) -> dict[str, Any]:
        """
        Main entry point for pokemon_companion_app.py.
        Returns:
            {
              "handled": bool,       # True -> show 'answer' directly; False -> pass to Qwen/Lapa
              "route": str,          # iws03_add_sub | iws01_02_cmp | iws08_mem10 | view_conflict | escalate_to_llm | ...
              "answer": str | None,
              "emotion": str,        # suggested sprite state: happy | neutral | confused | alert | thinking
              "latency_ms": float,
              "meta": dict,
            }
        """
        t0 = time.perf_counter()
        q = (user_text or "").strip()
        if not q:
            return self._pack(False, "empty", None, "neutral", t0)

        with self._lock:
            # 1. Fast iWSP paths (0% backbone overhead, <1 ms)
            if "Факти:" in q and "Питання:" in q:
                res = self.rt.route_and_answer(q, with_abstain_audit=False)
                emo = "confused" if res["answer"] == "ABSTAIN" else "happy"
                return self._pack(True, res["route"], res["answer"], emo, t0, meta=res)

            if self.rt._STRICT_ARITH_RE.match(q) or self.rt._STRICT_CMP_RE.match(q):
                res = self.rt.route_and_answer(q, with_abstain_audit=False)
                return self._pack(True, res["route"], res["answer"], "happy", t0, meta=res)

            # 2. Optional semantic conflict check against a pinned memory fact (Stage 15b)
            if memory_fact:
                cmp = self.rt.compare_views(memory_fact, q)
                if cmp["stage15b_adapter_cosine"] < 0.5:
                    return self._pack(
                        True,
                        "stage15b_view_conflict",
                        f"Увага: це суперечить збереженому факту ({memory_fact}).",
                        "alert",
                        t0,
                        meta=cmp,
                    )

            # 3. Open-ended Ukrainian query -> escalate to Qwen / Lapa LLM
            if self.escalate_open_ended:
                meta: dict[str, Any] = {}
                if audit_before_escalate:
                    prob = self.rt.abstain_probability(q)
                    meta["stage14_4_abstain_prob"] = prob
                    if prob >= self.abstain_threshold:
                        return self._pack(
                            True,
                            "stage14_4_abstain_gate",
                            "Недостатньо перевірених даних для точної відповіді.",
                            "confused",
                            t0,
                            meta=meta,
                        )
                return self._pack(False, "escalate_to_llm", None, "thinking", t0, meta=meta)

            # 4. Offline micro-mode fallback (MorbLM_v0.4b_sft greedy generation)
            res = self.rt.route_and_answer(q, with_abstain_audit=True, max_new_tokens=24)
            emo = "confused" if res["route"] == "stage14_4_abstain_gate" else "neutral"
            return self._pack(True, res["route"], res["answer"], emo, t0, meta=res)

    def check_fact_conflict(self, fact_a: str, fact_b: str) -> dict[str, Any]:
        """Direct access to Stage 15b negation-aware view comparison."""
        with self._lock:
            return self.rt.compare_views(fact_a, fact_b)

    def status(self) -> dict[str, Any]:
        """Returns runtime passport for companion status/debug panel."""
        with self._lock:
            return self.rt.info()

    @staticmethod
    def _pack(
        handled: bool,
        route: str,
        answer: str | None,
        emotion: str,
        t0: float,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "handled": handled,
            "route": route,
            "answer": answer,
            "emotion": emotion,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "meta": meta or {},
        }


if __name__ == "__main__":
    import json

    adapter = MorbLMCompanionAdapter(escalate_open_ended=True, lazy_backbone=True)
    tests = [
        ("347 + 589", None),
        ("max(250, 180)", None),
        ("Привіт, розкажи щось про Пікачу!", None),
        (
            "Параметр ZephyrRT.ttl_sec НЕ дорівнює 120, його значення змінено на 300.",
            "Факт: ZephyrRT.ttl_sec = 120.",
        ),
    ]
    for msg, mem in tests:
        out = adapter.handle_message(msg, memory_fact=mem)
        print(json.dumps({"input": msg[:48], **out}, ensure_ascii=False))
