#!/usr/bin/env python3
"""Auto-generates reports/audit/experiment_registry.json with explicit verdict breakdown."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import fgl_protocol as fp


def _extract_verdict(data: dict) -> str:
    for candidate in (
        data.get("overall_verdict"),
        data.get("verdict"),
        (data.get("auditor_summary") or {}).get("status") if isinstance(data.get("auditor_summary"), dict) else None,
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
        if isinstance(candidate, dict):
            for subkey in ("overall_verdict", "verdict", "status"):
                subval = candidate.get(subkey)
                if isinstance(subval, str) and subval.strip():
                    return subval.strip()
    return "RECORDED"


def main() -> None:
    entries = []
    counts: Counter[str] = Counter()
    for p in sorted((ROOT / "reports").rglob("*.json")):
        if p.name == "experiment_registry.json":
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        verdict = _extract_verdict(data)
        counts[verdict] += 1
        entries.append(
            {
                "report": p.relative_to(ROOT).as_posix(),
                "stage": data.get("stage", p.stem),
                "repo_version": data.get("repo_version", "unknown"),
                "verdict": str(verdict),
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
        )

    reg = {
        "repo_version": fp.read_repo_version(),
        "total_reports": len(entries),
        "status_counts": dict(sorted(counts.items())),
        "note": "Indexed != Verified. Only entries with verdict SUPPORTED/PASS represent confirmed claims; FALSIFIED/INCONCLUSIVE are preserved as negative results.",
        "reports": entries,
    }
    out_p = ROOT / "reports" / "audit" / "experiment_registry.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {out_p} | total={len(entries)} | counts={reg['status_counts']}")


if __name__ == "__main__":
    main()
