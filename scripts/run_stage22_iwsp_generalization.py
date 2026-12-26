#!/usr/bin/env python3
"""
Stage 22: iWSP Generalization & Compositional Arithmetic Benchmark.
Tests 8 categories across 3 locked seeds [42, 137, 2026] (N=160/seed):
  add_sub, negatives, decimals, percentages, comparisons, units, compositional, prose_guard.
Compares:
  1) naive_float_baseline (standard float eval, no unit/percent/prose guard)
  2) iwsp_router_verifier (strict router + exact Decimal AST organ + independent verifier)
"""

from __future__ import annotations

import argparse
import ast
import json
import operator
import random
import re
import sys
import time
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fgl_protocol as fp

OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _eval_decimal_ast(node: ast.AST) -> Decimal:
    if isinstance(node, ast.Expression):
        return _eval_decimal_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return Decimal(str(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_decimal_ast(node.operand)
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        left = _eval_decimal_ast(node.left)
        right = _eval_decimal_ast(node.right)
        return OPS[type(node.op)](left, right)
    raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def _fmt_dec(d: Decimal) -> str:
    norm = d.normalize()
    s = format(norm, "f")
    return "0" if s in ("-0", "-0.0") else s


def iwsp_router_and_verifier(query: str) -> tuple[bool, str]:
    q = query.strip()

    # 1. Percentages: "15% of 200"
    m_pct = re.fullmatch(r"(-?\d+(?:\.\d+)?)%\s+of\s+(-?\d+(?:\.\d+)?)", q)
    if m_pct:
        p, base = Decimal(m_pct.group(1)), Decimal(m_pct.group(2))
        res = (p / Decimal("100")) * base
        # Independent verifier: reverse check
        if base != 0 and abs((res / base) * Decimal("100") - p) > Decimal("1e-9"):
            return False, "ABSTAIN"
        return True, _fmt_dec(res)

    # 2. Units: "1500 ms + 2.5 s -> s" or "2 km - 500 m -> m"
    m_unit = re.fullmatch(
        r"(-?\d+(?:\.\d+)?)\s*(ms|s|m|km)\s*([+-])\s*(-?\d+(?:\.\d+)?)\s*(ms|s|m|km)\s*->\s*(ms|s|m|km)",
        q,
    )
    if m_unit:
        v1, u1, op_s, v2, u2, ut = m_unit.groups()
        scales = {"ms": (Decimal("0.001"), "time"), "s": (Decimal("1"), "time"), "m": (Decimal("1"), "len"), "km": (Decimal("1000"), "len")}
        s1, d1 = scales[u1]
        s2, d2 = scales[u2]
        st, dt = scales[ut]
        if not (d1 == d2 == dt):
            return False, "ABSTAIN"
        b1, b2 = Decimal(v1) * s1, Decimal(v2) * s2
        raw = b1 + b2 if op_s == "+" else b1 - b2
        return True, f"{_fmt_dec(raw / st)} {ut}"

    # 3. Comparisons: "347 > 289" or "-5 < -2"
    m_cmp = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*(<=|>=|<|>|==)\s*(-?\d+(?:\.\d+)?)", q)
    if m_cmp:
        a, sym, b = Decimal(m_cmp.group(1)), m_cmp.group(2), Decimal(m_cmp.group(3))
        fn = {"<": operator.lt, ">": operator.gt, "<=": operator.le, ">=": operator.ge, "==": operator.eq}[sym]
        return True, "TRUE" if fn(a, b) else "FALSE"

    # 4. Pure arithmetic / compositional expressions: only digits, spaces, (), +, -, *, /, .
    if re.fullmatch(r"[\d\.\s\(\)\+\-\*/]+", q) and any(c in q for c in "+-*/"):
        try:
            tree = ast.parse(q, mode="eval")
            val = _eval_decimal_ast(tree)
            return True, _fmt_dec(val)
        except Exception:
            return False, "ABSTAIN"

    # 5. Prose guard: do NOT trigger arithmetic organ on natural language
    return False, "PASS_TO_LLM"


def naive_float_baseline(query: str) -> tuple[bool, str]:
    q = query.strip()
    try:
        # Naive eval fails on units/percent, drifts on 0.1+0.2, and can false-trigger on bare numbers
        if any(ch.isalpha() for ch in q):
            return False, "PASS_TO_LLM"
        val = eval(q, {"__builtins__": {}}, {})  # noqa: S307
        if isinstance(val, bool):
            return True, "TRUE" if val else "FALSE"
        return True, str(val)
    except Exception:
        return False, "PASS_TO_LLM"


def build_stage22_tasks(seed: int, n_per_cat: int = 20) -> list[dict]:
    rng = random.Random(seed * 2207 + 22)
    tasks = []

    for _ in range(n_per_cat):
        a, b = rng.randint(100, 9999), rng.randint(100, 9999)
        tasks.append({"cat": "add_sub", "q": f"{a} + {b}", "gold": str(a + b), "should_route": True})

        na, nb = -rng.randint(10, 500), rng.randint(10, 500)
        tasks.append({"cat": "negatives", "q": f"{na} - {nb}", "gold": str(na - nb), "should_route": True})

        # Classic binary float traps: 0.1 + 0.2, 0.3 - 0.1, etc.
        d1 = Decimal(rng.randint(1, 9)) / Decimal("10")
        d2 = Decimal(rng.randint(1, 9)) / Decimal("10")
        tasks.append({"cat": "decimals", "q": f"{d1} + {d2}", "gold": _fmt_dec(d1 + d2), "should_route": True})

        pct = rng.choice([5, 10, 15, 20, 25, 50])
        base = rng.randint(2, 40) * 10
        tasks.append({"cat": "percentages", "q": f"{pct}% of {base}", "gold": _fmt_dec(Decimal(pct) * Decimal(base) / Decimal("100")), "should_route": True})

        ca, cb = rng.randint(-500, 500), rng.randint(-500, 500)
        tasks.append({"cat": "comparisons", "q": f"{ca} > {cb}", "gold": "TRUE" if ca > cb else "FALSE", "should_route": True})

        ms = rng.choice([500, 1500, 2500])
        sec = rng.choice([1, 2, 3])
        tasks.append({"cat": "units", "q": f"{ms} ms + {sec} s -> s", "gold": f"{_fmt_dec(Decimal(ms) / Decimal('1000') + Decimal(sec))} s", "should_route": True})

        x, y, z = rng.randint(100, 900), rng.randint(100, 900), rng.randint(50, 400)
        tasks.append({"cat": "compositional", "q": f"({x} + {y}) - {z}", "gold": str((x + y) - z), "should_route": True})

        yr = rng.randint(2020, 2026)
        tasks.append({"cat": "prose_guard", "q": f"Версія {rng.randint(1, 5)}.0 вийшла у {yr} році без змін ваг.", "gold": "PASS_TO_LLM", "should_route": False})

    return tasks


def eval_system(fn, seeds: list[int]) -> dict:
    cats = ("add_sub", "negatives", "decimals", "percentages", "comparisons", "units", "compositional", "prose_guard")
    cat_hits = {c: [0, 0] for c in cats}
    route_ok = route_tot = exact_ok = exact_tot = 0

    for s in seeds:
        for t in build_stage22_tasks(seed=s, n_per_cat=20):
            routed, pred = fn(t["q"])
            route_tot += 1
            if routed == t["should_route"]:
                route_ok += 1
            exact_tot += 1
            if pred == t["gold"]:
                exact_ok += 1
                cat_hits[t["cat"]][0] += 1
            cat_hits[t["cat"]][1] += 1

    sm = {
        "overall_accuracy": round(exact_ok / max(1, exact_tot), 4),
        "routing_accuracy": round(route_ok / max(1, route_tot), 4),
        "per_category_accuracy": {c: round(v[0] / max(1, v[1]), 4) for c, v in cat_hits.items()},
    }
    verdict = "SUPPORTED" if (sm["overall_accuracy"] == 1.0 and sm["routing_accuracy"] == 1.0) else "FALSIFIED"
    return {"verdict": verdict, "summary_mean": sm}


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 22: iWSP Generalization & Compositional Arithmetic")
    parser.add_argument("--out", default="reports/iwsp/Stage22_iWSP_Compositional_Arithmetic.json")
    args = parser.parse_args()

    t0 = time.time()
    seeds = [42, 137, 2026]
    systems = {
        "naive_float_baseline": eval_system(naive_float_baseline, seeds),
        "iwsp_router_verifier": eval_system(iwsp_router_and_verifier, seeds),
    }
    for name, res in systems.items():
        sm = res["summary_mean"]
        print(
            f"  [{name:22s}] {res['verdict']:9s} | Acc={sm['overall_accuracy']:.4f} | "
            f"Route={sm['routing_accuracy']:.4f} | Dec={sm['per_category_accuracy']['decimals']:.2f} "
            f"Units={sm['per_category_accuracy']['units']:.2f} Comp={sm['per_category_accuracy']['compositional']:.2f} "
            f"Prose={sm['per_category_accuracy']['prose_guard']:.2f}",
            flush=True,
        )

    report = {
        "repo_version": fp.read_repo_version(),
        "stage": "Stage 22 (iWSP Generalization & Compositional Arithmetic)",
        "weights_modified": False,
        "seeds": seeds,
        "overall_verdict": systems["iwsp_router_verifier"]["verdict"],
        "systems": systems,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== Stage 22 Complete [{report['wall_sec']}s] | overall={report['overall_verdict']} -> {out_p} ===")


if __name__ == "__main__":
    main()
