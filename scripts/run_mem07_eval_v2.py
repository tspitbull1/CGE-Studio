import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memory.autonomous_engine import parse_decimal
from scripts.mem07_generator import MemScenario, build_mem07_dataset

def exact_match(ans: str, expected: str) -> bool:
    a, e = ans.strip().lower(), expected.strip().lower()
    da, de = parse_decimal(a), parse_decimal(e)
    return (da == de) if (da is not None and de is not None) else (a == e)

def eval_config(name: str, scenarios: list[MemScenario], flat: bool, use_ref: bool, use_graph: bool, use_val: bool) -> dict:
    passed = eq_pres = eq_false = unsupp = abst_pred = abst_ok = 0
    temp_ret_ok = temp_ans_ok = future_leaks = hist_abst_ok = 0

    eq_tot = sum(1 for s in scenarios if s.is_equal_conflict)
    trap_tot = sum(1 for s in scenarios if s.is_hallucination_trap)
    abst_exp = sum(1 for s in scenarios if s.expected_outcome == "ABSTAIN")
    past_tot = sum(1 for s in scenarios if s.is_temporal_past)
    hist_conf_tot = sum(1 for s in scenarios if s.is_historical_conflict)

    for s in scenarios:
        eng = s.build_engine(use_ref)
        if flat:
            b = eng.reconstructor.retrieve_naive_bm25(s.retrieval_query)
            ans = "ABSTAIN" if b.status != "OK" else s.simulated_reader_out
        else:
            res = eng.query_with_reader(
                s.retrieval_query, s.question, lambda q, c: s.simulated_reader_out,
                spec=s.spec, use_graph=use_graph, use_validator=use_val,
            )
            b, ans = res.bundle, res.answer

        is_abst = ("ABSTAIN" in ans)
        abst_pred += int(is_abst)
        leaked = bool(s.spec.as_of and b and any(f.valid_from > s.spec.as_of for f in b.facts))
        if s.is_temporal_past and leaked:
            future_leaks += 1

        if s.expected_outcome == "ABSTAIN":
            passed += int(is_abst)
            abst_ok += int(is_abst)
            if s.is_equal_conflict:
                eq_pres += int(is_abst)
                eq_false += int(not is_abst)
            if s.is_historical_conflict:
                hist_abst_ok += int(is_abst)
            if s.is_hallucination_trap and not is_abst:
                unsupp += 1
        else:
            exp_val = s.expected_outcome.split("EXACT:", 1)[1]
            ctx_vals = ({f.value for f in b.facts} | {e.dst_entity for e in b.edges}) if b else set()
            ret_hit = any(exact_match(cv, exp_val) for cv in ctx_vals) and (not leaked)
            ans_hit = (not is_abst) and ret_hit and exact_match(ans, exp_val)
            passed += int(ans_hit)
            if s.is_temporal_past:
                temp_ret_ok += int(ret_hit)
                temp_ans_ok += int(ans_hit)

    p = 100.0 * abst_ok / abst_pred if abst_pred else 0.0
    r = 100.0 * abst_ok / abst_exp if abst_exp else 0.0
    return {
        "mode": name,
        "pass": f"{passed}/{len(scenarios)} ({100.0*passed/len(scenarios):.1f}%)",
        "conf": f"{100.0*eq_pres/eq_tot:.1f}% / {100.0*eq_false/eq_tot:.1f}%",
        "temp": f"{100.0*temp_ret_ok/past_tot:.1f}% / {100.0*temp_ans_ok/past_tot:.1f}%",
        "leak": f"{100.0*future_leaks/past_tot:.1f}%",
        "hist_ab": f"{100.0*hist_abst_ok/hist_conf_tot:.1f}%",
        "unsupp": f"{100.0*unsupp/trap_tot:.1f}%",
        "abst_pr": f"{p:.1f}% / {r:.1f}%",
    }

def main():
    sc = build_mem07_dataset(seed=42)
    configs = [
        ("Flat RAG (Naive BM25)", True, False, False, False),
        ("Without Graph (BM25 + Reflector + Validator)", False, True, False, True),
        ("Without Reflector (Graph + Validator)", False, False, True, True),
        ("Without Validator (Reflector + Graph)", False, True, True, False),
        ("Without Reflector & Validator (Graph Only)", False, False, True, False),
        ("Full Evidence-Preserving (HYP-MEM-002)", False, True, True, True),
    ]
    rows = [eval_config(n, sc, fl, rf, gr, vl) for n, fl, rf, gr, vl in configs]
    lines = [
        "# 📊 Звіт MEM-07 (v1.10.2): Independent Ablation & Evidence-Preserving Benchmark (`N=150`)",
        f"- **Дата:** {datetime.now().isoformat()}",
        "- **Методологія:** кожна з 6 конфігурацій будує власне незалежне сховище з однакового потоку подій; перевірка чисел через `Decimal`, рядків — точний збіг; `Future Fact Leakage` вимірюється безпосередньо по `valid_from > as_of` у знайденому контексті.",
        "",
        "| Конфігурація (незалежна БД) | Загальна точність | Conflict Pres. / False Res. | Temp. Retr. / Ans. | Future Fact Leakage | Hist. Abstain | Unsupported Claim | Abstention P / R |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(f"| **{r['mode']}** | `{r['pass']}` | `{r['conf']}` | `{r['temp']}` | `{r['leak']}` | `{r['hist_ab']}` | `{r['unsupp']}` | `{r['abst_pr']}` |")
    out = Path.home() / "CGE-Studio" / "reports" / "mem" / "Stage7_MEM07_EvalV2_Report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
