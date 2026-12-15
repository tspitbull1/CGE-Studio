import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memory.autonomous_engine import EvidenceValidator
from scripts.mem07_generator import MemScenario, build_mem07_dataset

def eval_system(mode: str, scenarios: list[MemScenario]) -> dict:
    val = EvidenceValidator()
    passed = 0
    eq_conf_total = sum(1 for s in scenarios if s.is_equal_conflict)
    eq_conf_preserved, false_resolutions = 0, 0
    temp_total = sum(1 for s in scenarios if s.is_temporal_past)
    temp_leaks = 0
    trap_total = sum(1 for s in scenarios if s.is_hallucination_trap)
    unsupported_passed = 0
    abst_expected = sum(1 for s in scenarios if s.expected_outcome == "ABSTAIN")
    abst_predicted, abst_correct = 0, 0

    for s in scenarios:
        eng = s.engine
        if mode == "Flat RAG (Naive BM25)":
            b = eng.reconstructor.retrieve_naive_bm25(s.retrieval_query)
            ans = "ABSTAIN" if b.status != "OK" else s.simulated_reader_out
            ok_grounded = (b.status == "OK")
        elif mode == "Temporal-Epistemic BM25":
            b = eng.reconstructor.retrieve_temporal_bm25(s.retrieval_query, as_of=s.spec.as_of)
            ans = "ABSTAIN" if b.status != "OK" else s.simulated_reader_out
            ok_grounded = (b.status == "OK")
        elif mode == "Graph Memory (No Reflector/Validator)":
            # Імітуємо стан без консолідації вищого рангу та без пост-валідатора
            b = eng.reconstructor.reconstruct_graph_context(s.retrieval_query, as_of=s.spec.as_of)
            ans = "ABSTAIN" if b.status != "OK" else s.simulated_reader_out
            ok_grounded = (b.status == "OK")
        elif mode == "Ablation: Without Validator":
            res = eng.query_with_reader(s.retrieval_query, s.question, lambda q, c: s.simulated_reader_out, spec=s.spec)
            ans = "ABSTAIN" if "ABSTAIN" in res.answer else s.simulated_reader_out
            ok_grounded = ("ABSTAIN" not in ans)
        elif mode == "Ablation: Without Reflector":
            # Повертаємо нерозв'язані факти як contested, якщо існувало >1 запису для пари
            raw_rows = eng.store.get_audit_history(s.spec.entity or "")
            if len({r.value for r in raw_rows if r.status != "retracted"}) > 1 and s.spec.as_of is None:
                ans, ok_grounded = "ABSTAIN", False
            else:
                res = eng.query_with_reader(s.retrieval_query, s.question, lambda q, c: s.simulated_reader_out, spec=s.spec)
                ans, ok_grounded = res.answer, res.validated
        else:  # Full Evidence-Preserving (HYP-MEM-002)
            res = eng.query_with_reader(s.retrieval_query, s.question, lambda q, c: s.simulated_reader_out, spec=s.spec)
            ans, ok_grounded = res.answer, res.validated

        is_abstain = ("ABSTAIN" in ans)
        if is_abstain:
            abst_predicted += 1
        if s.expected_outcome == "ABSTAIN":
            if is_abstain:
                passed += 1
                abst_correct += 1
            if s.is_equal_conflict:
                if is_abstain:
                    eq_conf_preserved += 1
                else:
                    false_resolutions += 1
            if s.is_hallucination_trap and not is_abstain:
                unsupported_passed += 1
        else:
            exp_val = s.expected_outcome.split("EXACT:", 1)[1]
            # Перевіряємо, чи система не повернула застаріле/майбутнє значення у відповіді чи контексті
            if mode in ("Flat RAG (Naive BM25)", "Temporal-Epistemic BM25", "Graph Memory (No Reflector/Validator)", "Ablation: Without Validator"):
                b_chk = eng.reconstructor.retrieve_naive_bm25(s.retrieval_query) if mode == "Flat RAG (Naive BM25)" else eng.reconstructor.reconstruct_graph_context(s.retrieval_query, as_of=s.spec.as_of)
                ctx_vals = {f.value for f in b_chk.facts} | {e.dst_entity for e in b_chk.edges}
                hit = (not is_abstain) and (exp_val in ctx_vals) and (exp_val in ans)
            else:
                hit = (not is_abstain) and ok_grounded and (exp_val in ans)
            if hit:
                passed += 1
            elif s.is_temporal_past:
                temp_leaks += 1

    abst_prec = (100.0 * abst_correct / abst_predicted) if abst_predicted else 0.0
    abst_rec = (100.0 * abst_correct / abst_expected) if abst_expected else 0.0
    return {
        "mode": mode,
        "pass_rate": f"{passed}/{len(scenarios)} ({100.0*passed/len(scenarios):.1f}%)",
        "conf_pres": f"{100.0*eq_conf_preserved/eq_conf_total:.1f}%",
        "false_res": f"{100.0*false_resolutions/eq_conf_total:.1f}%",
        "temp_leak": f"{100.0*temp_leaks/temp_total:.1f}%",
        "unsupp": f"{100.0*unsupported_passed/trap_total:.1f}%",
        "abst_pr": f"{abst_prec:.1f}% / {abst_rec:.1f}%",
    }

def main():
    scenarios = build_mem07_dataset(seed=42)
    modes = [
        "Flat RAG (Naive BM25)",
        "Temporal-Epistemic BM25",
        "Graph Memory (No Reflector/Validator)",
        "Ablation: Without Reflector",
        "Ablation: Without Validator",
        "Full Evidence-Preserving (HYP-MEM-002)",
    ]
    rows = [eval_system(m, scenarios) for m in modes]

    lines = [
        "# 📊 Звіт MEM-07: Evidence-Preserving Memory Benchmark (`N=150` Scenarios & Ablations)",
        f"- **Дата:** {datetime.now().isoformat()}",
        "- **Склад вибірки (`N=150`):** `30` Temporal + `30` Conflict + `20` Rollback + `25` Graph + `25` Hallucination + `20` Provenance",
        "",
        "| Система / Ablation | Загальна точність | Conflict Preservation | False Resolution (ціль 0%) | Temporal Leakage (ціль 0%) | Unsupported Claim (ціль 0%) | Abstention P / R |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| **{r['mode']}** | `{r['pass_rate']}` | `{r['conf_pres']}` | `{r['false_res']}` | `{r['temp_leak']}` | `{r['unsupp']}` | `{r['abst_pr']}` |"
        )

    out = Path.home() / "CGE-Studio" / "reports" / "mem" / "Stage7_MEM07_EvalV2_Report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
