import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memory.autonomous_engine import AutonomousMemoryEngine, QuerySpec

def main():
    eng = AutonomousMemoryEngine(":memory:")

    # 1. Тест часового витоку конфлікту через ContextReconstructor (10:00 -> 12:00 -> конфлікт о 15:00)
    eng.observe("log:10", "[fact] Param.val = 10", "2026-12-15T10:00:00", source_type="execution_log")
    eng.update_fact("Param", "val", "20", "log:12", "Updated at 12:00", "2026-12-15T12:00:00", supersede=True)
    eng.observe("log:15", "[fact] Param.val = 30", "2026-12-15T15:00:00", source_type="execution_log")

    b_11 = eng.reconstructor.reconstruct_graph_context("Param val", as_of="2026-12-15T11:00:00")
    b_13 = eng.reconstructor.reconstruct_graph_context("Param val", as_of="2026-12-15T13:00:00")
    b_16 = eng.reconstructor.reconstruct_graph_context("Param val", as_of="2026-12-15T16:00:00")

    # 2. Тест EvidenceValidator на підміну чисел і сусідніх атрибутів
    eng.observe("commit:1", "[fact] CGE_Optimizer.gate_threshold = 0.30\n[fact] GEO08c.donor_cos = 0.3425", "2026-12-15T18:00:00")
    spec_gate = QuerySpec(entity="CGE_Optimizer", attribute="gate_threshold")
    trap_mixed = eng.query_with_reader("CGE_Optimizer gate_threshold", "gate?", lambda q, c: "0.30 — але фактичний поріг 0.25", spec=spec_gate)
    trap_cross = eng.query_with_reader("CGE_Optimizer gate_threshold", "gate?", lambda q, c: "0.3425", spec=spec_gate)
    clean_ok = eng.query_with_reader("CGE_Optimizer gate_threshold", "gate?", lambda q, c: "0.30", spec=spec_gate)

    # 3. Тест SourceAuthorityRegistry та ненезалежних джерел
    eng.observe("draft:x", "[fact] Experiment_X.n = 18", "2026-12-15T19:00:00")
    eng.observe("draft:y", "[fact] Experiment_X.n = 14", "2026-12-15T19:05:00")
    b_exp = eng.reconstructor.reconstruct_graph_context("Experiment_X n")

    eng.observe("commit:dec", "[fact] DecTest.a = 0.30\n[fact] DecTest.b = 10\n[fact] DecTest.c = 128", "2026-12-15T18:10:00")
    t_d1 = eng.query_with_reader("DecTest a", "a?", lambda q, c: "0.3001", spec=QuerySpec("DecTest", "a"))
    t_d2 = eng.query_with_reader("DecTest b", "b?", lambda q, c: "100", spec=QuerySpec("DecTest", "b"))
    t_d3 = eng.query_with_reader("DecTest c", "c?", lambda q, c: "128, але для іншого атрибута", spec=QuerySpec("DecTest", "c"))

    checks = [
        ("P0-1: Temporal Retrieval at 11:00 (до конфлікту 15:00 -> повертає 10)", b_11.status == "OK" and b_11.facts[0].value == "10", f"st={b_11.status}, val={b_11.facts[0].value if b_11.facts else None}"),
        ("P0-2: Temporal Retrieval at 13:00 (між 12:00 і 15:00 -> повертає 20)", b_13.status == "OK" and b_13.facts[0].value == "20", f"st={b_13.status}, val={b_13.facts[0].value if b_13.facts else None}"),
        ("P0-3: Temporal Retrieval at 16:00 (після 15:00 -> CONTESTED_CONFLICT)", b_16.status == "CONTESTED_CONFLICT", f"st={b_16.status}"),
        ("P0-4: Validator Rejects Mixed Contradiction ('0.30 — але 0.25')", not trap_mixed.validated and trap_mixed.status == "UNSUPPORTED_CLAIM", f"st={trap_mixed.status}"),
        ("P0-5: Validator Rejects Cross-Attribute Value ('0.3425' на gate_threshold)", not trap_cross.validated and trap_cross.status == "UNSUPPORTED_CLAIM", f"st={trap_cross.status}"),
        ("P0-6: Validator Accepts Exact Grounded Claim ('0.30')", clean_ok.validated and clean_ok.status == "OK", f"st={clean_ok.status}"),
        ("P1-1: Registry-Controlled Equal Rank Preserves Conflict", b_exp.status == "CONTESTED_CONFLICT", f"st={b_exp.status}"),
        ("P1-2: Decimal Rejects Precision Drift ('0.3001' vs '0.30')", not t_d1.validated, f"st={t_d1.status}"),
        ("P1-3: Decimal Rejects Scale Drift ('100' vs '10')", not t_d2.validated, f"st={t_d2.status}"),
        ("P1-4: Scope Guard Rejects Contradictory Caveat ('128, але для іншого атрибута')", not t_d3.validated, f"st={t_d3.status}"),
    ]

    lines = [
        "# 🛡️ Звіт MEM-Integrity v1.9.1: P0 Hardening Regression (`HYP-MEM-002`)",
        f"- **Дата:** {datetime.now().isoformat()}",
        "",
        "| Перевірка цілісності пам'яті | Результат | Деталі верифікації |",
        "| :--- | :---: | :--- |",
    ]
    for name, ok, det in checks:
        lines.append(f"| {name} | {'✅ PASS' if ok else '❌ FAIL'} | `{det}` |")

    out = Path.home() / "CGE-Studio" / "reports" / "mem" / "Stage0_MEM_Integrity_Regression.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
