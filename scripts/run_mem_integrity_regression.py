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

    # 4. Незмінність SourceAuthorityRegistry, повнота доказовості та спільне першоджерело
    mut_blocked = False
    try:
        eng.observe("log:10", "[fact] Param.val = 10", "2026-12-15T18:20:00", source_type="manual_note")
    except ValueError:
        mut_blocked = True
    t_extra = eng.query_with_reader("DecTest a", "a?", lambda q, c: "0.30, це підтверджено", spec=QuerySpec("DecTest", "a"))
    eng.observe("report:copy_a", "[fact] OrigTest.v = 10", "2026-12-15T19:10:00", source_type="audit_report", origin_id="orig:sheet_1")
    eng.observe("log:copy_b", "[fact] OrigTest.v = 20", "2026-12-15T19:15:00", source_type="execution_log", origin_id="orig:sheet_1")
    b_orig = eng.reconstructor.reconstruct_graph_context("OrigTest v")

    # 5. Adversarial EvidenceValidator tests (v1.12.1)
    t_adv1 = eng.query_with_reader("DecTest a", "a?", lambda q, c: "DecTest.b = 0.30", spec=QuerySpec("DecTest", "a"))
    t_adv2 = eng.query_with_reader("DecTest a", "a?", lambda q, c: "OtherEnt.a = 0.30", spec=QuerySpec("DecTest", "a"))
    t_adv3 = eng.query_with_reader("DecTest a", "a?", lambda q, c: "0.30 (2026-12-05)", spec=QuerySpec("DecTest", "a"))
    t_adv4 = eng.query_with_reader("DecTest a", "a?", lambda q, c: "DecTest.a = 0.30; DecTest.b = 999", spec=QuerySpec("DecTest", "a"))
    t_adv5 = eng.query_with_reader("DecTest a", "a?", lambda q, c: "0.30, оскільки тест пройшов успішно", spec=QuerySpec("DecTest", "a"))

    # 6. Adaptive timestamp precision check (v1.12.3)
    e_ts = AutonomousMemoryEngine(":memory:")
    e_ts.observe("log:d1", "[fact] TsTest.lr = 1e-3", "2026-12-01T10:00:00", "execution_log")
    e_ts.update_fact("TsTest", "lr", "5e-4", "log:d2", "upd", "2026-12-05T10:00:00", True)
    ctx_day = e_ts.format_compact_context(e_ts.reconstructor.reconstruct_graph_context("TsTest lr", as_of="2026-12-03T12:00:00"), True)
    e_ts.observe("report:s1", "[fact] SameDay.v = 10", "2026-12-15T10:00:00", "audit_report")
    e_ts.observe("report:s2", "[fact] SameDay.v = 20", "2026-12-15T11:00:00", "audit_report")
    ctx_hr = e_ts.format_compact_context(e_ts.reconstructor.reconstruct_graph_context("SameDay v"), True)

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
        ("P0-7: Immutable Registry Blocks Silent Type Change (log:10 -> manual_note)", mut_blocked and eng.observer.registry.get_rank("log:10") == 3, f"blocked={mut_blocked}"),
        ("P0-8: Validator Rejects Ungrounded Extra Claim ('0.30, це підтверджено')", not t_extra.validated and t_extra.status == "UNSUPPORTED_CLAIM", f"st={t_extra.status}"),
        ("P1-5: Shared Origin Blocks False Resolution (rank 3 vs 2, same origin_id)", b_orig.status == "CONTESTED_CONFLICT", f"st={b_orig.status}"),
        ("P1-6: Adversarial Right Value + Wrong Attribute ('DecTest.b = 0.30')", not t_adv1.validated, f"st={t_adv1.status}"),
        ("P1-7: Adversarial Right Value + Wrong Entity ('OtherEnt.a = 0.30')", not t_adv2.validated, f"st={t_adv2.status}"),
        ("P1-8: Adversarial Right Value + Wrong Date ('0.30 (2026-12-05)')", not t_adv3.validated, f"st={t_adv3.status}"),
        ("P1-9: Adversarial Two Claims One False ('0.30; b = 999')", not t_adv4.validated, f"st={t_adv4.status}"),
        ("P1-10: Adversarial Fact + Ungrounded Explanation", not t_adv5.validated, f"st={t_adv5.status}"),
        ("P1-11: Adaptive Timestamps (date-only across days, HH:MM intra-day)", "[2026-12-01..2026-12-05]" in ctx_day and "10:00" not in ctx_day and "[2026-12-15 10:00]" in ctx_hr and "[2026-12-15 11:00]" in ctx_hr, f"day={ctx_day} | hr={ctx_hr}"),
    ]

    lines = [
        "# 🛡️ Звіт MEM-Integrity v1.12.3: P0 Hardening Regression (`HYP-MEM-002`)",
        f"- **Дата:** {datetime.now().isoformat()}",
        "",
        "| Перевірка цілісності пам'яті | Результат | Деталі верифікації |",
        "| :--- | :---: | :--- |",
    ]
    for name, ok, det in checks:
        lines.append(f"| {name} | {'✅ PASS' if ok else '❌ FAIL'} | `{det}` |")

    out = Path.home() / "CGE-Studio" / "reports" / "mem" / "Stage0_MEM_Integrity_Regression.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
