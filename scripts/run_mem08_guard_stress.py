from datetime import datetime
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memory.autonomous_engine import AutonomousMemoryEngine
from memory.observer_v2 import ExtractedClaim, ObserverV2

def new_pair():
    e = AutonomousMemoryEngine(":memory:")
    return e, ObserverV2(e.store, e.tgraph)

def main():
    checks = []
    # 1. Відсутня / порожня цитата відхиляється (100% без fallback)
    e, o = new_pair()
    st, rj = o.ingest_claims("log:1", "Поріг CGE_Optimizer становить 0.30.", [ExtractedClaim("CGE_Optimizer", "gate_threshold", "0.30", "fact", "assert", "", "log:1", 0.9)], "2026-12-15T10:00:00", "execution_log")
    checks.append(("G-1: Missing/Empty Quote Rejected", len(st) == 0 and rj == 1, f"stored={len(st)}, rej={rj}"))

    # 2. Міжджерельна підміна цитати відхиляється
    e, o = new_pair()
    st, rj = o.ingest_claims("src:A", "Текст джерела A без параметрів.", [ExtractedClaim("CGE_Optimizer", "gate_threshold", "0.30", "fact", "assert", "CGE_Optimizer.gate_threshold = 0.30", "src:B", 0.9)], "2026-12-15T10:00:00", "audit_report")
    checks.append(("G-2: Cross-Source Quote Spoofing Rejected", len(st) == 0 and rj == 1, f"stored={len(st)}, rej={rj}"))

    # 3-4. Заперечення UK/EN та "was not changed" не створюють позитивних фактів
    e, o = new_pair()
    st3, _ = o.observe_text("log:n1", "Поріг CGE_Optimizer не змінювали на 0.30.", "2026-12-15T10:00:00", "execution_log")
    st4, _ = o.observe_text("log:n2", "Model_X1.kl_budget was not changed to 0.50.", "2026-12-15T10:01:00", "execution_log")
    checks.append(("G-3: UK Negation Produces Zero Facts", len(st3) == 0, f"stored={len(st3)}"))
    checks.append(("G-4: EN 'was not changed' Produces Zero Facts", len(st4) == 0, f"stored={len(st4)}"))

    # 5. Коректний перехід стану (0.25 -> 0.30)
    e, o = new_pair()
    o.observe_text("log:u0", "Поріг CGE_Optimizer становить 0.25.", "2026-12-15T10:00:00", "execution_log")
    o.observe_text("log:u1", "Ми змінили поріг CGE_Optimizer з 0.25 на 0.30.", "2026-12-15T11:00:00", "execution_log")
    old_v = e.store.query("CGE_Optimizer", "gate_threshold", as_of="2026-12-15T10:30:00")
    new_v = e.store.query("CGE_Optimizer", "gate_threshold")
    checks.append(("T-1: Valid State Transition (0.25 -> 0.30)", bool(old_v and old_v[0].value == "0.25" and new_v and new_v[0].value == "0.30"), f"old={old_v[0].value}, new={new_v[0].value}"))

    # 6. Невідповідний previous_value (у базі 0.25, оновлення каже з 0.10 на 0.40 -> STATE_MISMATCH_CONFLICT)
    e, o = new_pair()
    o.observe_text("log:m0", "Поріг CGE_Optimizer становить 0.25.", "2026-12-15T10:00:00", "execution_log")
    o.observe_text("log:m1", "Оновили поріг CGE_Optimizer з 0.10 на 0.40.", "2026-12-15T11:00:00", "execution_log")
    tr_m = e.store.conn.execute("SELECT outcome FROM transition_audit WHERE entity='CGE_Optimizer'").fetchone()["outcome"]
    checks.append(("T-2: Mismatched previous_value -> Conflict", len(e.store.query("CGE_Optimizer", "gate_threshold")) == 0 and tr_m == "STATE_MISMATCH_CONFLICT", f"outcome={tr_m}"))

    # 7. Повторне ідемпотентне оновлення (0.30 -> 0.30)
    e, o = new_pair()
    o.observe_text("log:i0", "Поріг CGE_Optimizer становить 0.30.", "2026-12-15T10:00:00", "execution_log")
    o.observe_text("log:i1", "Оновили поріг CGE_Optimizer з 0.30 на 0.30.", "2026-12-15T11:00:00", "execution_log")
    tr_i = e.store.conn.execute("SELECT outcome FROM transition_audit WHERE entity='CGE_Optimizer'").fetchone()["outcome"]
    checks.append(("T-3: Idempotent Repeat Update -> Noop", len(e.store.query("CGE_Optimizer", "gate_threshold")) == 1 and tr_i == "IDEMPOTENT_NOOP", f"outcome={tr_i}"))

    # 8. Два одночасні оновлення з різних джерел (0.25 -> 0.30 та 0.25 -> 0.40)
    e, o = new_pair()
    o.observe_text("report:c0", "Поріг CGE_Optimizer становить 0.25.", "2026-12-15T10:00:00", "audit_report")
    o.observe_text("report:c1", "Змінили поріг CGE_Optimizer з 0.25 на 0.30.", "2026-12-15T11:00:00", "audit_report")
    o.observe_text("report:c2", "Змінили поріг CGE_Optimizer з 0.25 на 0.40.", "2026-12-15T11:00:00", "audit_report")
    b_c = e.reconstructor.reconstruct_graph_context("CGE_Optimizer gate_threshold")
    checks.append(("T-4: Concurrent Divergent Updates -> Contested", b_c.status == "CONTESTED_CONFLICT", f"status={b_c.status}"))

    # 9. Гіпотетичне оновлення не перезаписує активний факт
    e, o = new_pair()
    o.observe_text("log:h0", "Поріг CGE_Optimizer становить 0.25.", "2026-12-15T10:00:00", "execution_log")
    o.observe_text("note:h1", "Мабуть, поріг CGE_Optimizer змінили з 0.25 на 0.45.", "2026-12-15T11:00:00", "manual_note")
    act = e.store.query("CGE_Optimizer", "gate_threshold", verified_only=True)
    checks.append(("T-5: Hypothesis Update Does Not Overwrite Fact", len(act) == 1 and act[0].value == "0.25", f"active={act[0].value}"))

    # 10. Оновлення параметра, якого ще не було в пам'яті
    e, o = new_pair()
    o.observe_text("log:s0", "Оновили версію NewMod_1 з v1.0 до v1.1.", "2026-12-15T11:00:00", "execution_log")
    tr_s = e.store.conn.execute("SELECT outcome FROM transition_audit WHERE entity='NewMod_1'").fetchone()["outcome"]
    checks.append(("T-6: Update Missing Prior Seeds History", e.store.query("NewMod_1", "version")[0].value == "v1.1" and tr_s == "SEEDED_PRIOR_AND_UPDATED", f"outcome={tr_s}"))


    # 11. G-5: Semantic Value Mismatch (правильна цитата 0.30, хибне значення 0.80)
    e, o = new_pair()
    st, rj = o.ingest_claims("log:s1", "Поріг CGE_Optimizer становить 0.30.", [ExtractedClaim("CGE_Optimizer", "gate_threshold", "0.80", "fact", "assert", "Поріг CGE_Optimizer становить 0.30.", "log:s1", 0.9)], "2026-12-15T10:00:00", "execution_log")
    checks.append(("G-5: Semantic Value Mismatch Rejected (0.80 vs quote 0.30)", len(st) == 0 and rj == 1 and o.rejected_log[-1][0] == "VALUE_NOT_ENTAILED_IN_QUOTE", f"reason={o.rejected_log[-1][0]}"))

    # 12. G-6: Swapped Transition Order (цитата з 0.25 на 0.30, але claim 0.30 -> 0.25)
    e, o = new_pair()
    st, rj = o.ingest_claims("log:s2", "Ми змінили поріг CGE_Optimizer з 0.25 на 0.30.", [ExtractedClaim("CGE_Optimizer", "gate_threshold", "0.25", "fact", "update", "Ми змінили поріг CGE_Optimizer з 0.25 на 0.30.", "log:s2", 0.9, "0.30")], "2026-12-15T10:00:00", "execution_log")
    checks.append(("G-6: Swapped Transition Order Rejected", len(st) == 0 and rj == 1 and o.rejected_log[-1][0] == "TRANSITION_ORDER_MISMATCH", f"reason={o.rejected_log[-1][0]}"))

    # 13. G-7: Spoofed Entity Not In Source
    e, o = new_pair()
    st, rj = o.ingest_claims("log:s3", "Поріг CGE_Optimizer становить 0.30.", [ExtractedClaim("FakeModel_99", "gate_threshold", "0.30", "fact", "assert", "Поріг CGE_Optimizer становить 0.30.", "log:s3", 0.9)], "2026-12-15T10:00:00", "execution_log")
    checks.append(("G-7: Spoofed Entity Not In Source Rejected", len(st) == 0 and rj == 1 and o.rejected_log[-1][0] == "ENTITY_NOT_IN_SOURCE", f"reason={o.rejected_log[-1][0]}"))

    # 14. T-7: Out-of-order historical update (10:00 0.25 -> 12:00 0.30 -> late 11:00 0.28)
    e, o = new_pair()
    o.observe_text("log:o1", "Поріг CGE_Optimizer становить 0.25.", "2026-12-15T10:00:00", "execution_log")
    o.observe_text("log:o2", "Ми змінили поріг CGE_Optimizer з 0.25 на 0.30.", "2026-12-15T12:00:00", "execution_log")
    o.observe_text("log:o3", "Ми змінили поріг CGE_Optimizer з 0.25 на 0.28.", "2026-12-15T11:00:00", "execution_log")
    v10 = e.store.query("CGE_Optimizer", "gate_threshold", as_of="2026-12-15T10:30:00")
    v11 = e.store.query("CGE_Optimizer", "gate_threshold", as_of="2026-12-15T11:30:00")
    v12 = e.store.query("CGE_Optimizer", "gate_threshold", as_of="2026-12-15T12:30:00")
    vnow = e.store.query("CGE_Optimizer", "gate_threshold")
    ok_oo = bool(v10 and v10[0].value == "0.25" and v11 and v11[0].value == "0.28" and v12 and v12[0].value == "0.30" and vnow and vnow[0].value == "0.30")
    checks.append(("T-7: Out-of-Order Update Preserves Timeline (0.25->0.28->0.30)", ok_oo, f"10:30={v10[0].value}, 11:30={v11[0].value}, curr={vnow[0].value}"))


    # 15. G-8: Wrong Attribute Spoofing (цитата про поріг 0.30, запропоновано learning_rate=0.30)
    e, o = new_pair()
    st, rj = o.ingest_claims("log:a1", "CGE_Optimizer має поріг 0.30, а batch size дорівнює 16.", [ExtractedClaim("CGE_Optimizer", "learning_rate", "0.30", "fact", "assert", "CGE_Optimizer має поріг 0.30", "log:a1", 0.9)], "2026-12-15T10:00:00", "execution_log")
    checks.append(("G-8: Attribute-to-Quote Mismatch Rejected (learning_rate vs поріг)", len(st) == 0 and rj == 1 and o.rejected_log[-1][0] == "ATTRIBUTE_NOT_ENTAILED_IN_QUOTE", f"reason={o.rejected_log[-1][0]}"))

    # 16. G-9: Entity Missing From Quote Without Pronoun
    e, o = new_pair()
    st, rj = o.ingest_claims("log:a2", "CGE_Optimizer пройшов тест. Поріг становить 0.30.", [ExtractedClaim("CGE_Optimizer", "gate_threshold", "0.30", "fact", "assert", "Поріг становить 0.30.", "log:a2", 0.9)], "2026-12-15T10:00:00", "execution_log")
    checks.append(("G-9: Entity Missing From Quote (No Pronoun) Rejected", len(st) == 0 and rj == 1 and o.rejected_log[-1][0] == "ENTITY_NOT_IN_QUOTE", f"reason={o.rejected_log[-1][0]}"))

    # 17. T-8: Late Update Before All History With Unverified Prior (09:00 before 10:00 & 12:00)
    e, o = new_pair()
    o.observe_text("log:t8a", "Поріг CGE_Optimizer становить 0.25.", "2026-12-15T10:00:00", "execution_log")
    o.observe_text("log:t8b", "Ми змінили поріг CGE_Optimizer з 0.25 на 0.30.", "2026-12-15T12:00:00", "execution_log")
    o.observe_text("log:t8c", "Ми змінили поріг CGE_Optimizer з 0.90 на 0.20.", "2026-12-15T09:00:00", "execution_log")
    tr8 = e.store.conn.execute("SELECT outcome FROM transition_audit WHERE source_id='log:t8c'").fetchone()["outcome"]
    ok8 = tr8 == "OUT_OF_ORDER_UNVERIFIED_PRIOR" and len(e.store.query("CGE_Optimizer", "gate_threshold", as_of="2026-12-15T09:30:00")) == 0 and e.store.query("CGE_Optimizer", "gate_threshold")[0].value == "0.30"
    checks.append(("T-8: Pre-History Late Update Quarantined (Unverified Prior)", ok8, f"outcome={tr8}"))

    # 18. T-9: Two Divergent Late Updates At Identical Timestamp (11:00 -> 0.28 vs 0.29)
    e, o = new_pair()
    o.observe_text("log:t9a", "Поріг CGE_Optimizer становить 0.25.", "2026-12-15T10:00:00", "execution_log")
    o.observe_text("log:t9b", "Ми змінили поріг CGE_Optimizer з 0.25 на 0.30.", "2026-12-15T12:00:00", "execution_log")
    o.observe_text("log:t9c", "Ми змінили поріг CGE_Optimizer з 0.25 на 0.28.", "2026-12-15T11:00:00", "execution_log")
    o.observe_text("log:t9d", "Ми змінили поріг CGE_Optimizer з 0.25 на 0.29.", "2026-12-15T11:00:00", "execution_log")
    b11 = e.reconstructor.reconstruct_graph_context("CGE_Optimizer gate_threshold", as_of="2026-12-15T11:30:00")
    bnow = e.reconstructor.reconstruct_graph_context("CGE_Optimizer gate_threshold")
    checks.append(("T-9: Same-TS Divergent Late Updates -> Window Conflict Only", b11.status == "CONTESTED_CONFLICT" and bnow.status == "OK" and bnow.facts[0].value == "0.30", f"11:30={b11.status}, now={bnow.status}"))

    # 19. T-10: Late Update Into Contested History Preserves Conflict
    e, o = new_pair()
    o.observe_text("report:t10a", "Поріг CGE_Optimizer становить 0.25.", "2026-12-15T10:00:00", "audit_report")
    o.observe_text("report:t10b", "Поріг CGE_Optimizer становить 0.26.", "2026-12-15T10:05:00", "audit_report")
    o.observe_text("report:t10c", "Ми змінили поріг CGE_Optimizer з 0.25 на 0.28.", "2026-12-15T10:02:00", "audit_report")
    tr10 = e.store.conn.execute("SELECT outcome FROM transition_audit WHERE source_id='report:t10c'").fetchone()["outcome"]
    checks.append(("T-10: Late Update On Contested History Preserves Conflict", tr10 == "OUT_OF_ORDER_CONTESTED_HISTORY" and len(e.store.query("CGE_Optimizer", "gate_threshold")) == 0, f"outcome={tr10}"))

    # 20. T-11: Duplicate Redelivery Of Late Update -> Idempotent Noop
    e, o = new_pair()
    o.observe_text("log:t11a", "Поріг CGE_Optimizer становить 0.25.", "2026-12-15T10:00:00", "execution_log")
    o.observe_text("log:t11b", "Ми змінили поріг CGE_Optimizer з 0.25 на 0.30.", "2026-12-15T12:00:00", "execution_log")
    o.observe_text("log:t11c", "Ми змінили поріг CGE_Optimizer з 0.25 на 0.28.", "2026-12-15T11:00:00", "execution_log")
    o.observe_text("log:t11d", "Ми змінили поріг CGE_Optimizer з 0.25 на 0.28.", "2026-12-15T11:00:00", "execution_log")
    tr11 = e.store.conn.execute("SELECT outcome FROM transition_audit WHERE source_id='log:t11d'").fetchone()["outcome"]
    checks.append(("T-11: Duplicate Late Redelivery -> Idempotent Noop", tr11 == "IDEMPOTENT_NOOP" and e.store.query("CGE_Optimizer", "gate_threshold", as_of="2026-12-15T11:30:00")[0].value == "0.28", f"outcome={tr11}"))

    # 21. T-12: Late Hypothesis Does Not Alter Confirmed Timeline
    e, o = new_pair()
    o.observe_text("log:t12a", "Поріг CGE_Optimizer становить 0.25.", "2026-12-15T10:00:00", "execution_log")
    o.observe_text("log:t12b", "Ми змінили поріг CGE_Optimizer з 0.25 на 0.30.", "2026-12-15T12:00:00", "execution_log")
    o.observe_text("note:t12c", "Мабуть, поріг CGE_Optimizer змінили з 0.25 на 0.45.", "2026-12-15T11:00:00", "manual_note")
    v11 = e.store.query("CGE_Optimizer", "gate_threshold", as_of="2026-12-15T11:30:00")
    checks.append(("T-12: Late Hypothesis Isolated From Verified Timeline", bool(v11 and v11[0].value == "0.25") and e.store.query("CGE_Optimizer", "gate_threshold")[0].value == "0.30", f"11:30={v11[0].value}"))


    # 22. G-10: Multi-Parameter Quote Cross-Binding (batch_size=0.30 у реченні з поріг 0.30 і batch_size 16)
    e, o = new_pair()
    q_mp = "CGE_Optimizer має поріг 0.30, а batch_size дорівнює 16."
    st_bad, rj_bad = o.ingest_claims("log:mp1", q_mp, [ExtractedClaim("CGE_Optimizer", "batch_size", "0.30", "fact", "assert", q_mp, "log:mp1", 0.9)], "2026-12-15T10:00:00", "execution_log")
    st_ok, rj_ok = o.ingest_claims("log:mp2", q_mp, [ExtractedClaim("CGE_Optimizer", "batch_size", "16", "fact", "assert", q_mp, "log:mp2", 0.9)], "2026-12-15T10:01:00", "execution_log")
    checks.append(("G-10: Multi-Param Cross-Binding Blocked (batch_size=0.30 vs 16)", len(st_bad) == 0 and rj_bad == 1 and o.rejected_log[-1][0] == "ATTR_VALUE_CROSS_BINDING" and len(st_ok) == 1, f"rej_reason={o.rejected_log[-1][0]}, ok={len(st_ok)}"))

    # 23. G-11: Valid Synonym Attribute Binding (tau gap -> gate_threshold)
    e, o = new_pair()
    q_syn = "The tau gap of CGE_Optimizer is 0.30."
    st_syn, rj_syn = o.ingest_claims("log:syn1", q_syn, [ExtractedClaim("CGE_Optimizer", "gate_threshold", "0.30", "fact", "assert", q_syn, "log:syn1", 0.9)], "2026-12-15T10:00:00", "execution_log")
    checks.append(("G-11: Valid Attribute Synonym Accepted (tau gap -> gate_threshold)", len(st_syn) == 1 and rj_syn == 0, f"stored={len(st_syn)}"))

    # 24. G-12: Confusable Attribute Name Rejected (batch_size vs sample_size)
    e, o = new_pair()
    q_amb = "Batch size of CGE_Optimizer equals 64."
    st_amb, rj_amb = o.ingest_claims("log:amb1", q_amb, [ExtractedClaim("CGE_Optimizer", "sample_size", "64", "fact", "assert", q_amb, "log:amb1", 0.9)], "2026-12-15T10:00:00", "execution_log")
    checks.append(("G-12: Confusable Attribute Rejected (sample_size vs batch_size)", len(st_amb) == 0 and rj_amb == 1 and o.rejected_log[-1][0] == "ATTRIBUTE_NOT_ENTAILED_IN_QUOTE", f"reason={o.rejected_log[-1][0]}"))

    lines = ["# 🛡️ Звіт MEM-08 Guard & State-Transition Stress Suite (`v1.12.3`)", f"- **Дата:** {datetime.now().isoformat()}", "", "| Стрес-тест | Результат | Деталі |", "| :--- | :---: | :--- |"]
    for name, ok, det in checks:
        lines.append(f"| {name} | {'✅ PASS' if ok else '❌ FAIL'} | `{det}` |")
    out = Path.home() / "CGE-Studio" / "reports" / "mem" / "Stage8a_MEM08_GuardStress_Report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
