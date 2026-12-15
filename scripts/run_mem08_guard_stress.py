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

    lines = ["# 🛡️ Звіт MEM-08 Guard & State-Transition Stress Suite (`v1.11.2`)", f"- **Дата:** {datetime.now().isoformat()}", "", "| Стрес-тест | Результат | Деталі |", "| :--- | :---: | :--- |"]
    for name, ok, det in checks:
        lines.append(f"| {name} | {'✅ PASS' if ok else '❌ FAIL'} | `{det}` |")
    out = Path.home() / "CGE-Studio" / "reports" / "mem" / "Stage8a_MEM08_GuardStress_Report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
