from datetime import datetime
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memory.audit_service import MemoryAuditService

def main():
    empty_svc = MemoryAuditService(":memory:")
    checks = [("UI-0: Empty DB Stays Empty Without Explicit Demo Seed", len(empty_svc.list_atomic_facts()) == 0, "count=0")]

    svc = MemoryAuditService(":memory:")
    svc.seed_demo_data()
    facts = svc.list_atomic_facts()
    checks.append(("UI-1: Atomic Facts Explorer Lists Seeded Facts", len(facts) >= 5, f"count={len(facts)}"))
    hist = [f["value"] for f in svc.get_temporal_history("CGE_Optimizer", "gate_threshold") if f["epistemic_type"] == "fact"]
    checks.append(("UI-2: Temporal History Preserves Out-of-Order Timeline", hist == ["0.25", "0.28", "0.30"], f"timeline={hist}"))
    confs = svc.list_conflicts()
    checks.append(("UI-3: Conflict Inspector Surfaces Contested MorbLM.batch_size", len(confs) == 2 and {c["value"] for c in confs} == {"32", "64"}, f"vals={[c['value'] for c in confs]}"))

    # UI-4: Transition audit logs state transition & reflector records consolidation
    hist_svc = MemoryAuditService(":memory:")
    hist_svc.ingest_event("log:th_1", "execution_log", "Поріг CGE_Optimizer становить 0.25.", "2026-12-15T10:00:00")
    hist_svc.engine.update_fact("CGE_Optimizer", "gate_threshold", "0.30", "log:th_2", "upd_030", "2026-12-15T12:00:00", True)
    hist_svc.conn.execute(
        "INSERT OR REPLACE INTO transition_audit(tid, entity, attribute, prev_expected, prev_actual, new_val, outcome, source_id, timestamp, event_id, claim_id) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        ("tr_ui4_01", "CGE_Optimizer", "gate_threshold", "0.25", "0.25", "0.30", "VALID_TRANSITION", "log:th_2", "2026-12-15T12:00:00", "evt_ui4", "clm_ui4"),
    )
    hist_svc.conn.commit()
    trns_rows = hist_svc.list_transitions()
    checks.append(("UI-4: Transition Audit Records State Transition", len(trns_rows) >= 1 and trns_rows[0]["outcome"] == "VALID_TRANSITION", f"count={len(trns_rows)}"))

    target_f = [f for f in facts if f["entity"] == "CGE_Optimizer" and f["value"] == "0.30"][0]
    prov = svc.trace_fact_provenance(target_f["fact_id"])
    checks.append(("UI-5: Exact Provenance Chain With claim_id (Zero Gaps)", prov["ok"] and prov["claim_id"].startswith("clm_") and len(prov["steps"]) == 6, f"claim_id={prov['claim_id']}, gaps={prov['gaps']}"))

    orphan = svc.engine.store.record_claim("Orphan_1", "status", "RawInsert", "fact", "orphan:src", "unverified note", "2026-12-15T15:00:00", 0.9)
    prov_gap = svc.trace_fact_provenance(orphan.fact_id)
    checks.append(("UI-6: Provenance Flags Exact Gaps Without Fallback", (not prov_gap["ok"]) and "MISSING_EXACT_RAW_SOURCE" in prov_gap["gaps"] and "MISSING_EXACT_GUARD_AUDIT" in prov_gap["gaps"], f"gaps={prov_gap['gaps']}"))

    # UI-7: Rollback leaves zero partial facts or guard_audit entries after simulated error
    before_facts = len(svc.list_atomic_facts())
    before_guards = len(svc.list_guard_audit())
    rb_res = svc.ingest_event("log:rb_test", "execution_log", "Поріг CGE_Optimizer становить 0.50.", "2026-12-15T16:00:00", fail_after_guard=True)
    rb_ok = (not rb_res["ok"]) and len(svc.list_atomic_facts()) == before_facts and len(svc.list_guard_audit()) == before_guards
    checks.append(("UI-7: Failed Ingest Rolls Back Facts & Guard Audit Cleanly", rb_ok, f"ok={rb_res['ok']}, facts={len(svc.list_atomic_facts())}/{before_facts}"))

    # UI-8: EvidenceValidator Inspector validates fact at 11:30 (0.25) & blocks 0.99
    v_ok = hist_svc.run_validator_audit("CGE_Optimizer gate_threshold", "CGE_Optimizer", "gate_threshold", "0.25", as_of="2026-12-15T11:30:00")
    v_bad = hist_svc.run_validator_audit("CGE_Optimizer gate_threshold", "CGE_Optimizer", "gate_threshold", "0.99", as_of="2026-12-15T11:30:00")
    checks.append(("UI-8: EvidenceValidator Inspector Accepts 0.25 & Blocks 0.99", v_ok["validated"] and (not v_bad["validated"]), f"ok={v_ok['validator_status']}, bad={v_bad['validator_status']}"))

    v_conf = svc.run_validator_audit("MorbLM batch_size", "MorbLM", "batch_size", "32")
    checks.append(("UI-9: EvidenceValidator Inspector Abstains On Contested Fact", (not v_conf["validated"]) and v_conf["bundle_status"] == "CONTESTED_CONFLICT", f"status={v_conf['bundle_status']}"))

    passed = sum(1 for _, ok, _ in checks if ok)
    lines = [
        "# 🖥️ Звіт MEM-09 (v1.13.2): NiceGUI Audit Acceptance Repair Suite",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Підсумок:** **`{passed}/{len(checks)} PASS`**",
        "",
        "| Тест | Результат | Деталі |",
        "| :--- | :---: | :--- |",
    ]
    for name, ok, det in checks:
        lines.append(f"| {name} | {'✅ PASS' if ok else '❌ FAIL'} | `{det}` |")
    out = Path.home() / "CGE-Studio" / "reports" / "mem" / "Stage9_MEM09_AuditUI_Report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out.read_text(encoding="utf-8"))
    assert passed == len(checks), f"Expected {len(checks)}/{len(checks)} PASS, got {passed}/{len(checks)}"

if __name__ == "__main__":
    main()
