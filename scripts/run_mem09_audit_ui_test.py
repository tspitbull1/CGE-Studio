from datetime import datetime
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memory.audit_service import MemoryAuditService

def main():
    svc = MemoryAuditService(":memory:")
    svc.seed_demo_data()
    checks = []

    # 1. Read-only explorer returns seeded facts
    facts = svc.list_atomic_facts()
    checks.append(("UI-1: Atomic Facts Explorer Lists Seeded Facts", len(facts) >= 5, f"count={len(facts)}"))

    # 2. Temporal History preserves out-of-order timeline (0.25 -> 0.28 -> 0.30)
    hist = [f["value"] for f in svc.get_temporal_history("CGE_Optimizer", "gate_threshold") if f["epistemic_type"] == "fact"]
    checks.append(("UI-2: Temporal History Preserves Out-of-Order Timeline", hist == ["0.25", "0.28", "0.30"], f"timeline={hist}"))

    # 3. Conflict Inspector surfaces contested facts
    confs = svc.list_conflicts()
    checks.append(("UI-3: Conflict Inspector Surfaces Contested MorbLM.batch_size", len(confs) == 2 and {c["value"] for c in confs} == {"32", "64"}, f"vals={[c['value'] for c in confs]}"))

    # 4. Transition Audit logs out-of-order historical insert
    trns = [t["outcome"] for t in svc.list_transitions()]
    checks.append(("UI-4: Transition Audit Logs OUT_OF_ORDER_HISTORICAL_INSERT", "OUT_OF_ORDER_HISTORICAL_INSERT" in trns, f"outcomes={trns}"))

    # 5. Full Provenance Chain passes with zero gaps for ObserverV2-ingested fact
    target_f = [f for f in facts if f["entity"] == "CGE_Optimizer" and f["value"] == "0.30"][0]
    prov = svc.trace_fact_provenance(target_f["fact_id"])
    checks.append(("UI-5: Full Provenance Chain Complete (Zero Gaps)", prov["ok"] and len(prov["steps"]) == 6, f"gaps={prov['gaps']}"))

    # 6. Provenance Inspector explicitly flags gaps for bypassed raw inserts
    orphan = svc.engine.store.record_claim("Orphan_1", "status", "RawInsert", "fact", "orphan:src", "unverified note", "2026-12-15T15:00:00", 0.9)
    prov_gap = svc.trace_fact_provenance(orphan.fact_id)
    checks.append(("UI-6: Provenance Inspector Flags Missing Source/Guard Gaps", (not prov_gap["ok"]) and "MISSING_RAW_SOURCE" in prov_gap["gaps"] and "NO_GUARD_AUDIT_RECORD" in prov_gap["gaps"], f"gaps={prov_gap['gaps']}"))

    # 7. EvidenceValidator Inspector accepts grounded answer & rejects hallucination
    v_ok = svc.run_validator_audit("CGE_Optimizer gate_threshold", "CGE_Optimizer", "gate_threshold", "0.30")
    v_bad = svc.run_validator_audit("CGE_Optimizer gate_threshold", "CGE_Optimizer", "gate_threshold", "0.99")
    checks.append(("UI-7: EvidenceValidator Inspector Accepts 0.30 & Blocks 0.99", v_ok["validated"] and (not v_bad["validated"]), f"ok={v_ok['validator_status']}, bad={v_bad['validator_status']}"))

    # 8. EvidenceValidator Inspector blocks contested entity with CONTESTED_CONFLICT
    v_conf = svc.run_validator_audit("MorbLM batch_size", "MorbLM", "batch_size", "32")
    checks.append(("UI-8: EvidenceValidator Inspector Abstains On Contested Fact", (not v_conf["validated"]) and v_conf["bundle_status"] == "CONTESTED_CONFLICT", f"status={v_conf['bundle_status']}"))

    lines = ["# 🖥️ Звіт MEM-09 (v1.13.0): NiceGUI Memory Engine Audit Acceptance Suite", f"- **Дата:** {datetime.now().isoformat()}", "", "| Acceptance-тест | Результат | Деталі |", "| :--- | :---: | :--- |"]
    for name, ok, det in checks:
        lines.append(f"| {name} | {'✅ PASS' if ok else '❌ FAIL'} | `{det}` |")
    out = Path.home() / "CGE-Studio" / "reports" / "mem" / "Stage9_MEM09_AuditUI_Report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
