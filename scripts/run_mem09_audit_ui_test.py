from datetime import datetime
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memory.audit_service import MemoryAuditService

def main():
    # Empty service must remain empty unless demo data is explicitly requested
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
    trns = [t["outcome"] for t in svc.list_transitions()]
    checks.append(("UI-4: Transition Audit Logs OUT_OF_ORDER_HISTORICAL_INSERT", "OUT_OF_ORDER_HISTORICAL_INSERT" in trns, f"outcomes={trns}"))

    target_f = [f for f in facts if f["entity"] == "CGE_Optimizer" and f["value"] == "0.30"][0]
    prov = svc.trace_fact_provenance(target_f["fact_id"])
    checks.append(("UI-5: Exact Provenance Chain With claim_id (Zero Gaps)", prov["ok"] and prov["claim_id"].startswith("clm_") and len(prov["steps"]) == 6, f"claim_id={prov['claim_id']}, gaps={prov['gaps']}"))

    orphan = svc.engine.store.record_claim("Orphan_1", "status", "RawInsert", "fact", "orphan:src", "unverified note", "2026-12-15T15:00:00", 0.9)
    prov_gap = svc.trace_fact_provenance(orphan.fact_id)
    checks.append(("UI-6: Provenance Flags Missing Source/Guard Gaps", (not prov_gap["ok"]) and "MISSING_RAW_SOURCE" in prov_gap["gaps"] and "NO_GUARD_AUDIT_RECORD" in prov_gap["gaps"], f"gaps={prov_gap['gaps']}"))

    # Two facts from same source_id at different timestamps keep distinct provenance
    svc.ingest_event("log:shared_src", "execution_log", "Поріг CGE_Optimizer становить 0.25.", "2026-12-15T08:00:00")
    svc.ingest_event("log:shared_src", "execution_log", "Ми змінили поріг CGE_Optimizer з 0.25 на 0.30.", "2026-12-15T09:00:00")
    f_08 = [f for f in svc.list_atomic_facts() if f["source_id"] == "log:shared_src" and f["valid_from"] == "2026-12-15T08:00:00"][0]
    f_09 = [f for f in svc.list_atomic_facts() if f["source_id"] == "log:shared_src" and f["valid_from"] == "2026-12-15T09:00:00"][0]
    p_08, p_09 = svc.trace_fact_provenance(f_08["fact_id"]), svc.trace_fact_provenance(f_09["fact_id"])
    checks.append(("UI-7: Same Source Different Timestamps Keep Distinct claim_id", p_08["claim_id"] != p_09["claim_id"] and p_08["ok"] and p_09["ok"], f"c08={p_08['claim_id']}, c09={p_09['claim_id']}"))

    v_ok = svc.run_validator_audit("CGE_Optimizer gate_threshold", "CGE_Optimizer", "gate_threshold", "0.30")
    v_bad = svc.run_validator_audit("CGE_Optimizer gate_threshold", "CGE_Optimizer", "gate_threshold", "0.99")
    checks.append(("UI-8: EvidenceValidator Inspector Accepts 0.30 & Blocks 0.99", v_ok["validated"] and (not v_bad["validated"]), f"ok={v_ok['validator_status']}, bad={v_bad['validator_status']}"))

    v_conf = svc.run_validator_audit("MorbLM batch_size", "MorbLM", "batch_size", "32")
    checks.append(("UI-9: EvidenceValidator Inspector Abstains On Contested Fact", (not v_conf["validated"]) and v_conf["bundle_status"] == "CONTESTED_CONFLICT", f"status={v_conf['bundle_status']}"))

    lines = ["# 🖥️ Звіт MEM-09 (v1.13.1): NiceGUI Audit Integrity Hardening Suite", f"- **Дата:** {datetime.now().isoformat()}", "", "| Тест | Результат | Деталі |", "| :--- | :---: | :--- |"]
    for name, ok, det in checks:
        lines.append(f"| {name} | {'✅ PASS' if ok else '❌ FAIL'} | `{det}` |")
    out = Path.home() / "CGE-Studio" / "reports" / "mem" / "Stage9_MEM09_AuditUI_Report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
