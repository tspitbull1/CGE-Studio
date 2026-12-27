import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memory.atomic_memory import AtomicMemoryStore
from memory.temporal_graph import TemporalMemoryGraph

def main():
    store = AtomicMemoryStore(":memory:")
    tgraph = TemporalMemoryGraph(store)

    # 1. Еволюція конфігурації та помилкове оновлення з подальшим відкатом
    f_v1, _ = tgraph.record_with_conflict_check(
        "MorbLM", "active_checkpoint", "MorbLM_v0.2.pt",
        "manifest:v1.3", "Base checkpoint", "2026-10-15T10:00:00", 1.0,
    )
    f_v2, _ = tgraph.record_with_conflict_check(
        "MorbLM", "active_checkpoint", "MorbLM_v0.2_LASER_win.pt",
        "commit:2217d8a", "SHA-256: bc8d597da66306c4", "2026-12-15T21:32:00", 1.0,
        supersede_existing=True,
    )
    f_err, _ = tgraph.record_with_conflict_check(
        "MorbLM", "active_checkpoint", "MorbLM_corrupted_test.pt",
        "manual_override_err", "Unverified test weights", "2026-12-15T21:55:00", 0.9,
        supersede_existing=True,
    )
    restored = tgraph.retract_and_restore(f_err.fact_id, "2026-12-15T21:56:00")

    # 2. Виявлення суперечності між двома джерелами (supersede_existing=False)
    c1, _ = tgraph.record_with_conflict_check(
        "GEO-08b", "near_miss_count", "N=18",
        "report_header_v17", "Header stated N=18", "2026-12-15T21:36:00", 0.8,
    )
    c2, det_conflicts = tgraph.record_with_conflict_check(
        "GEO-08b", "near_miss_count", "N=14",
        "execution_log_v17", "Actual n_eval=14", "2026-12-15T21:37:00", 1.0,
        supersede_existing=False,
    )

    # 3. Причинно-часовий граф дослідницьких рішень
    tgraph.add_edge("GEO-08c", "falsified", "Forward_Procrustes_Transfer", "commit:7763fd2", "2026-12-15T21:49:00")
    tgraph.add_edge("Forward_Procrustes_Transfer", "motivated_pivot_to", "HYP-MEM-001", "commit:b96140d", "2026-12-15T21:50:00")
    chain = tgraph.trace_causal_chain("GEO-08c", as_of="2026-12-15T21:55:00")

    contested = tgraph.get_contested()
    curr_ckpt = store.query("MorbLM", "active_checkpoint")
    bad_rec = store.get_by_id(f_err.fact_id)

    checks = [
        ("Contradiction Detection (суперечливі факти переводяться у contested)", len(det_conflicts) == 1 and len(contested) == 2, f"contested_rows={len(contested)}"),
        ("Conflict Isolation (contested-факти не потрапляють у чистий активний запит)", len(store.query("GEO-08b", "near_miss_count")) == 0, "active_clean=[]"),
        ("Erroneous Update Rollback (відкат хибного оновлення відновлює попередній факт)", restored is not None and curr_ckpt[0].value == "MorbLM_v0.2_LASER_win.pt", curr_ckpt[0].value),
        ("Audit Trail Preservation (відкочений запис зберігається зі статусом retracted)", bad_rec is not None and bad_rec.status == "retracted", f"bad_status={bad_rec.status}"),
        ("Temporal Causal Chain Traversal (відновлення 2-крокового ланцюжка рішень)", len(chain) == 2 and chain[-1].dst_entity == "HYP-MEM-001", " -> ".join(e.dst_entity for e in chain)),
    ]

    lines = [
        "# 🕸️ Звіт MEM-02: Temporal Graph, Contradiction Detection & Rollback Audit",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Модуль:** `memory/temporal_graph.py` (`TemporalMemoryGraph`)",
        "",
        "| Перевірка часового графа | Результат | Деталі верифікації |",
        "| :--- | :---: | :--- |",
    ]
    for name, ok, det in checks:
        lines.append(f"| {name} | {'✅ PASS' if ok else '❌ FAIL'} | `{det}` |")

    out = Path.home() / "CGE-Studio" / "reports" / "mem" / "Stage2_MEM02_TemporalAudit_Report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
