import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memory.atomic_memory import AtomicMemoryStore
from memory.observer_reflector import MemoryObserver, MemoryReflector
from memory.temporal_graph import TemporalMemoryGraph

def main():
    store = AtomicMemoryStore(":memory:")
    tgraph = TemporalMemoryGraph(store)
    observer = MemoryObserver(store, tgraph)
    reflector = MemoryReflector(store, tgraph)

    # 1. Шум + структуровані спостереження з реального експерименту GEO-08c
    raw_log_1 = """
    Привіт, запускаємо черговий прогін на CPU, вентилятор трохи шумить.
    [fact] GEO08c.donor_cos = +0.3425
    [fact] GEO08c.subspace_procrustes_cos = -0.0038
    [interpretation] GEO08c.readout_finding = Forward activation Procrustes does not align decision boundaries
    [hypothesis] MemoryEngine.hyp_mem_001 = External structured memory transfers across models
    """
    ext_1 = observer.ingest_event("exec_log:GEO-08c", raw_log_1, "2026-12-15T21:49:00", source_type="execution_log", auto_consolidate=False)

    # 2. Чернетка зі старим/помилковим значенням (нижчий ранг джерела = 1)
    raw_draft = "[fact] GEO08c.donor_cos = +0.1773"
    observer.ingest_event("draft_note:GEO-08b", raw_draft, "2026-12-15T21:36:00", source_type="manual_note", auto_consolidate=False)

    # 3. Спроба агента перетворити власну гіпотезу на підтверджений факт (циклічне посилання)
    hyp_fact = [f for f in ext_1 if f.epistemic_type == "hypothesis"][0]
    circ = observer.ingest_event(
        hyp_fact.fact_id,
        "[fact] MemoryEngine.hyp_mem_001 = External structured memory transfers across models",
        "2026-12-15T21:53:00",
        source_type="audit_report", auto_consolidate=False,
    )

    contested_before = len(tgraph.get_contested())
    resolutions = reflector.consolidate()
    contested_after = len(tgraph.get_contested())

    clean_cos = store.query("GEO08c", "donor_cos", verified_only=True)
    clean_hyp = store.query("MemoryEngine", "hyp_mem_001", verified_only=True)
    raw_count = store.conn.execute("SELECT COUNT(*) FROM raw_events").fetchone()[0]

    checks = [
        ("Noise Filtering (Observer відсіяв розмовний шум, вилучив 4 твердження)", len(ext_1) == 4, f"extracted={len(ext_1)}"),
        ("Conflict Flagging (розбіжність між звітом і логом зафіксована до консолідації)", contested_before == 2, f"contested_before={contested_before}"),
        ("Reflector Consolidation (пріоритет execution_log переміг draft_note)", len(resolutions) == 1 and clean_cos[0].value == "+0.3425" and contested_after == 0, f"winner={clean_cos[0].value}"),
        ("Anti-Circular Promotion (повтор гіпотези не підвищує її до verified fact)", len(circ) == 1 and circ[0].epistemic_type == "hypothesis" and len(clean_hyp) == 0, f"circ_type={circ[0].epistemic_type}"),
        ("Immutable Raw Journal (усі 3 вхідні події збережені без перезапису)", raw_count == 3, f"raw_events={raw_count}"),
    ]

    lines = [
        "# 🔭 Звіт MEM-03: Observational Memory (`Observer` & `Reflector`) Audit",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Модуль:** `memory/observer_reflector.py` (`MemoryObserver`, `MemoryReflector`)",
        "",
        "| Перевірка спостережної пам'яті | Результат | Деталі верифікації |",
        "| :--- | :---: | :--- |",
    ]
    for name, ok, det in checks:
        lines.append(f"| {name} | {'✅ PASS' if ok else '❌ FAIL'} | `{det}` |")

    out = Path.home() / "CGE-Studio" / "reports" / "mem" / "Stage3_MEM03_ObserverAudit_Report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
