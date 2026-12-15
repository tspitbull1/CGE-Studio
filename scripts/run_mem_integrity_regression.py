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
    obs = MemoryObserver(store, tgraph)
    ref = MemoryReflector(store, tgraph)

    # 1. Конфлікт рівного рангу (Experiment_X) + непов'язана подія (SpecialTournament)
    obs.ingest_event("src:A", "[fact] Experiment_X.sample_size = 18", "2026-12-15T21:36:00", source_rank=2)
    obs.ingest_event("src:B", "[fact] Experiment_X.sample_size = 14", "2026-12-15T21:37:00", source_rank=2)
    obs.ingest_event("rule:2026", "[fact] SpecialTournament.energy_limit = 3", "2026-12-15T22:00:00", source_rank=3)

    # 2. Конфлікт різного рангу (execution_log=3 перемагає draft_note=1)
    obs.ingest_event("draft:1", "[fact] GEO08c.donor_cos = 0.1773", "2026-12-15T21:36:00", source_rank=1)
    obs.ingest_event("log:1", "[fact] GEO08c.donor_cos = 0.3425", "2026-12-15T21:49:00", source_rank=3)

    # 3. Багатокроковий антициклічний захист: hypothesis -> intermediate_evt -> claim
    h_facts = obs.ingest_event("note:0", "[hypothesis] MorbLM.ideal_weights = True", "2026-12-15T20:00:00", source_rank=1)
    obs.ingest_event(h_facts[0].fact_id, "[interpretation] MorbLM.step1 = Derived_Note", "2026-12-15T20:05:00", source_rank=2)
    step1_id = store.query("MorbLM", "step1", verified_only=False)[0].fact_id
    step2 = obs.ingest_event(step1_id, "[fact] MorbLM.ideal_weights = True", "2026-12-15T20:10:00", source_rank=3)

    # 4. Багатогілковий причинно-часовий граф (2 наслідки з одного вузла)
    tgraph.add_edge("GEO08c", "falsified", "Forward_Procrustes", "commit:7763fd2", "2026-12-15T21:49:00")
    tgraph.add_edge("GEO08c", "motivated", "HYP-MEM-001", "commit:b96140d", "2026-12-15T21:50:00")
    paths = tgraph.trace_causal_paths("GEO08c", as_of="2026-12-15T22:05:00")

    dec_rows = store.conn.execute("SELECT * FROM reflector_decisions").fetchall()
    checks = [
        ("P0-1: Equal-Rank Conflict Preserved (Experiment_X лишається contested)", len(store.query("Experiment_X", "sample_size")) == 0 and len(tgraph.get_contested()) == 2, f"contested={len(tgraph.get_contested())}"),
        ("P0-2: Temporal as_of Isolates Contested (as_of=21:38 не повертає contested)", len(store.query("Experiment_X", "sample_size", as_of="2026-12-15T21:38:00")) == 0, "as_of_clean=[]"),
        ("P0-3: Higher-Rank Source Resolves Conflict (rank 3 > rank 1 -> 0.3425)", store.query("GEO08c", "donor_cos")[0].value == "0.3425", "winner=0.3425"),
        ("P0-4: Multi-Hop Anti-Circular Provenance (2-hop hypothesis лишається hypothesis)", step2[0].epistemic_type == "hypothesis" and len(store.query("MorbLM", "ideal_weights", verified_only=True)) == 0, f"type={step2[0].epistemic_type}"),
        ("P0-5: Multi-Branch Causal BFS (повертає обидві гілки з GEO08c)", len(paths) == 2 and {p[0].dst_entity for p in paths} == {"Forward_Procrustes", "HYP-MEM-001"}, f"branches={len(paths)}"),
        ("P0-6: Reflector Decision Audit Log (зафіксовані причини рішень)", len(dec_rows) >= 2, f"logged_decisions={len(dec_rows)}"),
    ]

    lines = [
        "# 🛡️ Звіт MEM-Integrity: P0 Regression & Evidence-Preserving Memory Audit (`HYP-MEM-002`)",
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
