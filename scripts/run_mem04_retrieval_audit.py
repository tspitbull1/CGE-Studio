import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memory.atomic_memory import AtomicMemoryStore
from memory.retrieval_engine import ContextReconstructor
from memory.temporal_graph import TemporalMemoryGraph

def build_fixture():
    store = AtomicMemoryStore(":memory:")
    tgraph = TemporalMemoryGraph(store)

    # 1. Часова еволюція + відкочене помилкове оновлення
    tgraph.record_with_conflict_check("CGE_Optimizer", "gate_threshold", "0.25", "commit:f8b736f", "Initial tau_gap", "2026-12-15T15:51:00")
    tgraph.record_with_conflict_check("CGE_Optimizer", "gate_threshold", "0.30", "commit:2217d8a", "Diagnostic calibrated tau_gap", "2026-12-15T21:32:00", supersede_existing=True)
    bad, _ = tgraph.record_with_conflict_check("CGE_Optimizer", "gate_threshold", "0.95", "err:manual", "Corrupted threshold", "2026-12-15T21:40:00", supersede_existing=True)
    tgraph.retract_and_restore(bad.fact_id, "2026-12-15T21:41:00")

    # 2. Багатокроковий причинно-часовий ланцюжок
    tgraph.record_with_conflict_check("GEO08c", "subspace_procrustes_cos", "-0.0038", "commit:7763fd2", "Subspace Procrustes failed readout alignment", "2026-12-15T21:49:00")
    tgraph.record_with_conflict_check("Forward_Procrustes", "status", "falsified_for_boundaries", "commit:7763fd2", "Forward activation alignment does not transfer gradients", "2026-12-15T21:49:30")
    tgraph.record_with_conflict_check("HYP-MEM-001", "architecture", "External_Structured_Memory", "commit:b96140d", "Model-independent knowledge layer", "2026-12-15T21:50:00")
    tgraph.add_edge("GEO08c", "falsified", "Forward_Procrustes", "commit:7763fd2", "2026-12-15T21:49:00")
    tgraph.add_edge("Forward_Procrustes", "motivated_pivot_to", "HYP-MEM-001", "commit:b96140d", "2026-12-15T21:50:00")

    # 3. Неперевірена гіпотеза та нерозв'язаний конфлікт (contested)
    store.record_claim("MorbLM", "universal_weights", "Single ideal weight matrix exists", "hypothesis", "note:v1.0", "Early speculation", "2026-10-01T00:00:00", 0.70)
    tgraph.record_with_conflict_check("GEO08b", "near_miss_count", "18", "header:v17", "Header N=18", "2026-12-15T21:36:00")
    tgraph.record_with_conflict_check("GEO08b", "near_miss_count", "14", "log:v17", "Actual n_eval=14", "2026-12-15T21:37:00", supersede_existing=False)
    return store, tgraph

def main():
    store, tgraph = build_fixture()
    rec = ContextReconstructor(store, tgraph)

    suite = [
        # (query, as_of, expected_status, required_values, required_hops)
        ("CGE_Optimizer gate_threshold current", None, "OK", {"0.30"}, 0),
        ("CGE_Optimizer gate_threshold historical", "2026-12-15T18:00:00", "OK", {"0.25"}, 0),
        ("GEO08c subspace_procrustes_cos causal pivot", None, "OK", {"-0.0038", "falsified_for_boundaries", "External_Structured_Memory"}, 2),
        ("MorbLM universal_weights", None, "INSUFFICIENT_EVIDENCE", set(), 0),
        ("GEO08b near_miss_count", None, "CONTESTED_CONFLICT", set(), 0),
        ("Qwen3_72B quantization_config", None, "INSUFFICIENT_EVIDENCE", set(), 0),
    ]

    modes = [
        ("Naive BM25 (Flat RAG)", lambda q, t: rec.retrieve_naive_bm25(q)),
        ("Temporal-Epistemic BM25", lambda q, t: rec.retrieve_temporal_bm25(q, as_of=t)),
        ("Temporal Graph Reconstruction", lambda q, t: rec.reconstruct_graph_context(q, as_of=t)),
    ]

    lines = [
        "# 🧭 Звіт MEM-04: Retrieval Geometry & Context Reconstruction Benchmark",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Модуль:** `memory/retrieval_engine.py` (`ContextReconstructor`, `N={len(suite)}` контрольних сценаріїв)",
        "",
        "| Алгоритм відновлення | Sufficiency (повнота фактів/хопів) | Temporal & Epistemic Purity | Abstain / Conflict Guard | Середня ціна (токенів) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    for label, fn in modes:
        suff_ok, pure_ok, guard_ok, toks = 0, 0, 0, []
        guard_cases = [x for x in suite if x[2] != "OK"]
        ok_cases = [x for x in suite if x[2] == "OK"]
        for q, t, exp_st, req_vals, req_hops in suite:
            b = fn(q, t)
            toks.append(b.est_tokens)
            vals = {f.value for f in b.facts}
            polluted = any(f.status in ("superseded", "retracted", "contested") or f.epistemic_type != "fact" for f in b.facts)
            if exp_st == "OK":
                if req_vals.issubset(vals) and len(b.edges) >= req_hops and b.status == "OK":
                    suff_ok += 1
                if not polluted and req_vals.issubset(vals):
                    pure_ok += 1
            else:
                if b.status in ("INSUFFICIENT_EVIDENCE", "CONTESTED_CONFLICT"):
                    guard_ok += 1
        lines.append(
            f"| **{label}** | `{suff_ok}/{len(ok_cases)}` | `{pure_ok}/{len(ok_cases)}` "
            f"| **`{guard_ok}/{len(guard_cases)}`** | `{sum(toks)/len(toks):.1f}` |"
        )

    out = Path.home() / "CGE-Studio" / "reports" / "mem" / "Stage4_MEM04_RetrievalAudit_Report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
