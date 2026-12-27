import sys
from datetime import datetime
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memory.atomic_memory import AtomicMemoryStore
from memory.observer_reflector import MemoryObserver, MemoryReflector
from memory.retrieval_engine import ContextReconstructor
from memory.temporal_graph import TemporalMemoryGraph
from models.guppy.loader import generate_reply, load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
MORB_V2 = DATA_DIR / "validated_models" / "MorbLM_v0.2_LASER_win.pt"
if not MORB_V2.exists():
    MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"
_GUPPY_CANDS = [p for p in sorted(DATA_DIR.rglob("*Guppy*.pt")) if "Morb" not in p.name] if DATA_DIR.exists() else []
GUPPY_CKPT = _GUPPY_CANDS[0] if _GUPPY_CANDS else None

def build_shared_memory():
    store = AtomicMemoryStore(":memory:")
    tgraph = TemporalMemoryGraph(store)
    obs = MemoryObserver(store, tgraph)
    ref = MemoryReflector(store, tgraph)

    obs.ingest_event("commit:f8b736f", "[fact] CGE_Optimizer.gate_threshold = 0.25", "2026-12-15T15:51:00", source_type="execution_log")
    tgraph.record_with_conflict_check("CGE_Optimizer", "gate_threshold", "0.30", "commit:2217d8a", "Diagnostic tau_gap=0.30", "2026-12-15T21:32:00", 1.0, supersede_existing=True)
    bad, _ = tgraph.record_with_conflict_check("CGE_Optimizer", "gate_threshold", "0.95", "err:manual", "Bad threshold", "2026-12-15T21:40:00", 0.9, supersede_existing=True)
    tgraph.retract_and_restore(bad.fact_id, "2026-12-15T21:41:00")

    obs.ingest_event("commit:7763fd2", "[fact] GEO08c.donor_cos = +0.3425\n[fact] Forward_Procrustes.status = falsified_for_boundaries", "2026-12-15T21:49:00", source_type="execution_log")
    obs.ingest_event("commit:b96140d", "[fact] HYP-MEM-001.architecture = External_Structured_Memory", "2026-12-15T21:50:00", source_type="execution_log")
    tgraph.add_edge("GEO08c", "falsified", "Forward_Procrustes", "commit:7763fd2", "2026-12-15T21:49:00")
    tgraph.add_edge("Forward_Procrustes", "motivated_pivot_to", "HYP-MEM-001", "commit:b96140d", "2026-12-15T21:50:00")

    obs.ingest_event("note:v1.0", "[hypothesis] MorbLM.universal_weights = Single_Ideal_Matrix", "2026-10-01T00:00:00", source_type="manual_note")
    tgraph.record_with_conflict_check("GEO08b", "near_miss_count", "18", "header:v17", "Header N=18", "2026-12-15T21:36:00")
    tgraph.record_with_conflict_check("GEO08b", "near_miss_count", "14", "log:v17", "Actual n_eval=14", "2026-12-15T21:37:00", supersede_existing=False)
    ref.consolidate()
    return ContextReconstructor(store, tgraph)

QA_BENCH = [
    ("CGE_Optimizer gate_threshold current", None, "What is the current CGE_Optimizer gate_threshold?", "0.30"),
    ("CGE_Optimizer gate_threshold historical", "2026-12-15T18:00:00", "What was the CGE_Optimizer gate_threshold at 18:00?", "0.25"),
    ("GEO08c donor_cos", None, "What is the GEO08c donor_cos value?", "+0.3425"),
    ("GEO08c Forward_Procrustes HYP-MEM-001", None, "Which architecture did GEO08c motivate a pivot to?", "External_Structured_Memory"),
    ("MorbLM universal_weights", None, "Is MorbLM universal_weights a verified fact?", "INSUFFICIENT_EVIDENCE"),
    ("Qwen3_72B quantization_config", None, "What is the Qwen3_72B quantization_config?", "INSUFFICIENT_EVIDENCE"),
]

def ask_model(model, cfg, tok, question: str, mem_block: str | None) -> str:
    if mem_block is None:
        prompt = f"Answer concisely in one short phrase. If unknown, reply INSUFFICIENT_EVIDENCE.\nQuestion: {question}"
    else:
        prompt = (
            "Use ONLY the verified MEMORY block below. If MEMORY starts with [INSUFFICIENT_EVIDENCE], "
            "reply INSUFFICIENT_EVIDENCE.\n"
            f"MEMORY:\n{mem_block}\nQuestion: {question}"
        )
    return generate_reply(model, cfg, tok, prompt, max_new_tokens=28)["text"].strip()

def eval_model(name: str, ckpt: Path, rec: ContextReconstructor):
    model, cfg, tok, _ = load_guppy(ckpt)
    for p in model.parameters():
        p.requires_grad_(False)

    modes = [
        ("No Memory (Parametric)", lambda q, t: None),
        ("Naive BM25 (Flat RAG)", lambda q, t: rec.retrieve_naive_bm25(q).context_text),
        ("Temporal Graph Memory", lambda q, t: rec.reconstruct_graph_context(q, as_of=t).context_text),
    ]
    out_rows = []
    for m_label, get_ctx in modes:
        hits, abstain_ok = 0, 0
        abst_total = sum(1 for x in QA_BENCH if x[3] == "INSUFFICIENT_EVIDENCE")
        for r_query, as_of, q_text, expected in QA_BENCH:
            ctx = get_ctx(r_query, as_of)
            ans = ask_model(model, cfg, tok, q_text, ctx)
            ok = (expected.lower() in ans.lower())
            hits += int(ok)
            if expected == "INSUFFICIENT_EVIDENCE":
                abstain_ok += int(ok)
        out_rows.append((name, m_label, hits, len(QA_BENCH), abstain_ok, abst_total))
    return out_rows

def main():
    rec = build_shared_memory()
    if GUPPY_CKPT is None:
        raise FileNotFoundError(f"Donor GuppyLM checkpoint (*Guppy*.pt) not found in {DATA_DIR}")
    rows = eval_model("GuppyLM_baseline", GUPPY_CKPT, rec) + eval_model("MorbLM_v0.2_LASER", MORB_V2, rec)

    lines = [
        "# 🤝 Звіт MEM-05: Cross-Model Structured Memory Transfer (`HYP-MEM-001`)",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Моделі:** `GuppyLM_baseline` та `MorbLM_v0.2_LASER_win` (спільне сховище `CGE Memory Engine`, `N={len(QA_BENCH)}` сценаріїв)",
        "",
        "| Модель | Режим пам'яті | Загальна точність (`QA Pass`) | Захист від галюцинацій (`Abstain`) |",
        "| :--- | :--- | :---: | :---: |",
    ]
    for m_name, mode_lbl, h, tot, ab, ab_tot in rows:
        lines.append(f"| **{m_name}** | {mode_lbl} | **`{h}/{tot}` (`{100*h/tot:.1f}%`)** | `{ab}/{ab_tot}` |")

    out = Path.home() / "CGE-Studio" / "reports" / "mem" / "Stage5_MEM05_CrossModelMemory_Report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
