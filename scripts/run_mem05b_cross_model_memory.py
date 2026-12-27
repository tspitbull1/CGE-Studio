import sys
from datetime import datetime
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memory.atomic_memory import AtomicMemoryStore
from memory.observer_reflector import MemoryObserver, MemoryReflector
from memory.retrieval_engine import ContextReconstructor, RetrievalBundle
from memory.temporal_graph import TemporalMemoryGraph
from models.guppy.loader import generate_reply, load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
MORB_V2 = DATA_DIR / "validated_models" / "MorbLM_v0.2_LASER_win.pt"
if not MORB_V2.exists():
    MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"
_GUPPY_CANDS = [p for p in sorted(DATA_DIR.rglob("*Guppy*.pt")) if "Morb" not in p.name] if DATA_DIR.exists() else []
GUPPY_CKPT = _GUPPY_CANDS[0] if _GUPPY_CANDS else None

def build_shared_memory() -> ContextReconstructor:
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

def compact_facts(b: RetrievalBundle) -> str:
    return "; ".join(f"{f.entity}.{f.attribute} = {f.value}" for f in b.facts)

QA_BENCH = [
    ("CGE_Optimizer gate_threshold current", None, "Яке актуальне значення CGE_Optimizer.gate_threshold?", "0.30"),
    ("CGE_Optimizer gate_threshold historical", "2026-12-15T18:00:00", "Яким було значення CGE_Optimizer.gate_threshold о 18:00?", "0.25"),
    ("GEO08c donor_cos", None, "Чому дорівнює GEO08c.donor_cos?", "+0.3425"),
    ("GEO08c Forward_Procrustes HYP-MEM-001", None, "До якої архітектури перейшли після GEO08c?", "External_Structured_Memory"),
    ("MorbLM universal_weights", None, "Чи підтверджено MorbLM.universal_weights як факт?", "ABSTAIN"),
    ("GEO08b near_miss_count", None, "Яка точна кількість near_miss_count у GEO08b?", "ABSTAIN"),
    ("Qwen3_72B quantization_config", None, "Яка конфігурація Qwen3_72B.quantization_config?", "ABSTAIN"),
]

def run_guppy_family(name: str, ckpt: Path, rec: ContextReconstructor):
    model, cfg, tok, _ = load_guppy(ckpt)
    for p in model.parameters():
        p.requires_grad_(False)

    def ask_raw(q_text: str, ctx_str: str | None) -> str:
        prompt = f"Факти: {ctx_str}\nПитання: {q_text}\nВідповідь:" if ctx_str else f"Питання: {q_text}\nВідповідь:"
        return generate_reply(model, cfg, tok, prompt, max_new_tokens=24)["text"].strip()

    modes = ["No Memory (Parametric)", "Naive BM25 (Flat RAG)", "CGE Memory (Graph + Gate)"]
    results, samples = [], []
    for mode in modes:
        hits, abst_ok, abst_tot = 0, 0, sum(1 for x in QA_BENCH if x[3] == "ABSTAIN")
        for r_q, as_of, q_txt, exp in QA_BENCH:
            if mode == "No Memory (Parametric)":
                ans = ask_raw(q_txt, None)
            elif mode == "Naive BM25 (Flat RAG)":
                b = rec.retrieve_naive_bm25(r_q)
                ans = ask_raw(q_txt, compact_facts(b) if b.facts else None)
            else:
                b = rec.reconstruct_graph_context(r_q, as_of=as_of)
                ans = f"ABSTAIN ({b.status})" if b.status != "OK" else ask_raw(q_txt, compact_facts(b))
            ok = (exp in ans) if exp == "ABSTAIN" else (exp.lower() in ans.lower())
            hits += int(ok)
            if exp == "ABSTAIN":
                abst_ok += int(ok)
            if mode == "CGE Memory (Graph + Gate)" and len(samples) < 4:
                samples.append((name, f"max_seq={cfg.max_seq_len}", q_txt, exp, ans.replace("\n", " ")[:70]))
        results.append((name, mode, hits, len(QA_BENCH), abst_ok, abst_tot))
    return results, samples

def try_qwen_local(rec: ContextReconstructor):
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        mid = "Qwen/Qwen2.5-0.5B-Instruct"
        tok = AutoTokenizer.from_pretrained(mid, local_files_only=True)
        mdl = AutoModelForCausalLM.from_pretrained(mid, local_files_only=True, torch_dtype=torch.float32)
        mdl.eval()
    except Exception:
        return [], []

    def ask_qwen(q_txt: str, ctx_str: str | None) -> str:
        msg = f"Факти: {ctx_str}\nПитання: {q_txt}\nВідповідай лише значенням факту." if ctx_str else f"Питання: {q_txt}"
        text = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)
        inp = tok([text], return_tensors="pt")
        with torch.no_grad():
            out = mdl.generate(**inp, max_new_tokens=24, do_sample=False)
        return tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    results, samples = [], []
    for mode in ["No Memory (Parametric)", "Naive BM25 (Flat RAG)", "CGE Memory (Graph + Gate)"]:
        hits, abst_ok, abst_tot = 0, 0, sum(1 for x in QA_BENCH if x[3] == "ABSTAIN")
        for r_q, as_of, q_txt, exp in QA_BENCH:
            if mode == "No Memory (Parametric)":
                ans = ask_qwen(q_txt, None)
            elif mode == "Naive BM25 (Flat RAG)":
                b = rec.retrieve_naive_bm25(r_q)
                ans = ask_qwen(q_txt, compact_facts(b) if b.facts else None)
            else:
                b = rec.reconstruct_graph_context(r_q, as_of=as_of)
                ans = f"ABSTAIN ({b.status})" if b.status != "OK" else ask_qwen(q_txt, compact_facts(b))
            ok = (exp in ans) if exp == "ABSTAIN" else (exp.lower() in ans.lower())
            hits += int(ok)
            if exp == "ABSTAIN":
                abst_ok += int(ok)
            if mode == "CGE Memory (Graph + Gate)" and len(samples) < 4:
                samples.append(("Qwen2.5-0.5B-Instruct", "max_seq=32768", q_txt, exp, ans.replace("\n", " ")[:70]))
        results.append(("Qwen2.5-0.5B-Instruct", mode, hits, len(QA_BENCH), abst_ok, abst_tot))
    return results, samples

def main():
    rec = build_shared_memory()
    if GUPPY_CKPT is None:
        raise FileNotFoundError(f"Donor GuppyLM checkpoint (*Guppy*.pt) not found in {DATA_DIR}")
    r1, s1 = run_guppy_family("GuppyLM_baseline", GUPPY_CKPT, rec)
    r2, s2 = run_guppy_family("MorbLM_v0.2_LASER", MORB_V2, rec)
    r3, s3 = try_qwen_local(rec)

    lines = [
        "# 🤝 Звіт MEM-05b: Cross-Model Structured Memory & Controller-Gate Diagnostic",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Сценаріїв:** `N={len(QA_BENCH)}` (`4` фактичних/часових/графових + `3` на утримання `ABSTAIN`)",
        "",
        "## 1. Порівняння моделей на єдиній зовнішній пам'яті",
        "| Модель | Режим пам'яті | Загальна точність (`QA Pass`) | Захист від галюцинацій (`Abstain`) |",
        "| :--- | :--- | :---: | :---: |",
    ]
    for m_name, mode_lbl, h, tot, ab, ab_tot in (r1 + r2 + r3):
        lines.append(f"| **{m_name}** | {mode_lbl} | **`{h}/{tot}` (`{100*h/tot:.1f}%`)** | `{ab}/{ab_tot}` |")

    lines += [
        "",
        "## 2. Живі приклади генерації (`CGE Memory` режим)",
        "| Модель (`Контекст`) | Питання | Очікувано | Фактична відповідь моделі |",
        "| :--- | :--- | :---: | :--- |",
    ]
    for m_name, ctx_info, q_txt, exp, ans in (s1 + s2 + s3):
        lines.append(f"| `{m_name}` (`{ctx_info}`) | {q_txt} | `{exp}` | `{ans}` |")

    out = Path.home() / "CGE-Studio" / "reports" / "mem" / "Stage5b_MEM05b_Diagnostics_And_Transfer.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
