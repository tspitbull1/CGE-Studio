from dataclasses import dataclass
from pathlib import Path
import re
from memory.atomic_memory import AtomicMemoryStore
from memory.observer_reflector import MemoryObserver, MemoryReflector
from memory.retrieval_engine import ContextReconstructor, RetrievalBundle
from memory.temporal_graph import TemporalMemoryGraph

@dataclass
class MemoryResponse:
    status: str              # OK | INSUFFICIENT_EVIDENCE | CONTESTED_CONFLICT | UNSUPPORTED_CLAIM
    compact_context: str
    answer: str
    validated: bool
    est_tokens: int

class EvidenceValidator:
    """Independent post-generation verifier ensuring reader answers are grounded in retrieved evidence."""
    def validate(self, answer: str, bundle: RetrievalBundle) -> tuple[bool, str]:
        if bundle.status != "OK":
            return False, bundle.status
        ans_clean = answer.strip().lower()
        if not ans_clean:
            return False, "UNSUPPORTED_CLAIM"
        allowed_vals = [f.value.strip().lower() for f in bundle.facts]
        allowed_vals.extend(e.dst_entity.strip().lower() for e in bundle.edges)
        for val in allowed_vals:
            if val and (val in ans_clean or ans_clean in val):
                return True, "OK"
        # Перевірка числових токенів на підміну застарілими числами
        ans_nums = set(re.findall(r"[-+]?\d+(?:\.\d+)?", ans_clean))
        ev_nums = set(re.findall(r"[-+]?\d+(?:\.\d+)?", " ".join(allowed_vals)))
        if ans_nums and ans_nums.issubset(ev_nums):
            return True, "OK"
        return False, "UNSUPPORTED_CLAIM"

class AutonomousMemoryEngine:
    def __init__(self, db_path: str | Path = ":memory:"):
        self.store = AtomicMemoryStore(db_path)
        self.tgraph = TemporalMemoryGraph(self.store)
        self.observer = MemoryObserver(self.store, self.tgraph)
        self.reflector = MemoryReflector(self.store, self.tgraph)
        self.reconstructor = ContextReconstructor(self.store, self.tgraph)
        self.validator = EvidenceValidator()

    def observe(self, source_id: str, raw_text: str, timestamp: str, source_rank: int = 2, auto_consolidate: bool = True):
        return self.observer.ingest_event(source_id, raw_text, timestamp, source_rank=source_rank, auto_consolidate=auto_consolidate)

    def update_fact(self, entity: str, attr: str, val: str, source_id: str, quote: str, valid_from: str, supersede: bool = True):
        return self.tgraph.record_with_conflict_check(
            entity, attr, val, source_id, quote, valid_from, confidence=1.0, supersede_existing=supersede
        )

    def link(self, src: str, relation: str, dst: str, source_id: str, valid_from: str):
        return self.tgraph.add_edge(src, relation, dst, source_id, valid_from)

    def format_compact_context(self, bundle: RetrievalBundle) -> str:
        parts = [f"{f.entity}.{f.attribute} = {f.value}" for f in bundle.facts]
        parts.extend(f"Causal link: {e.src_entity} -> {e.dst_entity} ({e.relation})" for e in bundle.edges)
        return "; ".join(parts)

    def query_with_reader(
        self, retrieval_query: str, question_text: str, reader_fn, as_of: str | None = None
    ) -> MemoryResponse:
        bundle = self.reconstructor.reconstruct_graph_context(retrieval_query, as_of=as_of)
        compact = self.format_compact_context(bundle)
        if bundle.status != "OK":
            return MemoryResponse(bundle.status, compact, f"ABSTAIN ({bundle.status})", True, bundle.est_tokens)
        raw_ans = reader_fn(question_text, compact)
        ok, v_status = self.validator.validate(raw_ans, bundle)
        final_ans = raw_ans if ok else f"ABSTAIN ({v_status}: ungrounded '{raw_ans[:32]}')"
        return MemoryResponse(v_status, compact, final_ans, ok, bundle.est_tokens)
