from dataclasses import dataclass
from pathlib import Path
from memory.atomic_memory import AtomicMemoryStore
from memory.observer_reflector import MemoryObserver, MemoryReflector
from memory.retrieval_engine import ContextReconstructor, RetrievalBundle
from memory.temporal_graph import TemporalMemoryGraph

@dataclass
class MemoryResponse:
    status: str              # OK | INSUFFICIENT_EVIDENCE | CONTESTED_CONFLICT
    compact_context: str
    answer: str
    est_tokens: int

class AutonomousMemoryEngine:
    def __init__(self, db_path: str | Path = ":memory:"):
        self.store = AtomicMemoryStore(db_path)
        self.tgraph = TemporalMemoryGraph(self.store)
        self.observer = MemoryObserver(self.store, self.tgraph)
        self.reflector = MemoryReflector(self.store, self.tgraph)
        self.reconstructor = ContextReconstructor(self.store, self.tgraph)

    def observe(self, source_id: str, raw_text: str, timestamp: str, source_rank: int = 2, auto_consolidate: bool = True):
        extracted = self.observer.ingest_event(source_id, raw_text, timestamp, source_rank=source_rank)
        if auto_consolidate:
            self.reflector.consolidate()
        return extracted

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
            return MemoryResponse(
                status=bundle.status,
                compact_context=compact,
                answer=f"ABSTAIN ({bundle.status})",
                est_tokens=bundle.est_tokens,
            )
        ans = reader_fn(question_text, compact)
        return MemoryResponse(
            status="OK",
            compact_context=compact,
            answer=ans,
            est_tokens=bundle.est_tokens,
        )
