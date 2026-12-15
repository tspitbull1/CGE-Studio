from dataclasses import dataclass
from pathlib import Path
import re
from memory.atomic_memory import AtomicMemoryStore
from memory.observer_reflector import MemoryObserver, MemoryReflector
from memory.retrieval_engine import ContextReconstructor, RetrievalBundle
from memory.temporal_graph import TemporalMemoryGraph

@dataclass
class QuerySpec:
    entity: str | None = None
    attribute: str | None = None
    as_of: str | None = None
    answer_type: str = "scalar"          # scalar | entity_target
    allowed_values: list[str] | None = None

@dataclass
class MemoryResponse:
    status: str                          # OK | INSUFFICIENT_EVIDENCE | CONTESTED_CONFLICT | UNSUPPORTED_CLAIM
    compact_context: str
    answer: str
    validated: bool
    est_tokens: int

class EvidenceValidator:
    """Strict post-generation verifier checking claim alignment against QuerySpec and rejecting extraneous numbers."""
    def _target_values(self, bundle: RetrievalBundle, spec: QuerySpec | None) -> list[str]:
        if spec is None:
            vals = [f.value.strip().lower() for f in bundle.facts]
            vals.extend(e.dst_entity.strip().lower() for e in bundle.edges)
            return vals
        if spec.allowed_values:
            return [v.strip().lower() for v in spec.allowed_values if v.strip()]
        if spec.answer_type == "entity_target":
            targets = [e.dst_entity.strip().lower() for e in bundle.edges]
            if spec.entity:
                e_low = spec.entity.lower()
                reachable = [e.dst_entity.strip().lower() for e in bundle.edges if e.src_entity.lower() != e_low or len(bundle.edges) == 1]
                targets = reachable or targets
            reached_vals = [f.value.strip().lower() for f in bundle.facts if f.entity.strip().lower() in targets]
            return reached_vals + targets
        matched = []
        for f in bundle.facts:
            if spec.entity and f.entity.lower() != spec.entity.lower():
                continue
            if spec.attribute and f.attribute.lower() != spec.attribute.lower():
                continue
            matched.append(f.value.strip().lower())
        return matched

    def validate(self, answer: str, bundle: RetrievalBundle, spec: QuerySpec | None = None) -> tuple[bool, str]:
        if bundle.status != "OK":
            return False, bundle.status
        ans_clean = answer.strip().lower()
        if not ans_clean:
            return False, "UNSUPPORTED_CLAIM"
        target_vals = self._target_values(bundle, spec)
        if not target_vals:
            return False, "UNSUPPORTED_CLAIM"

        # 1. Заборона на сторонні або застарілі числа у відповіді (напр. "0.30 — але 0.25")
        ans_nums = set(re.findall(r"[-+]?\d+(?:\.\d+)?", ans_clean))
        tgt_nums = set(re.findall(r"[-+]?\d+(?:\.\d+)?", " ".join(target_vals)))
        if ans_nums and not ans_nums.issubset(tgt_nums):
            return False, "UNSUPPORTED_CLAIM"

        # 2. Заборона на підміну значенням з іншого факту контексту
        other_vals = [
            f.value.strip().lower() for f in bundle.facts
            if f.value.strip().lower() not in target_vals and len(f.value.strip()) >= 3
        ]
        if any(ov in ans_clean for ov in other_vals):
            return False, "UNSUPPORTED_CLAIM"

        # 3. Перевірка фактичної присутності цільового доказу
        if any(tv in ans_clean or ans_clean == tv for tv in target_vals):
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

    def observe(self, source_id: str, raw_text: str, timestamp: str, source_type: str | None = None, auto_consolidate: bool = True):
        return self.observer.ingest_event(source_id, raw_text, timestamp, source_type=source_type, auto_consolidate=auto_consolidate)

    def update_fact(self, entity: str, attr: str, val: str, source_id: str, quote: str, valid_from: str, supersede: bool = True):
        return self.tgraph.record_with_conflict_check(entity, attr, val, source_id, quote, valid_from, confidence=1.0, supersede_existing=supersede)

    def link(self, src: str, relation: str, dst: str, source_id: str, valid_from: str):
        return self.tgraph.add_edge(src, relation, dst, source_id, valid_from)

    def format_compact_context(self, bundle: RetrievalBundle) -> str:
        parts = [f"{f.entity}.{f.attribute} = {f.value}" for f in bundle.facts]
        parts.extend(f"Causal link: {e.src_entity} -> {e.dst_entity} ({e.relation})" for e in bundle.edges)
        return "; ".join(parts)

    def query_with_reader(
        self, retrieval_query: str, question_text: str, reader_fn=None,
        as_of: str | None = None, spec: QuerySpec | None = None, direct_lookup: bool = False,
    ) -> MemoryResponse:
        eff_as_of = as_of or (spec.as_of if spec else None)
        bundle = self.reconstructor.reconstruct_graph_context(retrieval_query, as_of=eff_as_of)
        compact = self.format_compact_context(bundle)
        if bundle.status != "OK":
            return MemoryResponse(bundle.status, compact, f"ABSTAIN ({bundle.status})", True, bundle.est_tokens)
        if direct_lookup or reader_fn is None:
            tvals = self.validator._target_values(bundle, spec)
            ans = tvals[0] if tvals else "ABSTAIN (UNSUPPORTED_CLAIM)"
            ok, st = self.validator.validate(ans, bundle, spec)
            return MemoryResponse(st, compact, ans, ok, bundle.est_tokens)
        raw_ans = reader_fn(question_text, compact)
        ok, v_status = self.validator.validate(raw_ans, bundle, spec)
        final_ans = raw_ans if ok else f"ABSTAIN ({v_status}: ungrounded '{raw_ans[:40]}')"
        return MemoryResponse(v_status, compact, final_ans, ok, bundle.est_tokens)
