from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
import re
from memory.atomic_memory import AtomicMemoryStore
from memory.observer_reflector import MemoryObserver, MemoryReflector
from memory.retrieval_engine import ContextReconstructor, RetrievalBundle
from memory.temporal_graph import TemporalMemoryGraph

NUM_RE = re.compile(r"(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?![A-Za-z0-9_])")
CONTRA_RE = re.compile(
    r"\b(але|проте|однак|фактично|іншого атрибута|не є|but|however|actually|different attribute|wrong attribute)\b",
    re.IGNORECASE,
)
EAV_PAIR_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_\-]+)\.([A-Za-z][A-Za-z0-9_]+)\b")
WORD_RE = re.compile(r"[a-zа-яіїєґ][a-zа-яіїєґ0-9_\-]*", re.IGNORECASE)
LABEL_STOP = {"відповідь", "значення", "answer", "value", "is", "є", "дорівнює", "equals"}

def parse_decimal(text: str) -> Decimal | None:
    try:
        return Decimal(text.strip()).normalize()
    except (InvalidOperation, ValueError):
        return None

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
    bundle: RetrievalBundle | None = None

class EvidenceValidator:
    """Strict post-generation verifier: Decimal numeric equality, exact word-boundary strings, contradiction guard."""
    def _target_values(self, bundle: RetrievalBundle, spec: QuerySpec | None) -> list[str]:
        if spec is None:
            return [f.value.strip().lower() for f in bundle.facts] + [e.dst_entity.strip().lower() for e in bundle.edges]
        if spec.allowed_values:
            return [v.strip().lower() for v in spec.allowed_values if v.strip()]
        if spec.answer_type == "entity_target":
            all_src = {e.src_entity.strip().lower() for e in bundle.edges}
            all_dst = list(dict.fromkeys(e.dst_entity.strip().lower() for e in bundle.edges))
            terminals = [d for d in all_dst if d not in all_src] or all_dst
            vals = [
                f.value.strip().lower() for f in bundle.facts
                if f.entity.strip().lower() in terminals
                and (not spec.attribute or f.attribute.lower() == spec.attribute.lower())
            ]
            return vals if spec.attribute else (vals + terminals)
        return [
            f.value.strip().lower() for f in bundle.facts
            if (not spec.entity or f.entity.lower() == spec.entity.lower())
            and (not spec.attribute or f.attribute.lower() == spec.attribute.lower())
        ]

    def validate(self, answer: str, bundle: RetrievalBundle, spec: QuerySpec | None = None) -> tuple[bool, str]:
        if bundle.status != "OK":
            return False, bundle.status
        ans_clean = answer.strip().lower()
        if not ans_clean or CONTRA_RE.search(ans_clean):
            return False, "UNSUPPORTED_CLAIM"
        target_vals = self._target_values(bundle, spec)
        if not target_vals:
            return False, "UNSUPPORTED_CLAIM"

        tgt_decs = {d for tv in target_vals if (d := parse_decimal(tv)) is not None}
        ans_decs = {d for m in NUM_RE.findall(ans_clean) if (d := parse_decimal(m)) is not None}
        if ans_decs and not ans_decs.issubset(tgt_decs):
            return False, "UNSUPPORTED_CLAIM"

        if spec and spec.answer_type == "scalar" and spec.entity:
            other_ents = {f.entity.strip().lower() for f in bundle.facts if f.entity.lower() != spec.entity.lower()}
            if any(re.search(rf"(?<![A-Za-z0-9_]){re.escape(oe)}(?![A-Za-z0-9_])", ans_clean) for oe in other_ents):
                return False, "UNSUPPORTED_CLAIM"

        other_vals = [f.value.strip().lower() for f in bundle.facts if f.value.strip().lower() not in target_vals and parse_decimal(f.value) is None and len(f.value.strip()) >= 3]
        if any(re.search(rf"(?<![A-Za-z0-9_]){re.escape(ov)}(?![A-Za-z0-9_])", ans_clean) for ov in other_vals):
            return False, "UNSUPPORTED_CLAIM"

        grounded_words = set(LABEL_STOP)
        for tv in target_vals:
            grounded_words.update(WORD_RE.findall(NUM_RE.sub(" ", tv)))
        if spec:
            for part in (spec.entity, spec.attribute):
                if part:
                    grounded_words.update(WORD_RE.findall(part.lower()))
        for pe, pa in EAV_PAIR_RE.findall(ans_clean):
            if spec and spec.answer_type == "scalar":
                if (spec.entity and pe != spec.entity.lower()) or (spec.attribute and pa != spec.attribute.lower()):
                    return False, "UNSUPPORTED_CLAIM"
            elif spec and spec.attribute and pa != spec.attribute.lower():
                return False, "UNSUPPORTED_CLAIM"
        ans_words = set(WORD_RE.findall(NUM_RE.sub(" ", ans_clean)))
        if not ans_words.issubset(grounded_words):
            return False, "UNSUPPORTED_CLAIM"

        for tv in target_vals:
            tv_dec = parse_decimal(tv)
            if tv_dec is not None:
                if ans_decs == {tv_dec}:
                    return True, "OK"
            elif ans_clean == tv or re.search(rf"(?<![A-Za-z0-9_]){re.escape(tv)}(?![A-Za-z0-9_])", ans_clean):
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

    def observe(self, source_id: str, raw_text: str, timestamp: str, source_type: str | None = None, auto_consolidate: bool = True, origin_id: str | None = None):
        return self.observer.ingest_event(source_id, raw_text, timestamp, source_type=source_type, auto_consolidate=auto_consolidate, origin_id=origin_id)

    def update_fact(self, entity: str, attr: str, val: str, source_id: str, quote: str, valid_from: str, supersede: bool = True):
        return self.tgraph.record_with_conflict_check(entity, attr, val, source_id, quote, valid_from, confidence=1.0, supersede_existing=supersede)

    def link(self, src: str, relation: str, dst: str, source_id: str, valid_from: str):
        return self.tgraph.add_edge(src, relation, dst, source_id, valid_from)

    def format_compact_context(self, bundle: RetrievalBundle, include_timestamps: bool = True) -> str:
        day_counts: dict[tuple[str, str], list[str]] = {}
        intra_day: set[tuple[str, str]] = set()
        for f in bundle.facts:
            key = (f.entity, f.attribute)
            d_from = f.valid_from[:10]
            day_counts.setdefault(key, []).append(d_from)
            if f.valid_to and f.valid_to[:10] == d_from:
                intra_day.add(key)
        for key, days in day_counts.items():
            if len(days) > len(set(days)):
                intra_day.add(key)
        parts = []
        for f in bundle.facts:
            if include_timestamps:
                key = (f.entity, f.attribute)
                fmt = (lambda s: s[:16].replace("T", " ")) if key in intra_day else (lambda s: s[:10])
                t_rng = f"{fmt(f.valid_from)}..{fmt(f.valid_to)}" if f.valid_to else fmt(f.valid_from)
                parts.append(f"{f.entity}.{f.attribute} = {f.value} [{t_rng}]")
            else:
                parts.append(f"{f.entity}.{f.attribute} = {f.value}")
        parts.extend(f"{e.src_entity}->{e.dst_entity}({e.relation})" for e in bundle.edges)
        return "; ".join(parts)

    def query_with_reader(
        self, retrieval_query: str, question_text: str, reader_fn=None,
        as_of: str | None = None, spec: QuerySpec | None = None,
        direct_lookup: bool = False, use_graph: bool = True, use_validator: bool = True,
    ) -> MemoryResponse:
        eff_as_of = as_of or (spec.as_of if spec else None)
        bundle = (
            self.reconstructor.reconstruct_graph_context(retrieval_query, as_of=eff_as_of)
            if use_graph else self.reconstructor.retrieve_temporal_bm25(retrieval_query, as_of=eff_as_of)
        )
        compact = self.format_compact_context(bundle)
        if bundle.status != "OK":
            return MemoryResponse(bundle.status, compact, f"ABSTAIN ({bundle.status})", True, bundle.est_tokens, bundle)
        if direct_lookup or reader_fn is None:
            tvals = self.validator._target_values(bundle, spec)
            ans = tvals[0] if tvals else "ABSTAIN (UNSUPPORTED_CLAIM)"
            ok, st = self.validator.validate(ans, bundle, spec) if use_validator else (True, "OK")
            return MemoryResponse(st, compact, ans, ok, bundle.est_tokens, bundle)
        raw_ans = reader_fn(question_text, compact)
        if not use_validator:
            return MemoryResponse("OK", compact, raw_ans, True, bundle.est_tokens, bundle)
        ok, v_status = self.validator.validate(raw_ans, bundle, spec)
        final_ans = raw_ans if ok else f"ABSTAIN ({v_status}: ungrounded '{raw_ans[:40]}')"
        return MemoryResponse(v_status, compact, final_ans, ok, bundle.est_tokens, bundle)
