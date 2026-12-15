from dataclasses import dataclass
import math
import re
from memory.atomic_memory import AtomicFact, AtomicMemoryStore
from memory.temporal_graph import TemporalEdge, TemporalMemoryGraph

def _tokenize(text: str) -> list[str]:
    return re.findall(r"[\w.\-]+", text.lower())

@dataclass
class RetrievalBundle:
    mode: str                    # naive_bm25 | temporal_bm25 | graph_reconstruct
    status: str                  # OK | INSUFFICIENT_EVIDENCE | CONTESTED_CONFLICT
    facts: list[AtomicFact]
    edges: list[TemporalEdge]
    context_text: str
    est_tokens: int

class BM25Scorer:
    def __init__(self, docs: list[tuple[str, str, AtomicFact]], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1, self.b = k1, b
        self.doc_tokens = [_tokenize(txt) for _, txt, _ in docs]
        self.avgdl = (sum(len(t) for t in self.doc_tokens) / len(self.doc_tokens)) if self.doc_tokens else 1.0
        self.df: dict[str, int] = {}
        for toks in self.doc_tokens:
            for w in set(toks):
                self.df[w] = self.df.get(w, 0) + 1

    def search(self, query: str, top_k: int = 3) -> list[tuple[float, AtomicFact]]:
        q_toks = _tokenize(query)
        n_docs = len(self.docs)
        if not q_toks or n_docs == 0:
            return []
        scored = []
        for idx, (_, _, fact) in enumerate(self.docs):
            dtoks = self.doc_tokens[idx]
            dl = len(dtoks)
            freqs: dict[str, int] = {}
            for w in dtoks:
                freqs[w] = freqs.get(w, 0) + 1
            score = 0.0
            for qw in q_toks:
                if qw not in freqs:
                    continue
                idf = max(1.0, math.log((n_docs - self.df.get(qw, 0) + 0.5) / (self.df.get(qw, 0) + 0.5) + 1.0))
                tf = freqs[qw]
                score += idf * (tf * (self.k1 + 1.0)) / (tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl)))
            if score > 0.0:
                scored.append((score, fact))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:top_k]

class ContextReconstructor:
    def __init__(self, store: AtomicMemoryStore, tgraph: TemporalMemoryGraph):
        self.store = store
        self.tgraph = tgraph
        self.conn = store.conn

    def _all_facts(self) -> list[AtomicFact]:
        rows = self.conn.execute("SELECT * FROM atomic_facts ORDER BY valid_from ASC").fetchall()
        return [AtomicFact(**dict(r)) for r in rows]

    def _valid_facts(self, as_of: str | None = None) -> list[AtomicFact]:
        if as_of:
            rows = self.conn.execute(
                "SELECT * FROM atomic_facts WHERE epistemic_type='fact' AND status IN ('active','superseded','contested') "
                "AND valid_from <= ? AND (valid_to IS NULL OR valid_to > ?)",
                (as_of, as_of),
            ).fetchall()
            facts = [AtomicFact(**dict(r)) for r in rows]
            by_pair: dict[tuple[str, str], list[AtomicFact]] = {}
            for f in facts:
                by_pair.setdefault((f.entity, f.attribute), []).append(f)
            return [f for grp in by_pair.values() if not (len(grp) >= 2 and any(x.status == "contested" for x in grp)) for f in grp]
        rows = self.conn.execute(
            "SELECT * FROM atomic_facts WHERE epistemic_type='fact' AND status='active'"
        ).fetchall()
        return [AtomicFact(**dict(r)) for r in rows]

    def _pack(self, mode: str, status: str, facts: list[AtomicFact], edges: list[TemporalEdge]) -> RetrievalBundle:
        lines = [f"[{status}]"]
        for f in facts:
            lines.append(f"- {f.entity}.{f.attribute} = {f.value} (src={f.source_id}, valid_from={f.valid_from})")
        for e in edges:
            lines.append(f"- EDGE: {e.src_entity} --[{e.relation}]--> {e.dst_entity} (valid_from={e.valid_from})")
        txt = "\n".join(lines)
        return RetrievalBundle(mode, status, facts, edges, txt, len(_tokenize(txt)))

    def retrieve_naive_bm25(self, query: str, top_k: int = 3) -> RetrievalBundle:
        docs = [(f.fact_id, f"{f.entity} {f.attribute} {f.value} {f.evidence_quote}", f) for f in self._all_facts()]
        hits = [f for _, f in BM25Scorer(docs).search(query, top_k=top_k)]
        return self._pack("naive_bm25", "OK" if hits else "INSUFFICIENT_EVIDENCE", hits, [])

    def retrieve_temporal_bm25(self, query: str, as_of: str | None = None, top_k: int = 3, min_score: float = 0.6) -> RetrievalBundle:
        contested = self.tgraph.get_relevant_conflicts(as_of=as_of, query=query)
        if contested:
            return self._pack("temporal_bm25", "CONTESTED_CONFLICT", contested, [])
        docs = [(f.fact_id, f"{f.entity} {f.attribute} {f.value} {f.evidence_quote}", f) for f in self._valid_facts(as_of)]
        hits = [f for sc, f in BM25Scorer(docs).search(query, top_k=top_k) if sc >= min_score]
        return self._pack("temporal_bm25", "OK" if hits else "INSUFFICIENT_EVIDENCE", hits, [])

    def reconstruct_graph_context(self, query: str, as_of: str | None = None, top_k: int = 3, min_score: float = 0.6) -> RetrievalBundle:
        contested = self.tgraph.get_relevant_conflicts(as_of=as_of, query=query)
        if contested:
            return self._pack("graph_reconstruct", "CONTESTED_CONFLICT", contested, [])

        valid = self._valid_facts(as_of)
        docs = [(f.fact_id, f"{f.entity} {f.attribute} {f.value} {f.evidence_quote}", f) for f in valid]
        hits = [f for sc, f in BM25Scorer(docs).search(query, top_k=top_k) if sc >= min_score]
        if not hits:
            return self._pack("graph_reconstruct", "INSUFFICIENT_EVIDENCE", [], [])

        eff_time = as_of or "9999-12-31T23:59:59"
        seed_entities = list(dict.fromkeys([f.entity for f in hits]))
        edges, seen_e, fact_map = [], set(), {f.fact_id: f for f in hits}
        for ent in seed_entities:
            for path in self.tgraph.trace_causal_paths(ent, as_of=eff_time, max_depth=8):
                for e in path:
                    node_conf = self.tgraph.get_relevant_conflicts(entity=e.dst_entity, as_of=as_of)
                    if node_conf:
                        return self._pack("graph_reconstruct", "CONTESTED_CONFLICT", node_conf, edges)
                    if e.edge_id not in seen_e:
                        seen_e.add(e.edge_id)
                        edges.append(e)
                    for vf in valid:
                        if vf.entity == e.dst_entity and vf.fact_id not in fact_map:
                            fact_map[vf.fact_id] = vf
        return self._pack("graph_reconstruct", "OK", list(fact_map.values()), edges)
