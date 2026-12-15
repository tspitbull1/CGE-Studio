from collections import deque
from dataclasses import dataclass
import hashlib
from memory.atomic_memory import AtomicFact, AtomicMemoryStore

@dataclass
class TemporalEdge:
    edge_id: str
    src_entity: str
    relation: str
    dst_entity: str
    source_id: str
    valid_from: str
    valid_to: str | None
    status: str

class TemporalMemoryGraph:
    def __init__(self, store: AtomicMemoryStore):
        self.store = store
        self.conn = store.conn
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS temporal_edges (
            edge_id TEXT PRIMARY KEY,
            src_entity TEXT NOT NULL,
            relation TEXT NOT NULL,
            dst_entity TEXT NOT NULL,
            source_id TEXT NOT NULL,
            valid_from TEXT NOT NULL,
            valid_to TEXT,
            status TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_edge_src ON temporal_edges(src_entity);
        """)
        self.conn.commit()

    def add_edge(self, src: str, relation: str, dst: str, source_id: str, valid_from: str) -> TemporalEdge:
        if not source_id.strip():
            raise ValueError("Edge requires non-empty source_id")
        eid = "edge_" + hashlib.sha256(f"{src}|{relation}|{dst}|{valid_from}".encode()).hexdigest()[:12]
        self.conn.execute(
            "INSERT OR REPLACE INTO temporal_edges VALUES (?,?,?,?,?,?,?,?)",
            (eid, src, relation, dst, source_id, valid_from, None, "active"),
        )
        self.conn.commit()
        r = self.conn.execute("SELECT * FROM temporal_edges WHERE edge_id=?", (eid,)).fetchone()
        return TemporalEdge(**dict(r))

    def trace_causal_paths(self, start_entity: str, as_of: str, max_depth: int = 4, max_paths: int = 16) -> list[list[TemporalEdge]]:
        paths: list[list[TemporalEdge]] = []
        queue = deque([(start_entity, [], {start_entity})])
        while queue and len(paths) < max_paths:
            curr, path, visited = queue.popleft()
            if len(path) >= max_depth:
                if path:
                    paths.append(path)
                continue
            rows = self.conn.execute(
                "SELECT * FROM temporal_edges WHERE src_entity=? AND status='active' "
                "AND valid_from <= ? AND (valid_to IS NULL OR valid_to > ?) ORDER BY valid_from ASC",
                (curr, as_of, as_of),
            ).fetchall()
            next_edges = [TemporalEdge(**dict(r)) for r in rows if r["dst_entity"] not in visited]
            if not next_edges:
                if path:
                    paths.append(path)
                continue
            for edge in next_edges:
                queue.append((edge.dst_entity, path + [edge], visited | {edge.dst_entity}))
        return paths

    def trace_causal_chain(self, start_entity: str, as_of: str, max_hops: int = 5) -> list[TemporalEdge]:
        paths = self.trace_causal_paths(start_entity, as_of=as_of, max_depth=max_hops)
        return paths[0] if paths else []

    def record_with_conflict_check(
        self, entity: str, attribute: str, value: str,
        source_id: str, evidence_quote: str, valid_from: str,
        confidence: float = 1.0, supersede_existing: bool = False,
    ) -> tuple[AtomicFact, list[AtomicFact]]:
        existing = self.store.query(entity, attribute, verified_only=True, include_contested=True)
        conflicts = [f for f in existing if f.value != value]

        if conflicts and not supersede_existing:
            new_fact = self.store.record_claim(
                entity, attribute, value, "fact", source_id, evidence_quote,
                valid_from, confidence, supersede_existing=False,
            )
            ids = [f.fact_id for f in conflicts] + [new_fact.fact_id]
            qmarks = ",".join("?" for _ in ids)
            self.conn.execute(f"UPDATE atomic_facts SET status='contested' WHERE fact_id IN ({qmarks})", ids)
            self.conn.commit()
            return self.store.get_by_id(new_fact.fact_id), [self.store.get_by_id(x.fact_id) for x in conflicts]

        new_fact = self.store.record_claim(
            entity, attribute, value, "fact", source_id, evidence_quote,
            valid_from, confidence, supersede_existing=supersede_existing,
        )
        return new_fact, []

    def get_relevant_conflicts(
        self, entity: str | None = None, attribute: str | None = None,
        as_of: str | None = None, query: str | None = None,
    ) -> list[AtomicFact]:
        rows = self.get_contested()
        q_low = (query or "").lower()
        q_toks = set(q_low.replace(".", " ").split())
        filtered: list[AtomicFact] = []
        for f in rows:
            if entity and f.entity.lower() != entity.lower():
                continue
            if attribute and f.attribute.lower() != attribute.lower():
                continue
            if query and not (
                f.entity.lower() in q_toks or f.attribute.lower() in q_toks or f.entity.lower() in q_low
            ):
                continue
            if as_of is None and f.valid_to is not None:
                continue
            if as_of and not (f.valid_from <= as_of and (f.valid_to is None or f.valid_to > as_of)):
                continue
            filtered.append(f)
        if as_of:
            by_pair: dict[tuple[str, str], list[AtomicFact]] = {}
            for f in filtered:
                by_pair.setdefault((f.entity, f.attribute), []).append(f)
            return [f for grp in by_pair.values() if len(grp) >= 2 for f in grp]
        return filtered

    def get_contested(self) -> list[AtomicFact]:
        rows = self.conn.execute(
            "SELECT * FROM atomic_facts WHERE status='contested' ORDER BY valid_from ASC"
        ).fetchall()
        return [AtomicFact(**dict(r)) for r in rows]

    def retract_and_restore(self, bad_fact_id: str, retracted_at: str) -> AtomicFact | None:
        bad = self.store.get_by_id(bad_fact_id)
        if bad is None:
            return None
        self.conn.execute(
            "UPDATE atomic_facts SET status='retracted', valid_to=? WHERE fact_id=?",
            (retracted_at, bad_fact_id),
        )
        prev = self.conn.execute(
            "SELECT * FROM atomic_facts WHERE entity=? AND attribute=? AND status='superseded' "
            "AND valid_to=? ORDER BY created_at DESC LIMIT 1",
            (bad.entity, bad.attribute, bad.valid_from),
        ).fetchone()
        restored = None
        if prev:
            self.conn.execute(
                "UPDATE atomic_facts SET status='active', valid_to=NULL WHERE fact_id=?",
                (prev["fact_id"],),
            )
            restored = self.store.get_by_id(prev["fact_id"])
        self.conn.commit()
        return restored
