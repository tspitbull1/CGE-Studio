from dataclasses import dataclass
from datetime import datetime, timezone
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

    def trace_causal_chain(self, start_entity: str, as_of: str, max_hops: int = 5) -> list[TemporalEdge]:
        chain, visited, curr = [], {start_entity}, start_entity
        for _ in range(max_hops):
            r = self.conn.execute(
                "SELECT * FROM temporal_edges WHERE src_entity=? AND status='active' "
                "AND valid_from <= ? AND (valid_to IS NULL OR valid_to > ?) ORDER BY valid_from ASC LIMIT 1",
                (curr, as_of, as_of),
            ).fetchone()
            if not r:
                break
            edge = TemporalEdge(**dict(r))
            chain.append(edge)
            if edge.dst_entity in visited:
                break
            visited.add(edge.dst_entity)
            curr = edge.dst_entity
        return chain

    def record_with_conflict_check(
        self, entity: str, attribute: str, value: str,
        source_id: str, evidence_quote: str, valid_from: str,
        confidence: float = 1.0, supersede_existing: bool = False,
    ) -> tuple[AtomicFact, list[AtomicFact]]:
        existing = self.store.query(entity, attribute, verified_only=True)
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
