from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import re
from memory.atomic_memory import AtomicFact, AtomicMemoryStore
from memory.temporal_graph import TemporalMemoryGraph

@dataclass
class RawEvent:
    event_id: str
    source_id: str
    source_rank: int       # 3=execution_log, 2=verified_report, 1=draft_note
    timestamp: str
    raw_text: str

class MemoryObserver:
    CLAIM_RE = re.compile(
        r"^\[(?P<etype>fact|interpretation|hypothesis)\]\s*"
        r"(?P<entity>[A-Za-z0-9_.\-]+)\.(?P<attr>[A-Za-z0-9_.\-]+)\s*=\s*(?P<val>.+)$"
    )

    def __init__(self, store: AtomicMemoryStore, tgraph: TemporalMemoryGraph):
        self.store = store
        self.tgraph = tgraph
        self.conn = store.conn
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS raw_events (
            event_id TEXT PRIMARY KEY,
            source_id TEXT NOT NULL,
            source_rank INTEGER NOT NULL,
            timestamp TEXT NOT NULL,
            raw_text TEXT NOT NULL
        );
        """)
        self.conn.commit()

    def ingest_event(self, source_id: str, raw_text: str, timestamp: str, source_rank: int = 2) -> list[AtomicFact]:
        eid = "evt_" + hashlib.sha256(f"{source_id}|{timestamp}|{raw_text}".encode()).hexdigest()[:12]
        self.conn.execute(
            "INSERT OR REPLACE INTO raw_events VALUES (?,?,?,?,?)",
            (eid, source_id, int(source_rank), timestamp, raw_text),
        )
        self.conn.commit()

        extracted = []
        for line in raw_text.splitlines():
            m = self.CLAIM_RE.match(line.strip())
            if not m:
                continue
            etype, ent, attr, val = m.group("etype"), m.group("entity"), m.group("attr"), m.group("val").strip()
            # Захист від самопідтвердження: якщо джерело вказує на гіпотезу, статус лишається hypothesis
            src_fact = self.store.get_by_id(source_id)
            if src_fact and src_fact.epistemic_type == "hypothesis":
                etype = "hypothesis"
            if etype == "fact":
                fact, _ = self.tgraph.record_with_conflict_check(
                    ent, attr, val, source_id, line.strip(), timestamp, confidence=1.0, supersede_existing=False
                )
            else:
                fact = self.store.record_claim(
                    ent, attr, val, etype, source_id, line.strip(), timestamp, confidence=0.70
                )
            extracted.append(fact)
        return extracted

class MemoryReflector:
    def __init__(self, store: AtomicMemoryStore, tgraph: TemporalMemoryGraph):
        self.store = store
        self.tgraph = tgraph
        self.conn = store.conn

    def _source_rank(self, source_id: str) -> int:
        r = self.conn.execute(
            "SELECT MAX(source_rank) AS rk FROM raw_events WHERE source_id=?", (source_id,)
        ).fetchone()
        return int(r["rk"]) if (r and r["rk"] is not None) else 1

    def consolidate(self) -> list[dict]:
        contested = self.tgraph.get_contested()
        groups: dict[tuple[str, str], list[AtomicFact]] = {}
        for f in contested:
            groups.setdefault((f.entity, f.attribute), []).append(f)

        resolutions = []
        for (ent, attr), items in groups.items():
            ranked = sorted(
                items,
                key=lambda x: (self._source_rank(x.source_id), x.valid_from, x.confidence),
                reverse=True,
            )
            winner = ranked[0]
            self.conn.execute(
                "UPDATE atomic_facts SET status='active', valid_to=NULL WHERE fact_id=?",
                (winner.fact_id,),
            )
            for loser in ranked[1:]:
                self.conn.execute(
                    "UPDATE atomic_facts SET status='superseded', valid_to=? WHERE fact_id=?",
                    (winner.valid_from, loser.fact_id),
                )
            resolutions.append({
                "entity": ent,
                "attribute": attr,
                "winner_val": winner.value,
                "winner_src": winner.source_id,
                "superseded_count": len(ranked) - 1,
            })
        self.conn.commit()
        return resolutions
