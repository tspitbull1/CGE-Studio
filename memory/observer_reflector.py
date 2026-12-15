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
    """Deterministic structured parser (Observer v1). Free-text LLM extraction is planned for Observer v2."""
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

    def _has_hypothesis_ancestor(self, source_id: str, max_hops: int = 8) -> bool:
        curr, visited = source_id, set()
        for _ in range(max_hops):
            if not curr or curr in visited:
                break
            visited.add(curr)
            sf = self.store.get_by_id(curr)
            if sf is not None:
                if sf.epistemic_type == "hypothesis":
                    return True
                curr = sf.source_id
                continue
            ev = self.conn.execute(
                "SELECT source_id FROM raw_events WHERE event_id=? OR source_id=? LIMIT 1", (curr, curr)
            ).fetchone()
            if ev and ev["source_id"] != curr:
                curr = ev["source_id"]
            else:
                break
        return False

    def ingest_event(self, source_id: str, raw_text: str, timestamp: str, source_rank: int = 2, auto_consolidate: bool = True) -> list[AtomicFact]:
        eid = "evt_" + hashlib.sha256(f"{source_id}|{timestamp}|{raw_text}".encode()).hexdigest()[:12]
        self.conn.execute(
            "INSERT OR REPLACE INTO raw_events VALUES (?,?,?,?,?)",
            (eid, source_id, int(source_rank), timestamp, raw_text),
        )
        self.conn.commit()

        extracted, touched_pairs = [], set()
        hyp_ancestor = self._has_hypothesis_ancestor(source_id)
        for line in raw_text.splitlines():
            m = self.CLAIM_RE.match(line.strip())
            if not m:
                continue
            etype, ent, attr, val = m.group("etype"), m.group("entity"), m.group("attr"), m.group("val").strip()
            if hyp_ancestor:
                etype = "hypothesis"
            if etype == "fact":
                fact, _ = self.tgraph.record_with_conflict_check(
                    ent, attr, val, source_id, line.strip(), timestamp, confidence=1.0, supersede_existing=False
                )
                touched_pairs.add((ent, attr))
            else:
                fact = self.store.record_claim(
                    ent, attr, val, etype, source_id, line.strip(), timestamp, confidence=0.70
                )
            extracted.append(fact)
        if auto_consolidate and touched_pairs:
            MemoryReflector(self.store, self.tgraph).consolidate(target_pairs=touched_pairs)
        return extracted

class MemoryReflector:
    def __init__(self, store: AtomicMemoryStore, tgraph: TemporalMemoryGraph):
        self.store = store
        self.tgraph = tgraph
        self.conn = store.conn
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS reflector_decisions (
            decision_id TEXT PRIMARY KEY,
            entity TEXT NOT NULL,
            attribute TEXT NOT NULL,
            outcome TEXT NOT NULL,
            winner_fact_id TEXT,
            winner_value TEXT,
            reason TEXT NOT NULL,
            timestamp TEXT NOT NULL
        );
        """)
        self.conn.commit()

    def _source_rank(self, source_id: str) -> int:
        r = self.conn.execute(
            "SELECT MAX(source_rank) AS rk FROM raw_events WHERE source_id=?", (source_id,)
        ).fetchone()
        return int(r["rk"]) if (r and r["rk"] is not None) else 1

    def consolidate(self, target_pairs: set[tuple[str, str]] | None = None) -> list[dict]:
        contested = self.tgraph.get_contested()
        groups: dict[tuple[str, str], list[AtomicFact]] = {}
        for f in contested:
            if target_pairs is None or (f.entity, f.attribute) in target_pairs:
                groups.setdefault((f.entity, f.attribute), []).append(f)

        now = datetime.now(timezone.utc).isoformat()
        decisions = []
        for (ent, attr), items in groups.items():
            if len(items) < 2:
                continue
            ranked = sorted(
                items,
                key=lambda x: (self._source_rank(x.source_id), x.confidence, x.valid_from),
                reverse=True,
            )
            top_rk = self._source_rank(ranked[0].source_id)
            sec_rk = self._source_rank(ranked[1].source_id)

            if top_rk > sec_rk:
                winner = ranked[0]
                self.conn.execute(
                    "UPDATE atomic_facts SET status='active', valid_to=NULL WHERE fact_id=?", (winner.fact_id,)
                )
                for loser in ranked[1:]:
                    self.conn.execute(
                        "UPDATE atomic_facts SET status='superseded', valid_to=? WHERE fact_id=?",
                        (winner.valid_from, loser.fact_id),
                    )
                reason = f"higher_source_rank ({top_rk} > {sec_rk})"
                outcome = "RESOLVED"
                w_id, w_val = winner.fact_id, winner.value
            else:
                reason = f"equal_source_rank_preserved_uncertainty ({top_rk} == {sec_rk})"
                outcome = "PRESERVED_CONTESTED"
                w_id, w_val = None, None

            did = "dec_" + hashlib.sha256(f"{ent}|{attr}|{outcome}|{reason}|{now}".encode()).hexdigest()[:12]
            self.conn.execute(
                "INSERT OR REPLACE INTO reflector_decisions VALUES (?,?,?,?,?,?,?,?)",
                (did, ent, attr, outcome, w_id, w_val, reason, now),
            )
            decisions.append({
                "entity": ent, "attribute": attr, "outcome": outcome,
                "winner_val": w_val, "reason": reason,
            })
        self.conn.commit()
        return decisions
