from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import re
from memory.atomic_memory import AtomicFact, AtomicMemoryStore
from memory.temporal_graph import TemporalMemoryGraph

SOURCE_POLICY = {
    "execution_log": 3, "verified_commit": 3,
    "audit_report": 2, "manual_note": 1, "unverified": 0,
}

class SourceAuthorityRegistry:
    def __init__(self, conn):
        self.conn = conn
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS source_registry (
            source_id TEXT PRIMARY KEY, source_type TEXT NOT NULL,
            authority_rank INTEGER NOT NULL, origin_id TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS registry_audit (
            audit_id TEXT PRIMARY KEY, source_id TEXT NOT NULL,
            old_type TEXT NOT NULL, attempted_type TEXT NOT NULL,
            action TEXT NOT NULL, timestamp TEXT NOT NULL
        );
        """)
        self.conn.commit()

    def register(self, source_id: str, source_type: str, origin_id: str | None = None) -> int:
        if source_type not in SOURCE_POLICY:
            raise ValueError(f"Unknown source_type: {source_type}")
        rank = SOURCE_POLICY[source_type]
        eff_origin = (origin_id or source_id).split("#")[0]
        row = self.conn.execute("SELECT source_type, authority_rank FROM source_registry WHERE source_id=?", (source_id,)).fetchone()
        if row is not None:
            if row["source_type"] != source_type:
                now = datetime.now(timezone.utc).isoformat()
                aid = "aud_" + hashlib.sha256(f"{source_id}|{row['source_type']}|{source_type}|{now}".encode()).hexdigest()[:12]
                self.conn.execute("INSERT INTO registry_audit VALUES (?,?,?,?,?,?)", (aid, source_id, row["source_type"], source_type, "BLOCKED_MUTATION", now))
                self.conn.commit()
                raise ValueError(f"Immutable source_id '{source_id}': cannot change '{row['source_type']}' to '{source_type}'")
            return int(row["authority_rank"])
        self.conn.execute("INSERT INTO source_registry VALUES (?,?,?,?)", (source_id, source_type, rank, eff_origin))
        self.conn.commit()
        return rank

    def get_rank(self, source_id: str) -> int:
        r = self.conn.execute("SELECT authority_rank FROM source_registry WHERE source_id=?", (source_id,)).fetchone()
        if r is not None:
            return int(r["authority_rank"])
        for pfx, st in (("commit:", "verified_commit"), ("exec_log:", "execution_log"), ("log:", "execution_log"), ("report:", "audit_report"), ("draft:", "manual_note")):
            if source_id.startswith(pfx):
                return SOURCE_POLICY[st]
        return SOURCE_POLICY["unverified"]

    def get_origin(self, source_id: str) -> str:
        r = self.conn.execute("SELECT origin_id FROM source_registry WHERE source_id=?", (source_id,)).fetchone()
        return r["origin_id"] if r is not None else source_id.split("#")[0]

class MemoryObserver:
    """Deterministic structured parser (Observer v1). Natural-language Observer v2 is planned for v1.11."""
    CLAIM_RE = re.compile(r"^\[(?P<etype>fact|interpretation|hypothesis)\]\s*(?P<entity>[A-Za-z0-9_.\-]+)\.(?P<attr>[A-Za-z0-9_.\-]+)\s*=\s*(?P<val>.+)$")

    def __init__(self, store: AtomicMemoryStore, tgraph: TemporalMemoryGraph):
        self.store, self.tgraph, self.conn = store, tgraph, store.conn
        self.registry = SourceAuthorityRegistry(self.conn)
        self.conn.execute("CREATE TABLE IF NOT EXISTS raw_events (event_id TEXT PRIMARY KEY, source_id TEXT NOT NULL, source_rank INTEGER NOT NULL, timestamp TEXT NOT NULL, raw_text TEXT NOT NULL)")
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
            ev = self.conn.execute("SELECT source_id FROM raw_events WHERE event_id=? OR source_id=? LIMIT 1", (curr, curr)).fetchone()
            curr = ev["source_id"] if (ev and ev["source_id"] != curr) else ""
        return False

    def ingest_event(self, source_id: str, raw_text: str, timestamp: str, source_type: str | None = None, auto_consolidate: bool = True, origin_id: str | None = None) -> list[AtomicFact]:
        rank = self.registry.register(source_id, source_type, origin_id=origin_id) if source_type else self.registry.get_rank(source_id)
        eid = "evt_" + hashlib.sha256(f"{source_id}|{timestamp}|{raw_text}".encode()).hexdigest()[:12]
        self.conn.execute("INSERT OR REPLACE INTO raw_events VALUES (?,?,?,?,?)", (eid, source_id, rank, timestamp, raw_text))
        self.conn.commit()
        extracted, touched, hyp_anc = [], set(), self._has_hypothesis_ancestor(source_id)
        for line in raw_text.splitlines():
            m = self.CLAIM_RE.match(line.strip())
            if not m:
                continue
            etype, ent, attr, val = m.group("etype"), m.group("entity"), m.group("attr"), m.group("val").strip()
            if hyp_anc:
                etype = "hypothesis"
            if etype == "fact":
                fact, _ = self.tgraph.record_with_conflict_check(ent, attr, val, source_id, line.strip(), timestamp, 1.0, False)
                touched.add((ent, attr))
            else:
                fact = self.store.record_claim(ent, attr, val, etype, source_id, line.strip(), timestamp, 0.70)
            extracted.append(fact)
        if auto_consolidate and touched:
            MemoryReflector(self.store, self.tgraph).consolidate(target_pairs=touched)
        return extracted

class MemoryReflector:
    def __init__(self, store: AtomicMemoryStore, tgraph: TemporalMemoryGraph):
        self.store, self.tgraph, self.conn = store, tgraph, store.conn
        self.registry = SourceAuthorityRegistry(self.conn)
        self.conn.execute("CREATE TABLE IF NOT EXISTS reflector_decisions (decision_id TEXT PRIMARY KEY, entity TEXT NOT NULL, attribute TEXT NOT NULL, outcome TEXT NOT NULL, winner_fact_id TEXT, winner_value TEXT, reason TEXT NOT NULL, timestamp TEXT NOT NULL)")
        self.conn.commit()

    def _root_origin(self, source_id: str) -> str:
        curr, seen = source_id, set()
        while curr and curr not in seen:
            seen.add(curr)
            sf = self.store.get_by_id(curr)
            if sf:
                curr = sf.source_id
                continue
            orig = self.registry.get_origin(curr)
            if orig != curr:
                curr = orig
                continue
            break
        return curr.split("#")[0]

    def consolidate(self, target_pairs: set[tuple[str, str]] | None = None) -> list[dict]:
        groups: dict[tuple[str, str], list[AtomicFact]] = {}
        for f in self.tgraph.get_contested():
            if target_pairs is None or (f.entity, f.attribute) in target_pairs:
                groups.setdefault((f.entity, f.attribute), []).append(f)
        now, decisions = datetime.now(timezone.utc).isoformat(), []
        for (ent, attr), items in groups.items():
            if len(items) < 2:
                continue
            ranked = sorted(items, key=lambda x: (self.registry.get_rank(x.source_id), x.confidence, x.valid_from), reverse=True)
            top_rk, sec_rk = self.registry.get_rank(ranked[0].source_id), self.registry.get_rank(ranked[1].source_id)
            indep = len({self._root_origin(x.source_id) for x in items}) >= 2
            if top_rk > sec_rk and indep:
                w = ranked[0]
                self.conn.execute("UPDATE atomic_facts SET status='active', valid_to=NULL WHERE fact_id=?", (w.fact_id,))
                for l in ranked[1:]:
                    self.conn.execute("UPDATE atomic_facts SET status='superseded', valid_to=? WHERE fact_id=?", (w.valid_from, l.fact_id))
                outcome, reason, w_id, w_val = "RESOLVED", f"higher_authority_rank ({top_rk} > {sec_rk})", w.fact_id, w.value
            else:
                outcome = "PRESERVED_CONTESTED"
                reason = "non_independent_origin" if not indep else f"equal_authority_rank ({top_rk} == {sec_rk})"
                w_id, w_val = None, None
            did = "dec_" + hashlib.sha256(f"{ent}|{attr}|{outcome}|{reason}|{now}".encode()).hexdigest()[:12]
            self.conn.execute("INSERT OR REPLACE INTO reflector_decisions VALUES (?,?,?,?,?,?,?,?)", (did, ent, attr, outcome, w_id, w_val, reason, now))
            decisions.append({"entity": ent, "attribute": attr, "outcome": outcome, "winner_val": w_val, "reason": reason})
        self.conn.commit()
        return decisions
