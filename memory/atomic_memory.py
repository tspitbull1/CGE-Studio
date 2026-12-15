from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import sqlite3
from pathlib import Path

VALID_EPISTEMIC = ("fact", "interpretation", "hypothesis")
VALID_STATUS = ("active", "superseded", "contested", "retracted")

@dataclass
class AtomicFact:
    fact_id: str
    entity: str
    attribute: str
    value: str
    epistemic_type: str      # fact | interpretation | hypothesis
    source_id: str
    evidence_quote: str
    valid_from: str
    valid_to: str | None
    confidence: float
    status: str              # active | superseded | contested | retracted
    created_at: str

class AtomicMemoryStore:
    def __init__(self, db_path: str | Path = ":memory:"):
        self.conn = sqlite3.connect(str(db_path))
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self):
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS atomic_facts (
            fact_id TEXT PRIMARY KEY,
            entity TEXT NOT NULL,
            attribute TEXT NOT NULL,
            value TEXT NOT NULL,
            epistemic_type TEXT NOT NULL,
            source_id TEXT NOT NULL,
            evidence_quote TEXT NOT NULL,
            valid_from TEXT NOT NULL,
            valid_to TEXT,
            confidence REAL NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_entity_attr ON atomic_facts(entity, attribute);
        """)
        self.conn.commit()

    def record_claim(
        self, entity: str, attribute: str, value: str,
        epistemic_type: str, source_id: str, evidence_quote: str,
        valid_from: str, confidence: float = 1.0, supersede_existing: bool = False,
    ) -> AtomicFact:
        if epistemic_type not in VALID_EPISTEMIC:
            raise ValueError(f"Invalid epistemic_type: {epistemic_type}")
        if not source_id.strip() or not evidence_quote.strip():
            raise ValueError("Provenance required: source_id and evidence_quote cannot be empty")
        if epistemic_type == "hypothesis" and confidence > 0.75:
            confidence = 0.75

        now = datetime.now(timezone.utc).isoformat()
        raw_key = f"{entity}|{attribute}|{value}|{epistemic_type}|{source_id}|{valid_from}"
        fid = "mem_" + hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:12]

        if supersede_existing and epistemic_type == "fact":
            self.conn.execute(
                "UPDATE atomic_facts SET status='superseded', valid_to=? "
                "WHERE entity=? AND attribute=? AND status='active' AND epistemic_type='fact'",
                (valid_from, entity, attribute),
            )

        self.conn.execute(
            "INSERT OR REPLACE INTO atomic_facts VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (fid, entity, attribute, value, epistemic_type, source_id, evidence_quote,
             valid_from, None, float(confidence), "active", now),
        )
        self.conn.commit()
        return self.get_by_id(fid)

    def get_by_id(self, fact_id: str) -> AtomicFact | None:
        r = self.conn.execute("SELECT * FROM atomic_facts WHERE fact_id=?", (fact_id,)).fetchone()
        return AtomicFact(**dict(r)) if r else None

    def query(
        self, entity: str, attribute: str | None = None,
        as_of: str | None = None, verified_only: bool = True, include_contested: bool = False,
    ) -> list[AtomicFact]:
        sql = "SELECT * FROM atomic_facts WHERE entity=?"
        params: list = [entity]
        if attribute:
            sql += " AND attribute=?"
            params.append(attribute)
        if verified_only:
            sql += " AND epistemic_type='fact'"
        if as_of:
            sql += " AND status IN ('active','superseded','contested') AND valid_from <= ? AND (valid_to IS NULL OR valid_to > ?)"
            params.extend([as_of, as_of])
            sql += " ORDER BY valid_from ASC, created_at ASC"
            rows = [AtomicFact(**dict(r)) for r in self.conn.execute(sql, params).fetchall()]
            if not include_contested and len(rows) >= 2 and any(f.status == "contested" for f in rows):
                return []
            return rows
        allowed = "('active','contested')" if include_contested else "('active')"
        sql += f" AND status IN {allowed} ORDER BY valid_from ASC, created_at ASC"
        return [AtomicFact(**dict(r)) for r in self.conn.execute(sql, params).fetchall()]

    def get_audit_history(self, entity: str, attribute: str | None = None) -> list[AtomicFact]:
        sql = "SELECT * FROM atomic_facts WHERE entity=?"
        params: list = [entity]
        if attribute:
            sql += " AND attribute=?"
            params.append(attribute)
        sql += " ORDER BY valid_from ASC, created_at ASC"
        return [AtomicFact(**dict(r)) for r in self.conn.execute(sql, params).fetchall()]
