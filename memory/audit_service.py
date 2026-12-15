from datetime import datetime
import hashlib
from pathlib import Path
from memory.autonomous_engine import AutonomousMemoryEngine, QuerySpec
from memory.observer_v2 import ObserverV2

class MemoryAuditService:
    """Read-only audit explorer + append-only event/validator tracer for NiceGUI (v1.13.0)."""
    def __init__(self, db_path: str = ":memory:"):
        self.db_path = db_path
        self.engine = AutonomousMemoryEngine(db_path)
        self.observer = ObserverV2(self.engine.store, self.engine.tgraph)
        self.conn = self.engine.store.conn
        self.conn.execute("""CREATE TABLE IF NOT EXISTS guard_audit (
            gid TEXT PRIMARY KEY, source_id TEXT, entity TEXT, attribute TEXT, value TEXT,
            quote TEXT, accepted INTEGER, reason TEXT, timestamp TEXT)""")
        self.conn.commit()

    def _rows(self, sql: str, params: tuple = ()) -> list[dict]:
        try:
            return [dict(r) for r in self.conn.execute(sql, params).fetchall()]
        except Exception:
            return []

    def list_atomic_facts(self, status: str = "ALL", entity_q: str = "") -> list[dict]:
        sql = "SELECT * FROM atomic_facts WHERE 1=1"
        params: list = []
        if status and status != "ALL":
            sql += " AND status = ?"
            params.append(status)
        if entity_q.strip():
            sql += " AND (LOWER(entity) LIKE ? OR LOWER(attribute) LIKE ?)"
            q = f"%{entity_q.strip().lower()}%"
            params.extend([q, q])
        sql += " ORDER BY valid_from DESC, created_at DESC"
        return self._rows(sql, tuple(params))

    def get_temporal_history(self, entity: str, attribute: str) -> list[dict]:
        return self._rows(
            "SELECT * FROM atomic_facts WHERE entity=? AND attribute=? ORDER BY valid_from ASC, created_at ASC",
            (entity, attribute),
        )

    def list_conflicts(self) -> list[dict]:
        return self._rows(
            "SELECT * FROM atomic_facts WHERE status='contested' ORDER BY entity, attribute, valid_from ASC"
        )

    def list_transitions(self) -> list[dict]:
        return self._rows("SELECT * FROM transition_audit ORDER BY timestamp DESC")

    def list_guard_audit(self) -> list[dict]:
        return self._rows("SELECT * FROM guard_audit ORDER BY timestamp DESC")

    def list_reflector_decisions(self) -> list[dict]:
        return self._rows("SELECT * FROM reflector_decisions ORDER BY rowid DESC")

    def trace_fact_provenance(self, fact_id: str) -> dict:
        rows = self._rows("SELECT * FROM atomic_facts WHERE fact_id=?", (fact_id,))
        if not rows:
            return {"ok": False, "error": "FACT_NOT_FOUND", "steps": []}
        f = rows[0]
        raw = self._rows("SELECT * FROM raw_events WHERE source_id=? ORDER BY timestamp DESC LIMIT 1", (f["source_id"],))
        grd = self._rows("SELECT * FROM guard_audit WHERE source_id=? AND entity=? AND attribute=? ORDER BY timestamp DESC LIMIT 1", (f["source_id"], f["entity"], f["attribute"]))
        trn = self._rows("SELECT * FROM transition_audit WHERE source_id=? AND entity=? AND attribute=? ORDER BY timestamp DESC LIMIT 1", (f["source_id"], f["entity"], f["attribute"]))
        ref = self._rows("SELECT * FROM reflector_decisions WHERE entity=? AND attribute=? ORDER BY rowid DESC LIMIT 3", (f["entity"], f["attribute"]))
        paths = self.engine.tgraph.trace_causal_paths(f["entity"], as_of="2099-12-31T23:59:59", max_depth=4)
        gaps = []
        if not raw:
            gaps.append("MISSING_RAW_SOURCE")
        if not f.get("evidence_quote"):
            gaps.append("MISSING_EVIDENCE_QUOTE")
        if not grd:
            gaps.append("NO_GUARD_AUDIT_RECORD")
        steps = [
            {"stage": "1. Raw Source", "status": "OK" if raw else "GAP", "detail": raw[0]["raw_text"] if raw else f"source_id={f['source_id']} не знайдено в raw_events"},
            {"stage": "2. Guard Audit", "status": "OK" if grd else "GAP", "detail": f"{grd[0]['reason']} (accepted={grd[0]['accepted']})" if grd else "Записано поза ObserverV2 або без guard_audit"},
            {"stage": "3. Atomic Fact", "status": f["status"].upper(), "detail": f"{f['entity']}.{f['attribute']} = {f['value']} [{f['epistemic_type']}, conf={f['confidence']}]"},
            {"stage": "4. Transition Audit", "status": trn[0]["outcome"] if trn else "ASSERT", "detail": f"prev={trn[0]['prev_actual']} -> {trn[0]['new_val']}" if trn else "Пряме твердження (assert)"},
            {"stage": "5. Reflector", "status": f"{len(ref)} rec" if ref else "NONE", "detail": str(ref[0])[:120] if ref else "Конфліктів не зафіксовано"},
            {"stage": "6. Temporal Graph", "status": f"{len(paths)} paths", "detail": f"valid_from={f['valid_from']}, valid_to={f['valid_to']}"},
        ]
        return {"ok": len(gaps) == 0, "gaps": gaps, "fact": f, "steps": steps}

    def ingest_event(self, source_id: str, source_type: str, raw_text: str, timestamp: str | None = None, origin_id: str | None = None) -> dict:
        ts = timestamp or datetime.now().isoformat(timespec="seconds")
        claims = self.observer.extractor.extract(raw_text, source_id)
        for c in claims:
            ok, reason = self.observer.guard.check(c, raw_text, source_id)
            gid = "gd_" + hashlib.sha256(f"{source_id}|{c.entity}|{c.attribute}|{c.value}|{ts}".encode()).hexdigest()[:12]
            self.conn.execute("INSERT OR REPLACE INTO guard_audit VALUES (?,?,?,?,?,?,?,?,?)", (gid, source_id, c.entity, c.attribute, c.value, c.evidence_quote, int(ok), reason, ts))
        self.conn.commit()
        stored, rejected = self.observer.ingest_claims(source_id, raw_text, claims, ts, source_type=source_type, origin_id=origin_id)
        return {"extracted": len(claims), "stored": [f.fact_id for f in stored], "rejected": rejected, "timestamp": ts}

    def run_validator_audit(self, retrieval_query: str, entity: str, attribute: str, reader_output: str, as_of: str | None = None) -> dict:
        as_of_clean = as_of.strip() if as_of and as_of.strip() else None
        spec = QuerySpec(entity.strip() or None, attribute.strip() or None, as_of_clean, "scalar")
        bundle = self.engine.reconstructor.reconstruct_graph_context(retrieval_query, as_of=as_of_clean)
        ctx = self.engine.format_compact_context(bundle, include_timestamps=True)
        if bundle.status != "OK":
            return {"bundle_status": bundle.status, "context": ctx, "validated": False, "validator_status": bundle.status, "final_answer": f"ABSTAIN ({bundle.status})"}
        ok, vst = self.engine.validator.validate(reader_output, bundle, spec)
        return {"bundle_status": bundle.status, "context": ctx, "validated": ok, "validator_status": vst, "final_answer": reader_output if ok else f"ABSTAIN ({vst})"}

    def seed_demo_data(self):
        if self.list_atomic_facts():
            return
        self.ingest_event("log:demo_1", "execution_log", "Поріг CGE_Optimizer становить 0.25.", "2026-12-15T10:00:00")
        self.ingest_event("log:demo_2", "execution_log", "Ми змінили поріг CGE_Optimizer з 0.25 на 0.30.", "2026-12-15T12:00:00")
        self.ingest_event("log:demo_3", "execution_log", "Ми змінили поріг CGE_Optimizer з 0.25 на 0.28.", "2026-12-15T11:00:00")
        self.ingest_event("report:conf_a", "audit_report", "Розмір батчу MorbLM становить 32.", "2026-12-15T13:00:00")
        self.ingest_event("report:conf_b", "audit_report", "Розмір батчу MorbLM становить 64.", "2026-12-15T13:05:00")
        self.ingest_event("note:hyp_1", "manual_note", "Мабуть, поріг CGE_Optimizer змінили з 0.30 на 0.45.", "2026-12-15T14:00:00")
