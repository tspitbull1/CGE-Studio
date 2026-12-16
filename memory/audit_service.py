from datetime import datetime
import sqlite3
import hashlib
from memory.autonomous_engine import AutonomousMemoryEngine, QuerySpec
from memory.observer_v2 import ObserverV2
from memory.retrieval_engine import RetrievalBundle

class MemoryAuditService:
    """Audit explorer + atomic append-only event/validator tracer (v1.13.2)."""
    def __init__(self, db_path: str = ":memory:"):
        self.db_path = db_path
        self.engine = AutonomousMemoryEngine(db_path)
        self.observer = ObserverV2(self.engine.store, self.engine.tgraph)
        self.conn = self.engine.store.conn
        self.conn.execute("""CREATE TABLE IF NOT EXISTS guard_audit (
            gid TEXT PRIMARY KEY, event_id TEXT, claim_id TEXT, source_id TEXT,
            entity TEXT, attribute TEXT, value TEXT, quote TEXT,
            accepted INTEGER, reason TEXT, timestamp TEXT)""")
        self._ensure_cols("guard_audit", [("event_id", "TEXT"), ("claim_id", "TEXT")])
        self._ensure_cols("transition_audit", [("event_id", "TEXT"), ("claim_id", "TEXT")])
        self.conn.commit()

    def _ensure_cols(self, table: str, cols: list[tuple[str, str]]):
        existing = {r["name"] for r in self.conn.execute(f"PRAGMA table_info({table})").fetchall()}
        for col, ctype in cols:
            if col not in existing:
                self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ctype}")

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
        return self._rows("SELECT * FROM atomic_facts WHERE status='contested' ORDER BY entity, attribute, valid_from ASC")

    def list_transitions(self) -> list[dict]:
        return self._rows("SELECT * FROM transition_audit ORDER BY timestamp DESC")

    def list_guard_audit(self) -> list[dict]:
        return self._rows("SELECT * FROM guard_audit ORDER BY timestamp DESC")

    def list_reflector_decisions(self) -> list[dict]:
        return self._rows("SELECT * FROM reflector_decisions ORDER BY rowid DESC")

    def trace_fact_provenance(self, fact_id: str) -> dict:
        rows = self._rows("SELECT * FROM atomic_facts WHERE fact_id=?", (fact_id,))
        if not rows:
            return {"ok": False, "error": "FACT_NOT_FOUND", "steps": [], "gaps": ["FACT_NOT_FOUND"]}
        f = rows[0]
        raw = self._rows("SELECT * FROM raw_events WHERE source_id=? AND timestamp=? ORDER BY rowid DESC LIMIT 1", (f["source_id"], f["valid_from"]))
        exact_evt = raw[0]["event_id"] if raw else None
        claim_id = "clm_" + hashlib.sha256(f"{exact_evt}|{f['entity']}|{f['attribute']}|{f['value']}".encode()).hexdigest()[:12] if exact_evt else None
        grd = self._rows("SELECT * FROM guard_audit WHERE claim_id=? AND source_id=? AND entity=? AND attribute=? AND value=? AND timestamp=? ORDER BY rowid DESC LIMIT 1", (claim_id, f["source_id"], f["entity"], f["attribute"], f["value"], f["valid_from"])) if claim_id else []
        trn = self._rows("SELECT * FROM transition_audit WHERE claim_id=? AND source_id=? AND entity=? AND attribute=? AND new_val=? AND timestamp=? ORDER BY rowid DESC LIMIT 1", (claim_id, f["source_id"], f["entity"], f["attribute"], f["value"], f["valid_from"])) if claim_id else []
        ref = self._rows("SELECT * FROM reflector_decisions WHERE entity=? AND attribute=? ORDER BY rowid DESC LIMIT 2", (f["entity"], f["attribute"]))
        paths = self.engine.tgraph.trace_causal_paths(f["entity"], as_of="2099-12-31T23:59:59", max_depth=4)
        gaps = []
        if not raw:
            gaps.append("MISSING_EXACT_RAW_SOURCE")
        if not f.get("evidence_quote"):
            gaps.append("MISSING_EVIDENCE_QUOTE")
        if not grd:
            gaps.append("MISSING_EXACT_GUARD_AUDIT")
        steps = [
            {"stage": "1. Raw Source", "status": "OK" if raw else "GAP", "detail": f"[{exact_evt}] {raw[0]['raw_text']}" if raw else f"Немає точної події для source_id={f['source_id']} та ts={f['valid_from']}"},
            {"stage": "2. Guard Audit", "status": "OK" if grd else "GAP", "detail": f"[{claim_id}] {grd[0]['reason']} (acc={grd[0]['accepted']})" if grd else "Немає точного guard_audit за claim_id/ts/value"},
            {"stage": "3. Atomic Fact", "status": f["status"].upper(), "detail": f"[{f['fact_id']}] {f['entity']}.{f['attribute']} = {f['value']} [{f['epistemic_type']}]"},
            {"stage": "4. Transition Audit", "status": trn[0]["outcome"] if trn else "ASSERT", "detail": f"[{claim_id}] prev={trn[0]['prev_actual']} -> {trn[0]['new_val']}" if trn else "Пряме твердження або відсутній точний transition_audit"},
            {"stage": "5. Reflector", "status": f"{len(ref)} rec" if ref else "NONE", "detail": str(ref[0])[:110] if ref else "Конфліктів не зафіксовано"},
            {"stage": "6. Temporal Graph", "status": f"{len(paths)} paths", "detail": f"valid_from={f['valid_from']}, valid_to={f['valid_to']}"},
        ]
        return {"ok": len(gaps) == 0, "gaps": gaps, "fact_id": f["fact_id"], "claim_id": claim_id, "steps": steps}

    def ingest_event(self, source_id: str, source_type: str, raw_text: str, timestamp: str | None = None, origin_id: str | None = None, fail_after_guard: bool = False, fail_after_ingest: bool = False) -> dict:
        ts = timestamp or datetime.now().isoformat(timespec="seconds")
        claims = self.observer.extractor.extract(raw_text, source_id)
        evt_id = "evt_" + hashlib.sha256(f"{source_id}|{ts}|{raw_text}".encode()).hexdigest()[:12]
        snap_conn = sqlite3.connect(":memory:")
        self.conn.backup(snap_conn)
        try:
            for c in claims:
                ok, reason = self.observer.guard.check(c, raw_text, source_id)
                clm_id = "clm_" + hashlib.sha256(f"{evt_id}|{c.entity}|{c.attribute}|{c.value}".encode()).hexdigest()[:12]
                gid = "gd_" + hashlib.sha256(f"{clm_id}|{ts}".encode()).hexdigest()[:12]
                self.conn.execute("INSERT OR REPLACE INTO guard_audit VALUES (?,?,?,?,?,?,?,?,?,?,?)", (gid, evt_id, clm_id, source_id, c.entity, c.attribute, c.value, c.evidence_quote, int(ok), reason, ts))
            if fail_after_guard:
                raise RuntimeError("Simulated failure after guard_audit write")
            stored, rejected = self.observer.ingest_claims(source_id, raw_text, claims, ts, source_type=source_type, auto_consolidate=False, origin_id=origin_id)
            if fail_after_ingest:
                raise RuntimeError("Simulated failure after ingest_claims")
            for c in claims:
                if c.operation == "update":
                    clm_id = "clm_" + hashlib.sha256(f"{evt_id}|{c.entity}|{c.attribute}|{c.value}".encode()).hexdigest()[:12]
                    self.observer._log_trans(c.entity, c.attribute, c.previous_value, None, c.value, "AUDIT_INGEST_UPDATE", source_id, ts, event_id=evt_id, claim_id=clm_id)
            touched = {(f.entity, f.attribute) for f in stored if f.epistemic_type == "fact"}
            if touched:
                from memory.observer_reflector import MemoryReflector
                MemoryReflector(self.engine.store, self.engine.tgraph).consolidate(target_pairs=touched)
            self.conn.commit()
            return {"ok": True, "event_id": evt_id, "extracted": len(claims), "stored": [f.fact_id for f in stored], "rejected": rejected, "timestamp": ts}
        except Exception as exc:
            try:
                self.conn.rollback()
            except Exception:
                pass
            tables = [r[0] for r in snap_conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()]
            self.conn.execute("PRAGMA foreign_keys = OFF")
            for tbl in tables:
                self.conn.execute(f"DELETE FROM {tbl}")
                cols = [c[1] for c in snap_conn.execute(f"PRAGMA table_info({tbl})").fetchall()]
                if not cols:
                    continue
                col_list = ", ".join(cols)
                placeholders = ", ".join(["?"] * len(cols))
                rows = snap_conn.execute(f"SELECT {col_list} FROM {tbl}").fetchall()
                if rows:
                    self.conn.executemany(f"INSERT INTO {tbl} ({col_list}) VALUES ({placeholders})", rows)
            try:
                self.conn.commit()
            except Exception:
                pass
            return {"ok": False, "event_id": evt_id, "error": str(exc), "extracted": len(claims), "stored": [], "rejected": 0, "timestamp": ts}
        finally:
            snap_conn.close()

    def run_validator_audit(self, retrieval_query: str, entity: str, attribute: str, reader_output: str, as_of: str | None = None) -> dict:
        as_of_clean = as_of.strip() if as_of and as_of.strip() else None
        spec = QuerySpec(entity.strip() or None, attribute.strip() or None, as_of_clean, "scalar")
        bundle = self.engine.reconstructor.reconstruct_graph_context(retrieval_query, as_of=as_of_clean)
        if bundle.status != "OK" and spec.entity and spec.attribute:
            v_facts = [f for f in self.engine.store.query(spec.entity, spec.attribute, as_of=as_of_clean, verified_only=True) if f.status == "active"]
            if len({f.value for f in v_facts}) == 1 and len(v_facts) == 1:
                ctxt = f"{v_facts[0].entity}.{v_facts[0].attribute} = {v_facts[0].value}"
                bundle = RetrievalBundle(mode="graph", status="OK", facts=v_facts, edges=[], context_text=ctxt, est_tokens=max(1, len(ctxt) // 4))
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
