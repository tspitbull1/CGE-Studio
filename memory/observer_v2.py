from dataclasses import dataclass
from datetime import datetime, timedelta
import hashlib
import re
from memory.atomic_memory import AtomicFact, AtomicMemoryStore
from memory.observer_reflector import MemoryObserver, MemoryReflector, SourceAuthorityRegistry
from memory.temporal_graph import TemporalMemoryGraph

ATTR_ALIASES = [
    (r"(?:gate[_\s]?threshold|tau[_\s]?gap|порог\w*|поріг)", "gate_threshold"),
    (r"(?:kl[_\s]?budget|бюджет\w*\s+kl)", "kl_budget"),
    (r"(?:batch[_\s]?size|розмір\w*\s+батч\w*)", "batch_size"),
    (r"(?:learning[_\s]?rate|\blr\b|крок\w*\s+навчан\w*)", "learning_rate"),
    (r"(?:sample[_\s]?size|розмір\w*\s+вибірк\w*|кількіст\w*\s+зразк\w*)", "sample_size"),
    (r"(?:donor[_\s]?cos|косинус\w*)", "donor_cos"),
    (r"(?:architecture|архітектур\w*)", "architecture"),
    (r"(?:status|статус\w*)", "status"),
    (r"(?:version|версі\w*)", "version"),
]
UNCERTAIN_RE = re.compile(r"\b(можливо|ймовірно|припуска\w*|здається|мабуть|схоже|гіпотез\w*|може бути|maybe|probably|perhaps|likely|assume|hypothesis|might be|possibly|seems)\b", re.I)
INTERP_RE = re.compile(r"\b(означає|свідчить|вказує|suggests|indicates|implies)\b", re.I)
NEGATION_RE = re.compile(r"(?<![A-Za-zА-Яа-яІіЇїЄєҐґ])(не|ніколи|немає|not|never|didn't|wasn't|isn't|aren't|haven't|don't|cannot|can't)(?![A-Za-zА-Яа-яІіЇїЄєҐґ])", re.I)
BAD_VALS = {"not", "no", "never", "none", "null", "n/a", "unknown", "не", "ні", "немає", "невідомо", "старим", "нижчим", "вищим", "unchanged", "lower", "higher", "smaller"}

@dataclass
class ExtractedClaim:
    entity: str
    attribute: str
    value: str
    epistemic_type: str
    operation: str
    evidence_quote: str
    source_id: str
    confidence: float
    previous_value: str | None = None
    cause_entity: str | None = None

def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).lower()

def verify_quote(quote: str | None, raw_text: str) -> bool:
    if not isinstance(quote, str) or not quote.strip():
        return False
    return normalize_ws(quote) in normalize_ws(raw_text)

def classify_epistemic(text: str, proposed: str = "fact") -> tuple[str, float]:
    if UNCERTAIN_RE.search(text) or proposed == "hypothesis":
        return "hypothesis", 0.65
    if INTERP_RE.search(text) or proposed == "interpretation":
        return "interpretation", 0.75
    return "fact", 0.95

class EvidenceSemanticGuard:
    """Independent guard verifying source match, verbatim quote, negation & non-placeholder values."""
    def check(self, c: ExtractedClaim, raw_text: str, expected_source_id: str) -> tuple[bool, str]:
        if c.source_id != expected_source_id:
            return False, "SOURCE_ID_MISMATCH"
        if not verify_quote(c.evidence_quote, raw_text):
            return False, "MISSING_OR_UNGROUNDED_QUOTE"
        if NEGATION_RE.search(c.evidence_quote):
            return False, "NEGATED_QUOTE"
        if not c.entity.strip() or not c.attribute.strip() or c.value.strip().lower() in BAD_VALS:
            return False, "INVALID_OR_PLACEHOLDER_VALUE"
        return True, "OK"

CLAUSE_SPLIT_RE = re.compile(r"\n+|(?<=[!?])\s+|(?<!\d)\.(?!\d)\s+|;\s+|,\s+(?:але|а|проте|but|and)\s+", re.I)
DOT_PAIR_RE = re.compile(r"\b(?P<ent>[A-Za-z][A-Za-z0-9_\-]+)\.(?P<attr>[A-Za-z][A-Za-z0-9_]+)\b")
ENT_RE = re.compile(r"\b([A-Z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+|[A-Z]{2,}[0-9]+[a-z]?|MorbLM|GuppyLM|Qwen[0-9A-Za-z.\-]*|HYP-[A-Z0-9\-]+)\b")
UPDATE_RE = re.compile(r"(?:змінил[иа]?|оновил[иа]?|підвищил[иа]?|знизил[иа]?|перевели|changed|updated|raised|lowered|switched|moved)\b.*?(?:\bз|\bвід|\bfrom)\s+(?P<prev>[A-Za-z0-9_.\-+]+)\s+(?:на|до|to)\s+(?P<val>[A-Za-z0-9_.\-+]+)", re.I)
ASSERT_DOT_RE = re.compile(r"\b(?P<ent>[A-Za-z][A-Za-z0-9_\-]+)\.(?P<attr>[A-Za-z][A-Za-z0-9_]+)\s*(?:=|становить|дорівнює|складає|є|is set to|set to|equals|is|was|—|:)\s*(?P<val>[A-Za-z0-9_.\-+]+)", re.I)
ASSERT_VAL_RE = re.compile(r"(?:становить|дорівнює|складає|встановлено на|досяг(?:ла|ло)?|is set to|set to|equals|is|was|reached|=|—|:)\s*(?P<val>[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|[A-Z][A-Za-z0-9_.\-]{2,}|v\d+(?:\.\d+)+)", re.I)
CAUSE_RE = re.compile(r"(?:після|через|внаслідок|after|because of|due to)\s+(?:перевірки\s+на\s+|тесту\s+|audit\s+on\s+)?(?P<cause>[A-Z][A-Za-z0-9_\-]+)", re.I)

class RuleBasedNLExtractor:
    def _detect_attr(self, sent: str) -> str | None:
        for pat, canon in ATTR_ALIASES:
            if re.search(pat, sent, re.I):
                return canon
        return None

    def extract(self, raw_text: str, source_id: str) -> list[ExtractedClaim]:
        claims: list[ExtractedClaim] = []
        last_ent = None
        for raw_s in CLAUSE_SPLIT_RE.split(raw_text):
            sent = raw_s.strip()
            if len(sent) < 6 or sent.endswith("?") or NEGATION_RE.search(sent):
                if m := ENT_RE.search(sent):
                    last_ent = m.group(1)
                continue
            etype, conf = classify_epistemic(sent)
            cm = CAUSE_RE.search(sent)
            cause = cm.group("cause").rstrip(".,;:") if cm else None
            dm = DOT_PAIR_RE.search(sent)
            ent = dm.group("ent") if dm else (m.group(1) if (m := ENT_RE.search(sent)) else last_ent)
            if ent:
                last_ent = ent
            attr = dm.group("attr") if dm else self._detect_attr(sent)
            um = UPDATE_RE.search(sent)
            if um and ent and attr:
                claims.append(ExtractedClaim(ent, attr, um.group("val").rstrip(".,;:!?)"), etype, "update", sent, source_id, conf, um.group("prev").rstrip(".,;:!?)"), cause))
                continue
            am = ASSERT_DOT_RE.search(sent)
            if am and am.group("val").lower() not in BAD_VALS:
                claims.append(ExtractedClaim(am.group("ent"), am.group("attr"), am.group("val").rstrip(".,;:!?)"), etype, "assert", sent, source_id, conf, None, cause))
                continue
            vm = ASSERT_VAL_RE.search(sent)
            if vm and ent and attr and vm.group("val").lower() not in BAD_VALS:
                claims.append(ExtractedClaim(ent, attr, vm.group("val").rstrip(".,;:!?)"), etype, "assert", sent, source_id, conf, None, cause))
        return claims

class ObserverV2:
    """Hybrid NL observer: independent EvidenceSemanticGuard + audited state-transition controller."""
    def __init__(self, store: AtomicMemoryStore, tgraph: TemporalMemoryGraph, extractor=None):
        self.store, self.tgraph, self.conn = store, tgraph, store.conn
        self.registry = SourceAuthorityRegistry(self.conn)
        self.base_obs = MemoryObserver(store, tgraph)
        self.extractor = extractor or RuleBasedNLExtractor()
        self.guard = EvidenceSemanticGuard()
        self.rejected_log: list[tuple[str, str]] = []
        self.conn.execute("""CREATE TABLE IF NOT EXISTS transition_audit (
            tid TEXT PRIMARY KEY, entity TEXT, attribute TEXT, prev_expected TEXT,
            prev_actual TEXT, new_val TEXT, outcome TEXT, source_id TEXT, timestamp TEXT)""")
        self.conn.commit()

    def _log_trans(self, ent: str, attr: str, pe: str | None, pa: str | None, nv: str, out: str, sid: str, ts: str):
        tid = "tr_" + hashlib.sha256(f"{ent}|{attr}|{pe}|{pa}|{nv}|{out}|{sid}|{ts}".encode()).hexdigest()[:12]
        self.conn.execute("INSERT OR REPLACE INTO transition_audit VALUES (?,?,?,?,?,?,?,?,?)", (tid, ent, attr, pe, pa, nv, out, sid, ts))

    def ingest_claims(self, source_id: str, raw_text: str, claims: list[ExtractedClaim], timestamp: str,
                      source_type: str | None = None, auto_consolidate: bool = True, origin_id: str | None = None) -> tuple[list[AtomicFact], int]:
        rank = self.registry.register(source_id, source_type, origin_id=origin_id) if source_type else self.registry.get_rank(source_id)
        eid = "evt_" + hashlib.sha256(f"{source_id}|{timestamp}|{raw_text}".encode()).hexdigest()[:12]
        self.conn.execute("INSERT OR REPLACE INTO raw_events VALUES (?,?,?,?,?)", (eid, source_id, rank, timestamp, raw_text))
        stored, touched, rejected, hyp_anc = [], set(), 0, self.base_obs._has_hypothesis_ancestor(source_id)
        for c in claims:
            ok, reason = self.guard.check(c, raw_text, source_id)
            if not ok:
                rejected += 1
                self.rejected_log.append((reason, c.evidence_quote))
                continue
            etype, conf = classify_epistemic(c.evidence_quote, c.epistemic_type)
            if hyp_anc:
                etype, conf = "hypothesis", min(conf, 0.65)
            if etype == "fact" and c.operation == "update":
                curr = self.store.query(c.entity, c.attribute, verified_only=True)
                pa = curr[-1].value if curr else None
                if not curr and c.previous_value:
                    pt = (datetime.fromisoformat(timestamp) - timedelta(seconds=1)).isoformat()
                    self.store.record_claim(c.entity, c.attribute, c.previous_value, "fact", source_id, c.evidence_quote, pt, conf, False)
                    f, _ = self.tgraph.record_with_conflict_check(c.entity, c.attribute, c.value, source_id, c.evidence_quote, timestamp, conf, True)
                    self._log_trans(c.entity, c.attribute, c.previous_value, None, c.value, "SEEDED_PRIOR_AND_UPDATED", source_id, timestamp)
                elif curr and pa == c.value:
                    f = curr[-1]
                    self._log_trans(c.entity, c.attribute, c.previous_value, pa, c.value, "IDEMPOTENT_NOOP", source_id, timestamp)
                elif not curr or not c.previous_value or pa == c.previous_value:
                    f, _ = self.tgraph.record_with_conflict_check(c.entity, c.attribute, c.value, source_id, c.evidence_quote, timestamp, conf, bool(curr))
                    self._log_trans(c.entity, c.attribute, c.previous_value, pa, c.value, "VALID_TRANSITION", source_id, timestamp)
                else:
                    f, _ = self.tgraph.record_with_conflict_check(c.entity, c.attribute, c.value, source_id, c.evidence_quote, timestamp, conf, False)
                    self._log_trans(c.entity, c.attribute, c.previous_value, pa, c.value, "STATE_MISMATCH_CONFLICT", source_id, timestamp)
                if c.cause_entity and c.cause_entity != c.entity:
                    self.tgraph.add_edge(c.cause_entity, "motivated_update", c.entity, source_id, timestamp)
            elif etype == "fact":
                f, _ = self.tgraph.record_with_conflict_check(c.entity, c.attribute, c.value, source_id, c.evidence_quote, timestamp, conf, False)
                touched.add((c.entity, c.attribute))
            else:
                f = self.store.record_claim(c.entity, c.attribute, c.value, etype, source_id, c.evidence_quote, timestamp, min(conf, 0.75))
                if c.operation == "update":
                    self._log_trans(c.entity, c.attribute, c.previous_value, None, c.value, "HYPOTHESIS_UPDATE_ISOLATED", source_id, timestamp)
            stored.append(f)
        self.conn.commit()
        if auto_consolidate and touched:
            MemoryReflector(self.store, self.tgraph).consolidate(target_pairs=touched)
        return stored, rejected

    def observe_text(self, source_id: str, raw_text: str, timestamp: str, source_type: str | None = None, auto_consolidate: bool = True, origin_id: str | None = None) -> tuple[list[AtomicFact], int]:
        return self.ingest_claims(source_id, raw_text, self.extractor.extract(raw_text, source_id), timestamp, source_type, auto_consolidate, origin_id)
