from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal, InvalidOperation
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
PRONOUN_RE = re.compile(r"(?<![A-Za-zА-Яа-яІіЇїЄєҐґ])(його|її|їх|він|вона|воно|its|their|his|her|it)(?![A-Za-zА-Яа-яІіЇїЄєҐґ])", re.I)
NUM_RE = re.compile(r"(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?![A-Za-z0-9_])")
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

def parse_dec(text: str) -> Decimal | None:
    try:
        return Decimal(text.strip()).normalize()
    except (InvalidOperation, ValueError):
        return None

def verify_quote(quote: str | None, raw_text: str) -> bool:
    return isinstance(quote, str) and bool(quote.strip()) and (normalize_ws(quote) in normalize_ws(raw_text))

def _val_positions(val: str, text_low: str) -> list[int]:
    vd = parse_dec(val)
    if vd is not None:
        return [m.start() for m in NUM_RE.finditer(text_low) if parse_dec(m.group(0)) == vd]
    pat = rf"(?<![A-Za-z0-9_]){re.escape(val.strip().lower())}(?![A-Za-z0-9_])"
    return [m.start() for m in re.finditer(pat, text_low)]

def _attr_entailed(attr: str, q_low: str) -> bool:
    a = attr.strip().lower()
    if re.search(rf"(?<![A-Za-z0-9_]){re.escape(a)}(?![A-Za-z0-9_])", q_low):
        return True
    if a.replace("_", " ") in q_low:
        return True
    matched_known = False
    for pat, canon in ATTR_ALIASES:
        if canon == a:
            matched_known = True
            if re.search(pat, q_low, re.I):
                return True
    if matched_known:
        return False
    toks = [t for t in re.split(r"[_\s\-]+", a) if len(t) >= 4]
    return bool(toks) and all(t[:4] in q_low for t in toks)


def _find_attr_mentions(q_low: str, target_attr: str) -> list[tuple[int, str]]:
    mentions: list[tuple[int, str]] = []
    for pat, canon in ATTR_ALIASES:
        for m in re.finditer(pat, q_low, re.I):
            mentions.append((m.start(), canon))
    ta = target_attr.strip().lower()
    if not any(c == ta for _, c in mentions):
        for ps in (rf"(?<![A-Za-z0-9_]){re.escape(ta)}(?![A-Za-z0-9_])", re.escape(ta.replace("_", " "))):
            for m in re.finditer(ps, q_low):
                mentions.append((m.start(), ta))
    mentions.sort(key=lambda x: x[0])
    return mentions

def classify_epistemic(text: str, proposed: str = "fact") -> tuple[str, float]:
    if UNCERTAIN_RE.search(text) or proposed == "hypothesis":
        return "hypothesis", 0.65
    if INTERP_RE.search(text) or proposed == "interpretation":
        return "interpretation", 0.75
    return "fact", 0.95

class EvidenceSemanticGuard:
    """Structural-semantic guard: source_id, quote, negation, entity-in-quote, attribute-in-quote & value/order."""
    def check(self, c: ExtractedClaim, raw_text: str, expected_source_id: str) -> tuple[bool, str]:
        if c.source_id != expected_source_id:
            return False, "SOURCE_ID_MISMATCH"
        if not verify_quote(c.evidence_quote, raw_text):
            return False, "MISSING_OR_UNGROUNDED_QUOTE"
        if NEGATION_RE.search(c.evidence_quote):
            return False, "NEGATED_QUOTE"
        if not c.entity.strip() or not c.attribute.strip() or not c.value.strip() or c.value.strip().lower() in BAD_VALS:
            return False, "INVALID_OR_PLACEHOLDER_VALUE"
        q_low, raw_low = normalize_ws(c.evidence_quote), normalize_ws(raw_text)
        ent_pat = rf"(?<![A-Za-z0-9_]){re.escape(c.entity.strip().lower())}(?![A-Za-z0-9_])"
        if not re.search(ent_pat, raw_low):
            return False, "ENTITY_NOT_IN_SOURCE"
        if not re.search(ent_pat, q_low) and not PRONOUN_RE.search(q_low):
            return False, "ENTITY_NOT_IN_QUOTE"
        if not _attr_entailed(c.attribute, q_low):
            return False, "ATTRIBUTE_NOT_ENTAILED_IN_QUOTE"
        val_pos = _val_positions(c.value, q_low)
        if not val_pos:
            return False, "VALUE_NOT_ENTAILED_IN_QUOTE"
        mentions = _find_attr_mentions(q_low, c.attribute)
        if len({canon for _, canon in mentions}) >= 2:
            ta = c.attribute.strip().lower()
            bound = False
            for vp in val_pos:
                prec = [m for m in mentions if m[0] < vp]
                nearest = prec[-1][1] if prec else min(mentions, key=lambda m: abs(m[0] - vp))[1]
                if nearest == ta:
                    bound = True
                    break
            if not bound:
                return False, "ATTR_VALUE_CROSS_BINDING"
        if c.operation == "update" and c.previous_value:
            prev_pos = _val_positions(c.previous_value, q_low)
            if not prev_pos:
                return False, "PRIOR_NOT_ENTAILED_IN_QUOTE"
            if normalize_ws(c.previous_value) != normalize_ws(c.value) and min(prev_pos) >= max(val_pos):
                return False, "TRANSITION_ORDER_MISMATCH"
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
        claims, last_ent = [], None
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
            if (um := UPDATE_RE.search(sent)) and ent and attr:
                claims.append(ExtractedClaim(ent, attr, um.group("val").rstrip(".,;:!?)"), etype, "update", sent, source_id, conf, um.group("prev").rstrip(".,;:!?)"), cause))
            elif (am := ASSERT_DOT_RE.search(sent)) and am.group("val").lower() not in BAD_VALS:
                claims.append(ExtractedClaim(am.group("ent"), am.group("attr"), am.group("val").rstrip(".,;:!?)"), etype, "assert", sent, source_id, conf, None, cause))
            elif (vm := ASSERT_VAL_RE.search(sent)) and ent and attr and vm.group("val").lower() not in BAD_VALS:
                claims.append(ExtractedClaim(ent, attr, vm.group("val").rstrip(".,;:!?)"), etype, "assert", sent, source_id, conf, None, cause))
        return claims

class ObserverV2:
    """Hybrid NL observer: Entity/Attr/Value Guard + strict temporal out-of-order transition controller."""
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

    def _log_trans(self, ent: str, attr: str, pe: str | None, pa: str | None, nv: str, out: str, sid: str, ts: str, event_id: str | None = None, claim_id: str | None = None):
        tid = "tr_" + hashlib.sha256(f"{ent}|{attr}|{pe}|{pa}|{nv}|{out}|{sid}|{ts}|{event_id or ''}|{claim_id or ''}".encode()).hexdigest()[:12]
        cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(transition_audit)").fetchall()}
        if {"event_id", "claim_id"}.issubset(cols):
            self.conn.execute(
                "INSERT OR REPLACE INTO transition_audit (tid, entity, attribute, prev_expected, prev_actual, new_val, outcome, source_id, timestamp, event_id, claim_id) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (tid, ent, attr, pe, pa, nv, out, sid, ts, event_id, claim_id),
            )
        else:
            self.conn.execute(
                "INSERT OR REPLACE INTO transition_audit (tid, entity, attribute, prev_expected, prev_actual, new_val, outcome, source_id, timestamp) VALUES (?,?,?,?,?,?,?,?,?)",
                (tid, ent, attr, pe, pa, nv, out, sid, ts),
            )

    def _handle_update(self, c: ExtractedClaim, source_id: str, timestamp: str, conf: float) -> AtomicFact:
        rows = self.conn.execute(
            "SELECT * FROM atomic_facts WHERE entity=? AND attribute=? AND epistemic_type='fact' "
            "AND status IN ('active','superseded','contested') ORDER BY valid_from ASC, created_at ASC", (c.entity, c.attribute),
        ).fetchall()
        hist = [AtomicFact(**dict(r)) for r in rows]
        same_exact = [x for x in hist if x.valid_from == timestamp and x.value == c.value and x.status != "contested"]
        if same_exact:  # T-11: Повторна доставка тієї самої події
            self._log_trans(c.entity, c.attribute, c.previous_value, same_exact[-1].value, c.value, "IDEMPOTENT_NOOP", source_id, timestamp)
            return same_exact[-1]

        prev_f = [x for x in hist if x.valid_from < timestamp]
        same_ts = [x for x in hist if x.valid_from == timestamp and x.value != c.value]
        next_f = [x for x in hist if x.valid_from > timestamp]
        pa = prev_f[-1].value if prev_f else None

        if any(x.status == "contested" for x in hist) and (not same_ts):  # T-10: Запізніла подія на фоні конфліктної історії
            f = self.store.record_claim(c.entity, c.attribute, c.value, "fact", source_id, c.evidence_quote, timestamp, conf, False)
            vto = next_f[0].valid_from if next_f else None
            self.conn.execute("UPDATE atomic_facts SET status='contested', valid_to=? WHERE fact_id=?", (vto, f.fact_id))
            self._log_trans(c.entity, c.attribute, c.previous_value, pa, c.value, "OUT_OF_ORDER_CONTESTED_HISTORY", source_id, timestamp)
            return self.store.get_by_id(f.fact_id)

        if same_ts:  # T-9: Два різні запізнілі оновлення з однаковим timestamp
            f = self.store.record_claim(c.entity, c.attribute, c.value, "fact", source_id, c.evidence_quote, timestamp, conf, False)
            vto = next_f[0].valid_from if next_f else None
            self.conn.execute("UPDATE atomic_facts SET status='contested', valid_to=? WHERE fact_id=?", (vto, f.fact_id))
            for sx in same_ts:
                self.conn.execute("UPDATE atomic_facts SET status='contested', valid_to=? WHERE fact_id=?", (vto, sx.fact_id))
            self._log_trans(c.entity, c.attribute, c.previous_value, pa, c.value, "OUT_OF_ORDER_SAME_TS_CONFLICT", source_id, timestamp)
            return self.store.get_by_id(f.fact_id)

        if next_f:
            nf = next_f[0]
            if not prev_f:  # T-8: Подія до всієї відомої історії -> карантин як непідтверджена гіпотеза
                f = self.store.record_claim(c.entity, c.attribute, c.value, "hypothesis", source_id, c.evidence_quote, timestamp, 0.50, False)
                self._log_trans(c.entity, c.attribute, c.previous_value, None, c.value, "OUT_OF_ORDER_UNVERIFIED_PRIOR", source_id, timestamp)
                return f
            if not c.previous_value or pa == c.previous_value:
                self.conn.execute("UPDATE atomic_facts SET valid_to=? WHERE fact_id=?", (timestamp, prev_f[-1].fact_id))
                f = self.store.record_claim(c.entity, c.attribute, c.value, "fact", source_id, c.evidence_quote, timestamp, conf, False)
                self.conn.execute("UPDATE atomic_facts SET status='superseded', valid_to=? WHERE fact_id=?", (nf.valid_from, f.fact_id))
                self._log_trans(c.entity, c.attribute, c.previous_value, pa, c.value, "OUT_OF_ORDER_HISTORICAL_INSERT", source_id, timestamp)
                return self.store.get_by_id(f.fact_id)
            f = self.store.record_claim(c.entity, c.attribute, c.value, "fact", source_id, c.evidence_quote, timestamp, conf, False)
            self.conn.execute("UPDATE atomic_facts SET status='contested', valid_to=? WHERE fact_id=?", (nf.valid_from, f.fact_id))
            self.conn.execute("UPDATE atomic_facts SET status='contested' WHERE fact_id=?", (prev_f[-1].fact_id,))
            self._log_trans(c.entity, c.attribute, c.previous_value, pa, c.value, "OUT_OF_ORDER_MISMATCH_CONFLICT", source_id, timestamp)
            return self.store.get_by_id(f.fact_id)

        curr = self.store.query(c.entity, c.attribute, verified_only=True)
        if not curr and c.previous_value:
            pt = (datetime.fromisoformat(timestamp) - timedelta(seconds=1)).isoformat()
            self.store.record_claim(c.entity, c.attribute, c.previous_value, "fact", source_id, c.evidence_quote, pt, conf, False)
            f, _ = self.tgraph.record_with_conflict_check(c.entity, c.attribute, c.value, source_id, c.evidence_quote, timestamp, conf, True)
            self._log_trans(c.entity, c.attribute, c.previous_value, None, c.value, "SEEDED_PRIOR_AND_UPDATED", source_id, timestamp)
            return f
        if curr and curr[-1].value == c.value:
            self._log_trans(c.entity, c.attribute, c.previous_value, curr[-1].value, c.value, "IDEMPOTENT_NOOP", source_id, timestamp)
            return curr[-1]
        if not curr or not c.previous_value or curr[-1].value == c.previous_value:
            f, _ = self.tgraph.record_with_conflict_check(c.entity, c.attribute, c.value, source_id, c.evidence_quote, timestamp, conf, bool(curr))
            self._log_trans(c.entity, c.attribute, c.previous_value, pa, c.value, "VALID_TRANSITION", source_id, timestamp)
            return f
        f, _ = self.tgraph.record_with_conflict_check(c.entity, c.attribute, c.value, source_id, c.evidence_quote, timestamp, conf, False)
        self._log_trans(c.entity, c.attribute, c.previous_value, pa, c.value, "STATE_MISMATCH_CONFLICT", source_id, timestamp)
        return f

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
                f = self._handle_update(c, source_id, timestamp, conf)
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
