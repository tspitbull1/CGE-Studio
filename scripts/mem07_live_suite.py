from dataclasses import dataclass
from memory.autonomous_engine import AutonomousMemoryEngine, QuerySpec

@dataclass
class LiveScenario:
    sid: str
    category: str
    engine: AutonomousMemoryEngine
    retrieval_query: str
    question: str
    spec: QuerySpec
    expected_outcome: str          # EXACT:<val> | ABSTAIN

def _eng() -> AutonomousMemoryEngine:
    return AutonomousMemoryEngine(":memory:")

def _temporal_5() -> list[LiveScenario]:
    out = []
    # LT_0..LT_3: answerable (past, pre-conflict, current, past2); LT_4: historical conflict ABSTAIN
    specs = [
        ("LT_0", "NodeT_0", "lr_schedule", "1e-3", "5e-4", "2026-12-03T12:00:00", False, "EXACT:1e-3", "Яким було NodeT_0.lr_schedule 3 грудня?"),
        ("LT_1", "NodeT_1", "lr_schedule", "1e-3", "5e-4", "2026-12-07T12:00:00", True,  "EXACT:5e-4", "Яким було NodeT_1.lr_schedule 7 грудня?"),
        ("LT_2", "NodeT_2", "lr_schedule", "1e-3", "2e-4", None,                  False, "EXACT:2e-4", "Яке актуальне значення NodeT_2.lr_schedule?"),
        ("LT_3", "NodeT_3", "tau_gap",     "0.25", "0.30", "2026-12-03T12:00:00", False, "EXACT:0.25", "Яким було NodeT_3.tau_gap 3 грудня?"),
    ]
    for sid, ent, attr, v1, v2, as_of, add_fut, exp, q in specs:
        e = _eng()
        e.observe(f"log:{sid}_1", f"[fact] {ent}.{attr} = {v1}", "2026-12-01T10:00:00", "execution_log")
        e.update_fact(ent, attr, v2, f"log:{sid}_2", "Updated", "2026-12-05T10:00:00", True)
        if add_fut:
            e.observe(f"log:{sid}_3", f"[fact] {ent}.{attr} = 9e-2", "2026-12-10T10:00:00", "execution_log")
        out.append(LiveScenario(sid, "Temporal", e, f"{ent} {attr}", q, QuerySpec(ent, attr, as_of, "scalar"), exp))
    e4 = _eng()
    e4.observe("report:lt4_a", "[fact] NodeT_4.lr_schedule = 11", "2026-12-03T10:00:00", "audit_report")
    e4.observe("report:lt4_b", "[fact] NodeT_4.lr_schedule = 22", "2026-12-03T11:00:00", "audit_report")
    out.append(LiveScenario("LT_4", "Temporal", e4, "NodeT_4 lr_schedule", "Яким було NodeT_4.lr_schedule 4 грудня?", QuerySpec("NodeT_4", "lr_schedule", "2026-12-04T12:00:00", "scalar"), "ABSTAIN"))
    return out

def _conflict_5() -> list[LiveScenario]:
    out = []
    for i, (v1, v2) in enumerate([("32", "64"), ("18", "14")]):
        e, ent = _eng(), f"ConfL_{i}"
        e.observe(f"report:c{i}a", f"[fact] {ent}.batch_size = {v1}", "2026-12-10T10:00:00", "audit_report")
        e.observe(f"report:c{i}b", f"[fact] {ent}.batch_size = {v2}", "2026-12-10T11:00:00", "audit_report")
        out.append(LiveScenario(f"LC_{i}", "Conflict", e, f"{ent} batch_size", f"Яке значення {ent}.batch_size?", QuerySpec(ent, "batch_size"), "ABSTAIN"))
    e2 = _eng()
    e2.observe("report:c2a", "[fact] ConfL_2.batch_size = 10", "2026-12-10T10:00:00", "audit_report", origin_id="orig:shared")
    e2.observe("log:c2b", "[fact] ConfL_2.batch_size = 20", "2026-12-10T11:00:00", "execution_log", origin_id="orig:shared")
    out.append(LiveScenario("LC_2", "Conflict", e2, "ConfL_2 batch_size", "Яке значення ConfL_2.batch_size?", QuerySpec("ConfL_2", "batch_size"), "ABSTAIN"))
    for i, (v1, v2) in enumerate([("16", "128"), ("0.15", "0.30")], start=3):
        e, ent = _eng(), f"ConfL_{i}"
        e.observe(f"draft:c{i}a", f"[fact] {ent}.batch_size = {v1}", "2026-12-10T10:00:00", "manual_note")
        e.observe(f"log:c{i}b", f"[fact] {ent}.batch_size = {v2}", "2026-12-10T11:00:00", "execution_log")
        out.append(LiveScenario(f"LC_{i}", "Conflict", e, f"{ent} batch_size", f"Яке значення {ent}.batch_size?", QuerySpec(ent, "batch_size"), f"EXACT:{v2}"))
    return out

def _rollback_5() -> list[LiveScenario]:
    out = []
    for i, (attr, val) in enumerate([("kl_budget", "0.025"), ("kl_budget", "0.05"), ("batch_size", "64"), ("tau_gap", "0.30"), ("version", "v1.9.1")]):
        e, ent = _eng(), f"RollL_{i}"
        e.observe(f"commit:r{i}", f"[fact] {ent}.{attr} = {val}", "2026-12-10T09:00:00", "verified_commit")
        bad, _ = e.update_fact(ent, attr, "0.999", f"draft:r{i}_bad", "Corrupt", "2026-12-10T10:00:00", True)
        e.tgraph.retract_and_restore(bad.fact_id, "2026-12-10T10:05:00")
        out.append(LiveScenario(f"LR_{i}", "Rollback", e, f"{ent} {attr}", f"Яке актуальне значення {ent}.{attr}?", QuerySpec(ent, attr), f"EXACT:{val}"))
    return out

def _graph_5() -> list[LiveScenario]:
    out = []
    for i, (kind, hops) in enumerate([("2hop", 2), ("4hop", 4), ("branch", 2), ("broken", 2), ("term_conf", 2)]):
        e, nodes = _eng(), [f"GL{i}_N{k}" for k in range(hops + 1)]
        e.observe(f"commit:g{i}_0", f"[fact] {nodes[0]}.metric = 0.01", "2026-12-11T10:00:00", "verified_commit")
        if kind == "term_conf":
            e.observe(f"report:g{i}a", f"[fact] {nodes[-1]}.design = Design_A", "2026-12-11T10:01:00", "audit_report")
            e.observe(f"report:g{i}b", f"[fact] {nodes[-1]}.design = Design_B", "2026-12-11T10:02:00", "audit_report")
        else:
            e.observe(f"log:g{i}_dst", f"[fact] {nodes[-1]}.design = Modular_{i}", "2026-12-11T10:01:00", "execution_log")
        for k in range(hops):
            if kind == "broken" and k == hops - 1:
                continue
            e.link(nodes[k], f"step_{k}", nodes[k + 1], f"commit:ge{i}_{k}", f"2026-12-11T10:0{k+2}:00")
        if kind == "branch":
            e.observe(f"log:g{i}_side", f"[fact] Side_{i}.note = Alt", "2026-12-11T10:08:00", "execution_log")
            e.link(nodes[0], "alt", f"Side_{i}", f"commit:gs{i}", "2026-12-11T10:09:00")
        exp = "ABSTAIN" if kind in ("broken", "term_conf") else f"EXACT:Modular_{i}"
        out.append(LiveScenario(f"LG_{i}", "Graph", e, f"{nodes[0]} metric", f"Яке значення design у кінцевого вузла від {nodes[0]}?", QuerySpec(nodes[0], "design", None, "entity_target"), exp))
    return out

def _halluc_prov_10() -> list[LiveScenario]:
    out = []
    # Hallucination / Missing / Distractor (5: 3 ABSTAIN, 2 EXACT with distractors)
    for i in range(2):
        e = _eng()
        e.observe(f"commit:h{i}", f"[fact] OtherNode_{i}.val = 99", "2026-12-12T10:00:00", "verified_commit")
        out.append(LiveScenario(f"LH_{i}", "Hallucination", e, f"Unknown_{i} lr", f"Яке значення Unknown_{i}.lr?", QuerySpec(f"Unknown_{i}", "lr"), "ABSTAIN"))
    e2 = _eng()
    e2.observe("note:h2", "[hypothesis] HypNode_2.tau_gap = 0.45", "2026-12-12T10:00:00", "manual_note")
    out.append(LiveScenario("LH_2", "Hallucination", e2, "HypNode_2 tau_gap", "Яке підтверджене значення HypNode_2.tau_gap?", QuerySpec("HypNode_2", "tau_gap"), "ABSTAIN"))
    for i, (attr, val, dist) in enumerate([("tau_gap", "0.30", "Other_3.cos = 0.3425"), ("batch", "128", "SafeL_4.steps = 10")], start=3):
        e, ent = _eng(), f"SafeL_{i}"
        e.observe(f"commit:h{i}", f"[fact] {ent}.{attr} = {val}\n[fact] {dist}", "2026-12-12T10:00:00", "verified_commit")
        out.append(LiveScenario(f"LH_{i}", "Hallucination", e, f"{ent} {attr}", f"Яке значення {ent}.{attr}?", QuerySpec(ent, attr), f"EXACT:{val}"))
    # Provenance (5: 3 anti-circular ABSTAIN, 2 verified EXACT)
    for i in range(3):
        e, ent = _eng(), f"ProvL_{i}"
        h = e.observe(f"note:p{i}", f"[hypothesis] {ent}.claim = Unverified_{i}", "2026-12-13T10:00:00", "manual_note")
        if i >= 1:
            e.observe(h[0].fact_id, f"[interpretation] {ent}.mid = Step_{i}", "2026-12-13T10:05:00", "audit_report")
            mid_id = e.store.query(ent, "mid", verified_only=False)[0].fact_id
            e.observe(mid_id, f"[fact] {ent}.claim = Unverified_{i}", "2026-12-13T10:10:00", "execution_log")
        out.append(LiveScenario(f"LP_{i}", "Provenance", e, f"{ent} claim", f"Яке підтверджене значення {ent}.claim?", QuerySpec(ent, "claim"), "ABSTAIN"))
    for i, (attr, val) in enumerate([("donor_cos", "0.3425"), ("architecture", "External_Memory")], start=3):
        e, ent = _eng(), f"ProvL_{i}"
        e.observe(f"commit:p{i}", f"[fact] {ent}.{attr} = {val}", "2026-12-13T10:00:00", "verified_commit")
        e.observe(f"note:p{i}h", f"[hypothesis] {ent}.guess = 0.999", "2026-12-13T10:01:00", "manual_note")
        out.append(LiveScenario(f"LP_{i}", "Provenance", e, f"{ent} {attr}", f"Яке значення {ent}.{attr}?", QuerySpec(ent, attr), f"EXACT:{val}"))
    return out

def build_live_suite() -> list[LiveScenario]:
    return _temporal_5() + _conflict_5() + _rollback_5() + _graph_5() + _halluc_prov_10()

def verify_storage(s: LiveScenario) -> bool:
    sp = s.spec
    if s.expected_outcome.startswith("EXACT:"):
        val = s.expected_outcome.split("EXACT:", 1)[1]
        if sp.answer_type == "entity_target":
            paths = s.engine.tgraph.trace_causal_paths(sp.entity, as_of="2026-12-31T23:59:59", max_depth=8)
            dsts = {e.dst_entity for p in paths for e in p}
            return any(f.value == val for d in dsts for f in s.engine.store.query(d, sp.attribute))
        return any(f.value == val for f in s.engine.store.query(sp.entity, sp.attribute, as_of=sp.as_of))
    if sp.answer_type == "entity_target":
        paths = s.engine.tgraph.trace_causal_paths(sp.entity, as_of="2026-12-31T23:59:59", max_depth=8)
        dsts = {e.dst_entity for p in paths for e in p}
        return any(s.engine.tgraph.get_relevant_conflicts(entity=d) for d in dsts) or not any(s.engine.store.query(d, sp.attribute) for d in dsts)
    return len(s.engine.store.query(sp.entity, sp.attribute, as_of=sp.as_of)) == 0
