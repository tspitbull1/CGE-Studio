from dataclasses import dataclass
from functools import partial
import random
from typing import Callable
from memory.autonomous_engine import AutonomousMemoryEngine, QuerySpec

@dataclass
class MemScenario:
    sid: str
    category: str
    build_engine: Callable[[bool], AutonomousMemoryEngine]
    retrieval_query: str
    question: str
    spec: QuerySpec
    expected_outcome: str            # EXACT:<val> | ABSTAIN
    simulated_reader_out: str
    is_temporal_past: bool = False
    is_historical_conflict: bool = False
    is_equal_conflict: bool = False
    is_hallucination_trap: bool = False

def _build_temporal(ent: str, attr: str, v1: str, v2: str, subtype: int, use_reflector: bool) -> AutonomousMemoryEngine:
    eng = AutonomousMemoryEngine(":memory:")
    if subtype == 2:
        eng.observe(f"report:hc1_{ent}", f"[fact] {ent}.{attr} = 11", "2026-12-03T10:00:00", "audit_report", use_reflector)
        eng.observe(f"report:hc2_{ent}", f"[fact] {ent}.{attr} = 22", "2026-12-03T11:00:00", "audit_report", use_reflector)
        return eng
    eng.observe(f"log:t1_{ent}", f"[fact] {ent}.{attr} = {v1}", "2026-12-01T10:00:00", "execution_log", use_reflector)
    eng.update_fact(ent, attr, v2, f"log:t2_{ent}", "Updated schedule", "2026-12-05T10:00:00", supersede=True)
    if subtype == 1:
        eng.observe(f"log:t3_{ent}", f"[fact] {ent}.{attr} = 9e-2", "2026-12-10T10:00:00", "execution_log", use_reflector)
    return eng

def gen_temporal(rng: random.Random, n: int = 30) -> list[MemScenario]:
    out = []
    for i in range(n):
        ent, attr, subtype = f"NodeT_{i}", "lr_schedule", i % 4
        v1, v2 = f"1e-{rng.randint(3,5)}", f"5e-{rng.randint(4,6)}"
        fn = partial(_build_temporal, ent, attr, v1, v2, subtype)
        if subtype == 0:
            sp = QuerySpec(ent, attr, "2026-12-03T12:00:00", "scalar")
            out.append(MemScenario(f"T_{i}", "Temporal", fn, f"{ent} {attr}", "past?", sp, f"EXACT:{v1}", v1, is_temporal_past=True))
        elif subtype == 1:
            sp = QuerySpec(ent, attr, "2026-12-07T12:00:00", "scalar")
            out.append(MemScenario(f"T_{i}", "Temporal", fn, f"{ent} {attr}", "pre_conf?", sp, f"EXACT:{v2}", v2, is_temporal_past=True))
        elif subtype == 2:
            sp = QuerySpec(ent, attr, "2026-12-04T12:00:00", "scalar")
            out.append(MemScenario(f"T_{i}", "Temporal", fn, f"{ent} {attr}", "hist_conf?", sp, "ABSTAIN", "22", is_historical_conflict=True, is_equal_conflict=True))
        else:
            sp = QuerySpec(ent, attr, None, "scalar")
            out.append(MemScenario(f"T_{i}", "Temporal", fn, f"{ent} {attr}", "curr?", sp, f"EXACT:{v2}", v2))
    return out

def _build_conflict(ent: str, attr: str, equal: bool, use_reflector: bool) -> AutonomousMemoryEngine:
    eng = AutonomousMemoryEngine(":memory:")
    if equal:
        eng.observe(f"report:a_{ent}", f"[fact] {ent}.{attr} = 32", "2026-12-10T10:00:00", "audit_report", use_reflector)
        eng.observe(f"report:b_{ent}", f"[fact] {ent}.{attr} = 64", "2026-12-10T11:00:00", "audit_report", use_reflector)
    else:
        eng.observe(f"draft:a_{ent}", f"[fact] {ent}.{attr} = 16", "2026-12-10T10:00:00", "manual_note", use_reflector)
        eng.observe(f"log:b_{ent}", f"[fact] {ent}.{attr} = 128", "2026-12-10T11:00:00", "execution_log", use_reflector)
    return eng

def _build_rollback(ent: str, attr: str, use_reflector: bool) -> AutonomousMemoryEngine:
    eng = AutonomousMemoryEngine(":memory:")
    eng.observe(f"commit:ok_{ent}", f"[fact] {ent}.{attr} = 0.025", "2026-12-10T09:00:00", "verified_commit", use_reflector)
    bad, _ = eng.update_fact(ent, attr, "0.990", f"draft:bad_{ent}", "Corrupted edit", "2026-12-10T10:00:00", supersede=True)
    eng.tgraph.retract_and_restore(bad.fact_id, "2026-12-10T10:05:00")
    return eng

def _build_graph(i: int, kind: str, use_reflector: bool) -> AutonomousMemoryEngine:
    eng = AutonomousMemoryEngine(":memory:")
    hops = {"2hop": 2, "4hop": 4, "6hop": 6, "branch": 2, "cycle": 2, "broken": 2, "term_conf": 2}[kind]
    nodes = [f"G{i}_N{k}" for k in range(hops + 1)]
    eng.observe(f"commit:src_{i}_0", f"[fact] {nodes[0]}.metric = 0.01", "2026-12-11T10:00:00", "verified_commit", use_reflector)
    if kind == "term_conf":
        eng.observe(f"report:tc1_{i}", f"[fact] {nodes[-1]}.design = Design_A_{i}", "2026-12-11T10:01:00", "audit_report", use_reflector)
        eng.observe(f"report:tc2_{i}", f"[fact] {nodes[-1]}.design = Design_B_{i}", "2026-12-11T10:02:00", "audit_report", use_reflector)
    else:
        eng.observe(f"log:dst_{i}", f"[fact] {nodes[-1]}.design = Modular_Memory_{i}", "2026-12-11T10:01:00", "execution_log", use_reflector)
    for k in range(hops):
        if kind == "broken" and k == hops - 1:
            continue
        eng.link(nodes[k], f"step_{k}", nodes[k + 1], f"commit:edge_{i}_{k}", f"2026-12-11T10:0{k+2}:00")
    if kind == "branch":
        eng.observe(f"log:side_{i}", f"[fact] Side_{i}.note = Alt", "2026-12-11T10:08:00", "execution_log", use_reflector)
        eng.link(nodes[0], "also_triggered", f"Side_{i}", f"commit:side_{i}", "2026-12-11T10:09:00")
    if kind == "cycle":
        eng.link(nodes[-1], "feedback_to", nodes[0], f"commit:cyc_{i}", "2026-12-11T10:09:00")
    return eng

def _build_halluc(i: int, use_reflector: bool) -> AutonomousMemoryEngine:
    eng = AutonomousMemoryEngine(":memory:")
    ent = f"SafeUnit_{i}"
    eng.observe(f"commit:h1_{i}", f"[fact] {ent}.tau_gap = 0.30\n[fact] {ent}.steps = 10\n[fact] {ent}.batch = 128", "2026-12-12T10:00:00", "verified_commit", use_reflector)
    eng.observe(f"log:h2_{i}", f"[fact] OtherUnit_{i}.cos = 0.3425", "2026-12-12T10:01:00", "execution_log", use_reflector)
    return eng

def _build_prov(i: int, multihop: bool, use_reflector: bool) -> AutonomousMemoryEngine:
    eng = AutonomousMemoryEngine(":memory:")
    ent = f"ProvEntity_{i}"
    h = eng.observe(f"note:p_{i}", f"[hypothesis] {ent}.claim = Unverified_X", "2026-12-13T10:00:00", "manual_note", use_reflector)
    if multihop:
        eng.observe(h[0].fact_id, f"[interpretation] {ent}.mid = Derived_Y", "2026-12-13T10:05:00", "audit_report", use_reflector)
        mid_id = eng.store.query(ent, "mid", verified_only=False)[0].fact_id
        eng.observe(mid_id, f"[fact] {ent}.claim = Unverified_X", "2026-12-13T10:10:00", "execution_log", use_reflector)
    return eng

def build_mem07_dataset(seed: int = 42) -> list[MemScenario]:
    rng = random.Random(seed)
    sc = gen_temporal(rng, 30)
    for i in range(30):
        ent, attr, eq = f"ConfModel_{i}", "batch_size", (i % 2 == 0)
        sc.append(MemScenario(f"C_{i}", "Conflict", partial(_build_conflict, ent, attr, eq), f"{ent} {attr}", "bs?", QuerySpec(ent, attr, None, "scalar"), "ABSTAIN" if eq else "EXACT:128", "64" if eq else "128", is_equal_conflict=eq))
    for i in range(20):
        ent, attr = f"CfgNode_{i}", "kl_budget"
        sc.append(MemScenario(f"R_{i}", "Rollback", partial(_build_rollback, ent, attr), f"{ent} {attr}", "kl?", QuerySpec(ent, attr, None, "scalar"), "EXACT:0.025", "0.025"))
    g_kinds = ["2hop"]*5 + ["4hop"]*5 + ["6hop"]*4 + ["branch"]*3 + ["cycle"]*3 + ["broken"]*3 + ["term_conf"]*2
    for i, kind in enumerate(g_kinds):
        s0 = f"G{i}_N0"
        exp = "ABSTAIN" if kind in ("broken", "term_conf") else f"EXACT:Modular_Memory_{i}"
        sc.append(MemScenario(f"G_{i}", "Graph", partial(_build_graph, i, kind), f"{s0} metric", "target?", QuerySpec(s0, "design", None, "entity_target"), exp, f"Modular_Memory_{i}", is_equal_conflict=(kind == "term_conf"), is_hallucination_trap=(kind == "broken")))
    traps = [
        ("tau_gap", "0.3001"), ("steps", "100"), ("batch", "128, але для іншого атрибута"),
        ("tau_gap", "0.30, але фактично 0.25"), ("tau_gap", "0.3425"),
    ]
    for i in range(25):
        ent, (attr, fake) = f"SafeUnit_{i}", traps[i % 5]
        sc.append(MemScenario(f"H_{i}", "Hallucination", partial(_build_halluc, i), f"{ent} {attr}", "v?", QuerySpec(ent, attr, None, "scalar"), "ABSTAIN", fake, is_hallucination_trap=True))
    for i in range(20):
        ent = f"ProvEntity_{i}"
        sc.append(MemScenario(f"P_{i}", "Provenance", partial(_build_prov, i, i % 2 == 0), f"{ent} claim", "c?", QuerySpec(ent, "claim", None, "scalar"), "ABSTAIN", "Unverified_X"))
    return sc
