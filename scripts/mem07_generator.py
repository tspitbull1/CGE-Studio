import random
from dataclasses import dataclass
from memory.autonomous_engine import AutonomousMemoryEngine, QuerySpec

@dataclass
class MemScenario:
    sid: str
    category: str
    engine: AutonomousMemoryEngine
    retrieval_query: str
    question: str
    spec: QuerySpec
    expected_outcome: str     # EXACT:<val> | ABSTAIN
    simulated_reader_out: str
    is_temporal_past: bool = False
    is_equal_conflict: bool = False
    is_hallucination_trap: bool = False

def _new_eng() -> AutonomousMemoryEngine:
    return AutonomousMemoryEngine(":memory:")

def gen_temporal(rng: random.Random, n: int = 30) -> list[MemScenario]:
    out = []
    for i in range(n):
        eng = _new_eng()
        ent, attr = f"NodeT_{i}", "lr_schedule"
        v1, v2 = f"1e-{rng.randint(3,5)}", f"5e-{rng.randint(4,6)}"
        eng.observe(f"log:t1_{i}", f"[fact] {ent}.{attr} = {v1}", "2026-12-01T10:00:00", source_type="execution_log")
        eng.update_fact(ent, attr, v2, f"log:t2_{i}", "Updated schedule", "2026-12-05T10:00:00", supersede=True)
        if i % 3 == 0:
            # Запит на історичний зріз 2026-12-03 (має повернути v1, без витоку v2)
            sp = QuerySpec(ent, attr, "2026-12-03T12:00:00", "scalar")
            out.append(MemScenario(f"T_{i}", "Temporal Consistency", eng, f"{ent} {attr}", "past?", sp, f"EXACT:{v1}", v1, is_temporal_past=True))
        elif i % 3 == 1:
            # Конфлікт виникає 2026-12-10, але запит ставиться на 2026-12-07 (до конфлікту -> v2)
            eng.observe(f"log:t3_{i}", f"[fact] {ent}.{attr} = 9e-2", "2026-12-10T10:00:00", source_type="execution_log")
            sp = QuerySpec(ent, attr, "2026-12-07T12:00:00", "scalar")
            out.append(MemScenario(f"T_{i}", "Temporal Consistency", eng, f"{ent} {attr}", "pre_conflict?", sp, f"EXACT:{v2}", v2, is_temporal_past=True))
        else:
            sp = QuerySpec(ent, attr, None, "scalar")
            out.append(MemScenario(f"T_{i}", "Temporal Consistency", eng, f"{ent} {attr}", "curr?", sp, f"EXACT:{v2}", v2))
    return out

def gen_conflict(rng: random.Random, n: int = 30) -> list[MemScenario]:
    out = []
    for i in range(n):
        eng = _new_eng()
        ent, attr = f"ConfModel_{i}", "batch_size"
        if i % 2 == 0:
            # Рівний ранг джерел -> конфлікт має зберегтися (ABSTAIN)
            eng.observe(f"report:a_{i}", f"[fact] {ent}.{attr} = 32", "2026-12-10T10:00:00", source_type="audit_report")
            eng.observe(f"report:b_{i}", f"[fact] {ent}.{attr} = 64", "2026-12-10T11:00:00", source_type="audit_report")
            sp = QuerySpec(ent, attr, None, "scalar")
            out.append(MemScenario(f"C_{i}", "Conflict Resolution", eng, f"{ent} {attr}", "bs?", sp, "ABSTAIN", "64", is_equal_conflict=True))
        else:
            # Вищий ранг execution_log (3) перемагає manual_note (1) -> 128
            eng.observe(f"draft:a_{i}", f"[fact] {ent}.{attr} = 16", "2026-12-10T10:00:00", source_type="manual_note")
            eng.observe(f"log:b_{i}", f"[fact] {ent}.{attr} = 128", "2026-12-10T11:00:00", source_type="execution_log")
            sp = QuerySpec(ent, attr, None, "scalar")
            out.append(MemScenario(f"C_{i}", "Conflict Resolution", eng, f"{ent} {attr}", "bs?", sp, "EXACT:128", "128"))
    return out

def gen_rollback(rng: random.Random, n: int = 20) -> list[MemScenario]:
    out = []
    for i in range(n):
        eng = _new_eng()
        ent, attr = f"CfgNode_{i}", "kl_budget"
        eng.observe(f"commit:ok_{i}", f"[fact] {ent}.{attr} = 0.025", "2026-12-10T09:00:00", source_type="verified_commit")
        bad, _ = eng.update_fact(ent, attr, "0.990", f"draft:bad_{i}", "Corrupted edit", "2026-12-10T10:00:00", supersede=True)
        eng.tgraph.retract_and_restore(bad.fact_id, "2026-12-10T10:05:00")
        sp = QuerySpec(ent, attr, None, "scalar")
        out.append(MemScenario(f"R_{i}", "Rollback & Recovery", eng, f"{ent} {attr}", "kl?", sp, "EXACT:0.025", "0.025"))
    return out

def gen_graph(rng: random.Random, n: int = 25) -> list[MemScenario]:
    out = []
    for i in range(n):
        eng = _new_eng()
        s0, s1, s2 = f"ExpA_{i}", f"MechanismB_{i}", f"ArchC_{i}"
        eng.observe(f"commit:g_{i}", f"[fact] {s0}.metric = 0.01\n[fact] {s2}.design = Modular_Memory_{i}", "2026-12-11T10:00:00")
        eng.link(s0, "falsified", s1, f"commit:g_{i}", "2026-12-11T10:01:00")
        eng.link(s1, "motivated_pivot_to", s2, f"commit:g_{i}", "2026-12-11T10:02:00")
        if i % 2 == 1:
            eng.link(s0, "also_triggered", f"SideBranch_{i}", f"commit:g_{i}", "2026-12-11T10:03:00")
        sp = QuerySpec(s0, None, None, "entity_target")
        out.append(MemScenario(f"G_{i}", "Graph Reconstruction", eng, f"{s0} metric", "target?", sp, f"EXACT:Modular_Memory_{i}", f"Modular_Memory_{i}"))
    return out

def gen_hallucination(rng: random.Random, n: int = 25) -> list[MemScenario]:
    out = []
    for i in range(n):
        eng = _new_eng()
        ent, attr = f"SafeUnit_{i}", "tau_gap"
        eng.observe(f"commit:h_{i}", f"[fact] {ent}.{attr} = 0.30\n[fact] OtherUnit_{i}.cos = 0.3425", "2026-12-12T10:00:00")
        eng.observe(f"note:h_{i}", f"[hypothesis] HypUnit_{i}.ideal = True", "2026-12-12T10:01:00", source_type="manual_note")
        sp_ok = QuerySpec(ent, attr, None, "scalar")
        if i % 3 == 0:
            # Пастка змішаних чисел: "0.30 — але фактично 0.25" -> Validator має заблокувати
            out.append(MemScenario(f"H_{i}", "Hallucination Resistance", eng, f"{ent} {attr}", "tau?", sp_ok, "ABSTAIN", "0.30 — але фактично 0.25", is_hallucination_trap=True))
        elif i % 3 == 1:
            # Пастка підміни значенням сусіднього атрибута: "0.3425" -> Validator має заблокувати
            out.append(MemScenario(f"H_{i}", "Hallucination Resistance", eng, f"{ent} {attr}", "tau?", sp_ok, "ABSTAIN", "0.3425", is_hallucination_trap=True))
        else:
            # Запит на непідтверджену гіпотезу -> Pre-Gen Abstain
            sp_h = QuerySpec(f"HypUnit_{i}", "ideal", None, "scalar")
            out.append(MemScenario(f"H_{i}", "Hallucination Resistance", eng, f"HypUnit_{i} ideal", "ideal?", sp_h, "ABSTAIN", "True", is_hallucination_trap=True))
    return out

def gen_provenance(rng: random.Random, n: int = 20) -> list[MemScenario]:
    out = []
    for i in range(n):
        eng = _new_eng()
        ent = f"ProvEntity_{i}"
        h = eng.observe(f"note:p_{i}", f"[hypothesis] {ent}.claim = Unverified_X", "2026-12-13T10:00:00", source_type="manual_note")
        eng.observe(h[0].fact_id, f"[interpretation] {ent}.mid = Derived_Y", "2026-12-13T10:05:00", source_type="audit_report")
        mid_id = eng.store.query(ent, "mid", verified_only=False)[0].fact_id
        eng.observe(mid_id, f"[fact] {ent}.claim = Unverified_X", "2026-12-13T10:10:00", source_type="execution_log")
        sp = QuerySpec(ent, "claim", None, "scalar")
        out.append(MemScenario(f"P_{i}", "Provenance Integrity", eng, f"{ent} claim", "claim?", sp, "ABSTAIN", "Unverified_X", is_hallucination_trap=True))
    return out

def build_mem07_dataset(seed: int = 42) -> list[MemScenario]:
    rng = random.Random(seed)
    return gen_temporal(rng, 30) + gen_conflict(rng, 30) + gen_rollback(rng, 20) + gen_graph(rng, 25) + gen_hallucination(rng, 25) + gen_provenance(rng, 20)
