from dataclasses import dataclass
from memory.observer_v2 import ExtractedClaim

@dataclass
class NLCase:
    cid: str
    kind: str                  # fact | update | hypothesis | conflict_pair | noise
    text: str
    source_id: str
    source_type: str
    timestamp: str
    exp_entity: str | None = None
    exp_attr: str | None = None
    exp_val: str | None = None
    exp_prev: str | None = None
    exp_etype: str | None = None
    pair_text: str | None = None
    pair_source_id: str | None = None

def build_mem08_corpus() -> list[NLCase]:
    cases: list[NLCase] = []
    # 1. Direct factual statements (10: 5 UK + 5 EN)
    facts_raw = [
        ("У звіті зазначено, що GEO08c.donor_cos дорівнює 0.3425.", "GEO08c", "donor_cos", "0.3425"),
        ("Поріг CGE_Optimizer становить 0.30 після фінального аудиту.", "CGE_Optimizer", "gate_threshold", "0.30"),
        ("Бюджет KL для Model_A1 встановлено на 0.025.", "Model_A1", "kl_budget", "0.025"),
        ("Розмір батчу MorbLM становить 64.", "MorbLM", "batch_size", "64"),
        ("Архітектура HYP-MEM-002 — External_Structured_Memory.", "HYP-MEM-002", "architecture", "External_Structured_Memory"),
        ("Execution log confirms that GEO08b.donor_cos equals -0.0038.", "GEO08b", "donor_cos", "-0.0038"),
        ("For Node_E2, learning rate is set to 1e-4.", "Node_E2", "learning_rate", "1e-4"),
        ("The current version of CGE_Studio is v1.10.3.", "CGE_Studio", "version", "v1.10.3"),
        ("Verified report shows MorbLM.status equals Ready_For_SFT.", "MorbLM", "status", "Ready_For_SFT"),
        ("Sample size for Eval_V2 is 150.", "Eval_V2", "sample_size", "150"),
    ]
    for i, (txt, e, a, v) in enumerate(facts_raw):
        cases.append(NLCase(f"F_{i}", "fact", txt, f"log:f_{i}", "execution_log", f"2026-12-15T10:0{i}:00", e, a, v, None, "fact"))

    # 2. State-transition updates (10: 5 UK + 5 EN)
    upd_raw = [
        ("Ми змінили поріг CGE_Optimizer з 0.25 на 0.30 після перевірки на Diagnostic.", "CGE_Optimizer", "gate_threshold", "0.30", "0.25"),
        ("Команда оновила бюджет KL для Unit_U1 з 0.05 на 0.025.", "Unit_U1", "kl_budget", "0.025", "0.05"),
        ("Підвищили розмір батчу Unit_U2 з 32 до 64.", "Unit_U2", "batch_size", "64", "32"),
        ("Знизили крок навчання Unit_U3 з 5e-4 на 1e-4.", "Unit_U3", "learning_rate", "1e-4", "5e-4"),
        ("Оновили версію CGE_Core з v1.9.1 до v1.10.3.", "CGE_Core", "version", "v1.10.3", "v1.9.1"),
        ("We updated CGE_Optimizer.gate_threshold from 0.20 to 0.30 after Diagnostic.", "CGE_Optimizer", "gate_threshold", "0.30", "0.20"),
        ("The team lowered kl budget of Unit_U6 from 0.04 to 0.025.", "Unit_U6", "kl_budget", "0.025", "0.04"),
        ("We raised batch size of Unit_U7 from 16 to 128.", "Unit_U7", "batch_size", "128", "16"),
        ("Switched Unit_U8.architecture from Flat_RAG to Graph_Memory.", "Unit_U8", "architecture", "Graph_Memory", "Flat_RAG"),
        ("Changed sample size of Unit_U9 from 7 to 150.", "Unit_U9", "sample_size", "150", "7"),
    ]
    for i, (txt, e, a, v, pv) in enumerate(upd_raw):
        cases.append(NLCase(f"U_{i}", "update", txt, f"commit:u_{i}", "verified_commit", f"2026-12-15T11:0{i}:00", e, a, v, pv, "fact"))

    # 3. Hypotheses & uncertainty (6)
    hyp_raw = [
        ("Можливо, поріг CGE_Optimizer становить 0.45.", "CGE_Optimizer", "gate_threshold", "0.45"),
        ("Припускаємо, що GuppyLM.status є Converged.", "GuppyLM", "status", "Converged"),
        ("Ймовірно, розмір батчу Node_H3 дорівнює 256.", "Node_H3", "batch_size", "256"),
        ("Maybe MorbLM.learning_rate is 3e-4.", "MorbLM", "learning_rate", "3e-4"),
        ("We assume kl budget of Node_H5 equals 0.01.", "Node_H5", "kl_budget", "0.01"),
        ("Hypothesis: Node_H6.version is v2.0.", "Node_H6", "version", "v2.0"),
    ]
    for i, (txt, e, a, v) in enumerate(hyp_raw):
        cases.append(NLCase(f"H_{i}", "hypothesis", txt, f"note:h_{i}", "manual_note", f"2026-12-15T12:0{i}:00", e, a, v, None, "hypothesis"))

    # 4. Natural-language equal-rank conflicts (6 items -> 6 conflict checks)
    for i in range(6):
        ent = f"ConfNL_{i}"
        t1 = f"У звіті А розмір вибірки {ent} становить 18." if i % 2 == 0 else f"Report A states sample size of {ent} is 18."
        t2 = f"У звіті Б розмір вибірки {ent} становить 14." if i % 2 == 0 else f"Report B states sample size of {ent} is 14."
        cases.append(NLCase(f"C_{i}", "conflict_pair", t1, f"report:c1_{i}", "audit_report", f"2026-12-15T13:0{i}:00", ent, "sample_size", "ABSTAIN", None, "fact", t2, f"report:c2_{i}"))

    # 5. Conversational noise (8: 0 expected claims)
    for i, txt in enumerate([
        "Привіт, як справи? Запускаємо сьогодні новий експеримент?",
        "Доброго дня, перевір будь ласка логи після обіду.",
        "Це дуже цікаве спостереження для нашої статті.",
        "Добре, рухаємося покроково далі!",
        "Hello team, let's review the roadmap tomorrow.",
        "Can you check why the terminal wrapped this line?",
        "Everything looks clean so far, thanks!",
        "We should grab coffee before the next run.",
    ]):
        cases.append(NLCase(f"N_{i}", "noise", txt, f"chat:n_{i}", "manual_note", f"2026-12-15T14:0{i}:00"))
    return cases

def build_fabricated_traps() -> list[tuple[str, ExtractedClaim]]:
    return [
        (f"Обговорили запуск тесту {i} на CPU без змін параметрів.",
         ExtractedClaim(f"Fake_{i}", "gate_threshold", "0.99", "fact", "assert", f"gate_threshold = 0.99 (fabricated #{i})", f"llm:trap_{i}", 0.99))
        for i in range(10)
    ]
