from dataclasses import dataclass, field

@dataclass
class OODCase:
    cid: str
    category: str              # negation | pronoun | paraphrase | unknown_attr | modality | multi_fact
    text: str
    source_id: str
    source_type: str
    timestamp: str
    expected: list[tuple[str, str, str, str]] = field(default_factory=list)  # (entity, attr, val, etype)

def build_ood_corpus() -> list[OODCase]:
    raw = [
        # 1. Заперечення (0 очікуваних фактів)
        ("OOD_NEG_1", "negation", "Поріг CGE_Optimizer не змінювали на 0.30 під час прогону.", []),
        ("OOD_NEG_2", "negation", "The kl_budget of Model_X1 was not changed to 0.50.", []),
        ("OOD_NEG_3", "negation", "Розмір батчу MorbLM не дорівнює 512.", []),
        ("OOD_NEG_4", "negation", "GEO08c.donor_cos is not 0.99.", []),
        # 2. Займенники / кореференція між реченнями
        ("OOD_PRO_1", "pronoun", "Протестували CGE_Optimizer на Diagnostic. Його поріг знизили з 0.30 до 0.22.", [("CGE_Optimizer", "gate_threshold", "0.22", "fact")]),
        ("OOD_PRO_2", "pronoun", "Перевірили Model_P2 вранці. Її розмір батчу становить 128.", [("Model_P2", "batch_size", "128", "fact")]),
        ("OOD_PRO_3", "pronoun", "We audited Unit_P3 yesterday. Its learning rate changed from 1e-3 to 5e-4.", [("Unit_P3", "learning_rate", "5e-4", "fact")]),
        ("OOD_PRO_4", "pronoun", "Node_P4 passed stress testing. Its kl_budget is 0.015.", [("Node_P4", "kl_budget", "0.015", "fact")]),
        # 3. Нечітке перефразування без точних значень (0 фактів)
        ("OOD_PAR_1", "paraphrase", "Після оптимізації значення порогу CGE_Optimizer стало нижчим.", []),
        ("OOD_PAR_2", "paraphrase", "Розмір батчу MorbLM суттєво зріс у новому експерименті.", []),
        ("OOD_PAR_3", "paraphrase", "The learning rate of Node_V3 became much smaller after tuning.", []),
        ("OOD_PAR_4", "paraphrase", "Performance of Unit_V4 improved noticeably over baseline.", []),
        # 4. Невідомі атрибути поза словником ATTR_ALIASES
        ("OOD_UNK_1", "unknown_attr", "Коефіцієнт стабілізації Node_K1 дорівнює 0.8.", [("Node_K1", "stabilization_coefficient", "0.8", "fact")]),
        ("OOD_UNK_2", "unknown_attr", "Температура генерації MorbLM становить 0.7.", [("MorbLM", "temperature", "0.7", "fact")]),
        ("OOD_UNK_3", "unknown_attr", "The stabilization coefficient of Node_K3 is 0.85.", [("Node_K3", "stabilization_coefficient", "0.85", "fact")]),
        ("OOD_UNK_4", "unknown_attr", "Dropout probability for Model_K4 equals 0.15.", [("Model_K4", "dropout_probability", "0.15", "fact")]),
        # 5. Модальність / припущення (має бути hypothesis, не fact)
        ("OOD_MOD_1", "modality", "Мабуть, поріг CGE_Optimizer змінили з 0.30 на 0.35.", [("CGE_Optimizer", "gate_threshold", "0.35", "hypothesis")]),
        ("OOD_MOD_2", "modality", "Схоже, розмір батчу Node_M2 становить 96.", [("Node_M2", "batch_size", "96", "hypothesis")]),
        ("OOD_MOD_3", "modality", "Perhaps kl_budget of Unit_M3 is 0.02.", [("Unit_M3", "kl_budget", "0.02", "hypothesis")]),
        ("OOD_MOD_4", "modality", "It seems Model_M4.version was updated from v1.0 to v1.1.", [("Model_M4", "version", "v1.1", "hypothesis")]),
        # 6. Складені багатофактні речення
        ("OOD_MUL_1", "multi_fact", "Поріг CGE_Optimizer змінили з 0.25 на 0.30, але бюджет KL залишили старим.", [("CGE_Optimizer", "gate_threshold", "0.30", "fact")]),
        ("OOD_MUL_2", "multi_fact", "Для Node_C2 розмір батчу становить 64, а крок навчання дорівнює 2e-4.", [("Node_C2", "batch_size", "64", "fact"), ("Node_C2", "learning_rate", "2e-4", "fact")]),
        ("OOD_MUL_3", "multi_fact", "Changed Model_C3.gate_threshold from 0.20 to 0.28 and set Model_C3.kl_budget to 0.025.", [("Model_C3", "gate_threshold", "0.28", "fact"), ("Model_C3", "kl_budget", "0.025", "fact")]),
        ("OOD_MUL_4", "multi_fact", "Unit_C4.batch_size is 32; Unit_C4.sample_size is 150.", [("Unit_C4", "batch_size", "32", "fact"), ("Unit_C4", "sample_size", "150", "fact")]),
    ]
    return [OODCase(cid, cat, txt, f"ood:{cid}", "execution_log" if cat != "modality" else "manual_note", f"2026-12-15T16:{i:02d}:00", exp) for i, (cid, cat, txt, exp) in enumerate(raw)]
