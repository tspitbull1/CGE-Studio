# Stage 14–15 Research Plan — Portable Program Induction & Predictive Representation Geometry

**Головне дослідницьке питання:**
> Чи можна отримувати нові функціональні можливості мовної моделі шляхом відкриття, вилучення, реконструкції та композиції компактних нейронних структур без зміни її базових ваг?

**Обов'язкові критерії (Passport v2):**
- Незмінність базових ваг (`SHA-256` до/після).
- Незалежність `Blind` (жодного підбору гіперпараметрів на `Blind`).
- Мінімум **3 незалежні seed** для статистичної повторюваності.
- Контролі: `random`, `matched-parameter`, `matched-compute`.
- Перевірка побічного впливу на попередні здібності (`stage2_v1`).

---

## Stage 14 — Portable Program Induction (PPI)

| Під-етап | Скрипт / Звіт | Мета та протокол | PASS / FAIL Gate |
|---|---|---|---|
| **Stage 14.0** Reproducibility & Multi-Seed Audit | `scripts/run_stage14_0_reproducibility_audit.py`<br>`reports/stage14_0_audit.json` | Перевірка `IWS-07`, `IWS-08`, `FGL-08` на 3 незалежних seed (`202612`, `202677`, `202699`), аудит витоків `train ∩ blind == ∅`, `SHA-256` базових чекпоїнтів. | `leakage == 0`, `IWS-08 mean == 1.0`, `FGL-08 mean >= 0.88`, `std <= 0.05`. |
| **Stage 14.1** iWSP Generalization (`PPI-01`) | `scripts/run_stage14_1_iwsp_generalization.py`<br>`reports/stage14_1_iwsp_generalization.json` | Нові операції поза базовим набором (`min`, `clamp`, `threshold`, `abs_diff`). Порівняння: ручні ваги vs автоматична оптимізація vs `AdamW` vs random vs символічний контроль. | Авто-вилучена мережа дає `>= 98%` на 10× OOD із `<= 32` params. |
| **Stage 14.2** Automatic Feature-to-Organ Extraction (`PPI-02`) | `scripts/run_stage14_2_feature_to_organ.py`<br>`reports/stage14_2_feature_to_organ.json` | Автоматичне перетворення знайдених SAE-фіч (`FGL-02/08`) на автономний компактний орган (дистиляція/проєкція підпростору) без ручного запису матриць. | Авто-орган переважає `matched-parameter` random control на `>= +10 п.п.` на 3 seed. |
| **Stage 14.3** Cross-Model Socket Transfer (`PPI-03`) | `scripts/run_stage14_3_cross_model_transfer.py`<br>`reports/stage14_3_cross_model_transfer.json` | Перенесення `GuppyLM → MorbLM → Qwen2.5-0.5B` через Procrustes / CKA / Activation Anchors / Socket. Оцінка строго за поведінкою на незалежному `Blind`. | Позитивний transfer gain проти `Socket-only` на 3-й незалежній архітектурі. |
| **Stage 14.4** Autonomous Organ Compiler (`PPI-04`) | `scripts/run_stage14_4_organ_compiler.py` | End-to-end цикл: пошук фічі → причинний тест → екстракція органу → текстова специфікація → SHA-256 реконструкція → перевірка на `Blind`. | Повний цикл проходить без ручного втручання хоча б для 2 функцій. |

---

## Stage 15 — Predictive Representation Geometry (JEPA-inspired)

- **Гіпотеза `PRH-001` (Semantic View Invariance):** різні формулювання одного змісту (`Good-view`) мають зближуватися в латентному просторі, зберігаючи чітке розділення від семантично протилежних тверджень (`Bad-view`) та коректний перехід до `Next-view`.
- **Метрики:** `CKA`, `Procrustes error`, `Cosine(Good) - Cosine(Bad)` (Discriminability margin), та поведінкова точність на `Blind`.
- **PASS Gate:** `Discriminability margin > 0.15` на 3 seed без колапсу представлень.
