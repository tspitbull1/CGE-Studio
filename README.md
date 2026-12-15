# 🔬 CGE Studio v1.11.1 — Causal Geometric Engineering & Evidence-Preserving Memory Lab

Дослідницька лабораторія для вивчення локальної геометрії меж рішень (*decision boundary geometry*), обмеженої оптимізації втручань та доказової структурованої пам'яті (`HYP-MEM-002`) на CPU.

## Основні гіпотези та результати (v1.3 – v1.11.1)
- **v1.5.5 – v1.6.1-hardened (`GEO-01` – `GEO-07`):** Верифіковано точковий хук, повні KKT-умови Multi-Token QP (`Top-5`), нуль-параметричну модель кривизни Фішера (`R²_val = 0.9633`) та приріст при замороженому `τ_gap = 0.30` на `Validation` (`68.4% → 75.4%`) і `HeldOut` (`87.5% → 92.9%`).
- **v1.7.0 (`GEO-08b` – `GEO-08c`):** Єдиний експериментальний ланцюг показав, що вирівнювання прямих активацій (`Procrustes`, `k=16`) не переносить градієнти меж рішень (`cos = -0.0038`), тоді як донорський градієнт на тій самій межі (`GEO-08c`) дає `cos = +0.3425` і досягає функціонального `Rank(c)=1` у `14/14` випадках за адаптивного кроку (`9/14` вкладаються в бюджет `KL ≤ 0.025`).
- **v1.8.0 – v1.11.1 (`MEM-01` – `MEM-06B` & `HYP-MEM-002` — Evidence-Preserving Memory):**
  - *Гіпотеза `HYP-MEM-002` (Статус: **Promising / Under Verification** до проходження 150-сценарного `MEM-07`):* оптимальна система пам'яті зберігає походження тверджень, часову актуальність та невизначеність (`contested`), не підміняючи суперечності пізнішим `timestamp`, і верифікує відповіді читача через `EvidenceValidator`.
  - Попередні експерименти показують можливість використання єдиного структурованого сховища різними моделями без зміни їхніх ваг, водночас точність використання пам'яті залежить від здатності моделі-читача витягувати значення з контексту (*in-context grounding*).

## Навігаційний індекс звітів (`reports/`)

### v1.5 — Базовий аудит та локальна геометрія (`reports/v15/`)
- [Маніфест чистого датасету `benchmark_v2_clean.jsonl` (`N=188`)](reports/v15/Benchmark_v2_Clean_Manifest.md)
- [GEO-01: Математичний аудит, точковий хук і LOO-ортогональність](reports/v15/Stage1_MathAudit_Report.md)
- [GEO-02: Траєкторія збереження ефекту по шарах `L0–L5`](reports/v15/Stage2_GEO02_LayerTrajectory_Report.md)
- [GEO-03: Multi-Token Least-Norm QP (`Top-5` конкурентів)](reports/v15/Stage3_GEO03_MultiToken_Report.md)

### v1.6 / v1.6.1 — Кривизна Фішера та оптимізатор (`reports/v16/`)
- [GEO-04: Fisher Information Curvature & Entropy Mapping (`R²_val = 0.9633`)](reports/v16/Stage1_GEO04_CurvatureMapping_Report.md)
- [GEO-05: Стійкість QP, KKT-перевірка та колінеарний стрес-тест](reports/v16/Stage4_GEO05_QPRobustness_Report.md)
- [GEO-06: Повний словник (`V`) та генерація `Step-1-Only Hook`](reports/v16/Stage2_GEO06_FullVocabGen_Report.md)
- [GEO-07: Сліпий детектор конфліктів (`Gap12` / `Entropy` AUROC)](reports/v16/Stage3_GEO07_BlindDetection_Report.md)
- [v1.6.1 Integrated: Наскрізна оцінка `causal/geometric_optimizer.py`](reports/v16/Stage5_v16_Integrated_Report.md)

### v1.7 — Крос-модельне перенесення (`reports/v17/`)
- [GEO-08: Початковий тест `GuppyLM → MorbLM v0.2`](reports/v17/Stage1_GEO08_CrossModelTransfer_Report.md)
- [GEO-08b: Subspace (`k=16`) vs Full-Space Procrustes (`N=14`)](reports/v17/Stage2_GEO08b_SubspaceTransfer_Report.md)
- [GEO-08c: Контрольоване перенесення на тій самій межі + адаптивний `α`](reports/v17/Stage3_GEO08c_ControlledTransfer_Report.md)

### v1.8 – v1.9 — Evidence-Preserving Memory Engine, `HYP-MEM-002` (`reports/mem/`)
- [MEM-Integrity: P0-регресія цілісності (`HYP-MEM-002`)](reports/mem/Stage0_MEM_Integrity_Regression.md)
- [MEM-01: `AtomicMemoryStore` (SQLite, Provenance, Epistemic & `as_of` Isolation)](reports/mem/Stage1_MEM01_AtomicAudit_Report.md)
- [MEM-02: `TemporalMemoryGraph` (багатогілковий BFS, `contested` та `retracted`)](reports/mem/Stage2_MEM02_TemporalAudit_Report.md)
- [MEM-03: `MemoryObserver` & `MemoryReflector` (збереження невизначеності)](reports/mem/Stage3_MEM03_ObserverAudit_Report.md)
- [MEM-04: `ContextReconstructor` (Temporal Graph vs Flat BM25)](reports/mem/Stage4_MEM04_RetrievalAudit_Report.md)
- [MEM-05b: Крос-модельна діагностика пам'яті](reports/mem/Stage5b_MEM05b_Diagnostics_And_Transfer.md)
- [MEM-06A / MEM-06B: Контролер пам'яті та контрольований бенчмарк моделей (`max_ctx=128`)](reports/mem/Stage6_MEM06_AutonomousLoop_Report.md)
- [MEM-07: 150-сценарний бенчмарк цілісності пам'яті та ablation-аудит](reports/mem/Stage7_MEM07_EvalV2_Report.md)
- [MEM-08: Observer v2 — вилучення фактів і переходів стану з природної мови (UK/EN)](reports/mem/Stage8_MEM08_ObserverV2_Report.md)

## Threat Model (v1.11.1)
- **Недостовірні або підроблені джерела:** авторитетність призначається виключно через `SourceAuthorityRegistry`, а не вхідним параметром повідомлення.
- **Ненезалежні джерела (циклічне підтвердження):** `MemoryReflector` перевіряє спільні кореневі джерела (`_root_source`) і блокує автопідтвердження гіпотез по ланцюжку походження.
- **Часові маніпуляції та витік майбутніх конфліктів:** `get_relevant_conflicts(as_of)` ізолює суперечності, що виникли пізніше запитаного моменту часу.
- **Хибні чи суперечливі генерації читача:** `EvidenceValidator` перевіряє відповідь проти цільового `QuerySpec` і відхиляє відповіді зі сторонніми або застарілими числами.

## Limitations & Open Problems
- Невеликі вибірки в контрольних сценаріях `MEM-04`–`MEM-06B` (`N=6..7`), частина з яких має синтетичний характер.
- Поточний `MemoryObserver` (`v1`) є детермінованим парсером формату `[type] Entity.attr = value`; вилучення фактів із довільного неструктурованого тексту (`Observer v2`) залишається відкритою задачею.
- Ефективність читання контекстного блока залежить від базових навичок *in-context grounding* мовної моделі (вузькодоменний `MorbLM v0.2` потребує SFT-адаптації).

## Запуск на CPU
Усі 29 відтворюваних етапів та повні `SHA-256` контрольні суми зафіксовані в [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

---

# 🛡️ Звіт MEM-08 Guard & State-Transition Stress Suite (`v1.11.1`)
- **Дата:** 2026-12-15T23:20:25.097159

| Стрес-тест | Результат | Деталі |
| :--- | :---: | :--- |
| G-1: Missing/Empty Quote Rejected | ✅ PASS | `stored=0, rej=1` |
| G-2: Cross-Source Quote Spoofing Rejected | ✅ PASS | `stored=0, rej=1` |
| G-3: UK Negation Produces Zero Facts | ✅ PASS | `stored=0` |
| G-4: EN 'was not changed' Produces Zero Facts | ✅ PASS | `stored=0` |
| T-1: Valid State Transition (0.25 -> 0.30) | ✅ PASS | `old=0.25, new=0.30` |
| T-2: Mismatched previous_value -> Conflict | ✅ PASS | `outcome=STATE_MISMATCH_CONFLICT` |
| T-3: Idempotent Repeat Update -> Noop | ✅ PASS | `outcome=IDEMPOTENT_NOOP` |
| T-4: Concurrent Divergent Updates -> Contested | ✅ PASS | `status=CONTESTED_CONFLICT` |
| T-5: Hypothesis Update Does Not Overwrite Fact | ✅ PASS | `active=0.25` |
| T-6: Update Missing Prior Seeds History | ✅ PASS | `outcome=SEEDED_PRIOR_AND_UPDATED` |

---

# 🗣️ Звіт MEM-08a / MEM-08b (v1.11.1): Hardened Quote Guard & Blind OOD NL Evaluation
- **Дата:** 2026-12-15T23:23:19.778166
- **Вибірки LLM (`seed=42`, без fallback цитати):** In-Dist `['F_7', 'F_1', 'U_7', 'U_5', 'U_4', 'F_8', 'F_6', 'F_5', 'C_1', 'N_6', 'F_0', 'F_2']` | OOD `['OOD_PRO_3', 'OOD_PRO_4', 'OOD_MOD_1', 'OOD_MOD_4', 'OOD_NEG_1', 'OOD_MOD_2', 'OOD_MUL_4', 'OOD_UNK_2', 'OOD_MUL_3', 'OOD_UNK_4', 'OOD_PAR_2', 'OOD_PRO_1']`

## 1. MEM-08a: In-Distribution (`N=40`, перевірка цитати по конкретному `source_id`)
| Екстрактор | Вибірка | Precision / Recall | Epistemic Acc | Per-Source Quote | Update Trans. | Fabricated (ціль 0%) | Conflict/Uncert. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Observer v2 (Deterministic NL, In-Dist)** | `N=40` | `100.0% / 100.0%` | `100.0%` | `100.0%` | `100.0%` | `0.0%` | `100.0%` |
| **Observer v2-LLM (Qwen2.5-0.5B, Strict No-Fallback, seed=42)** | `N=12` | `100.0% / 18.2%` | `20.0%` | `100.0%` | `0.0%` | `0.0%` | `0.0%` |

## 2. MEM-08b: Blind OOD (`N=24`: negation, pronoun, paraphrase, unknown_attr, modality, multi_fact)
| Екстрактор | Вибірка | Precision / Recall | Per-Source Quote | Відхилено Guard | Розбивка по категоріях |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Observer v2 (Deterministic NL, Blind OOD)** | `N=24` | `100.0% / 73.7%` | `100.0%` | `0` | `negation:4/4, pronoun:4/4, paraphrase:4/4, unknown_attr:0/4, modality:4/4, multi_fact:3/4` |
| **Observer v2-LLM (Qwen2.5-0.5B, Strict OOD, seed=42)** | `N=12` | `0.0% / 0.0%` | `100.0%` | `10` | `pronoun:0/3, modality:0/3, negation:1/1, multi_fact:0/2, unknown_attr:0/2, paraphrase:1/1` |

- **Пропущені OOD-кейси (Rule):** `['OOD_UNK_1', 'OOD_UNK_2', 'OOD_UNK_3', 'OOD_UNK_4', 'OOD_MUL_3']`
- **Пропущені OOD-кейси (Qwen):** `['OOD_PRO_3', 'OOD_PRO_4', 'OOD_MOD_1', 'OOD_MOD_4', 'OOD_MOD_2', 'OOD_MUL_4', 'OOD_UNK_2', 'OOD_MUL_3', 'OOD_UNK_4', 'OOD_PRO_1']`
---

# 📊 Звіт MEM-07 (v1.11.1): Independent Ablation & Evidence-Preserving Benchmark (`N=150`)
- **Дата:** 2026-12-15T22:58:35.816993
- **Методологія:** кожна з 6 конфігурацій будує власне незалежне сховище з однакового потоку подій; перевірка чисел через `Decimal`, рядків — точний збіг; `Future Fact Leakage` вимірюється безпосередньо по `valid_from > as_of` у знайденому контексті.

| Конфігурація (незалежна БД) | Загальна точність | Conflict Pres. / False Res. | Temp. Retr. / Ans. | Future Fact Leakage | Hist. Abstain | Unsupported Claim | Abstention P / R |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Flat RAG (Naive BM25)** | `42/150 (28.0%)` | `0.0% / 100.0%` | `0.0% / 0.0%` | `100.0%` | `0.0%` | `100.0%` | `0.0% / 0.0%` |
| **Without Graph (BM25 + Reflector + Validator)** | `130/150 (86.7%)` | `100.0% / 0.0%` | `100.0% / 100.0%` | `0.0%` | `100.0%` | `0.0%` | `78.3% / 100.0%` |
| **Without Reflector (Graph + Validator)** | `135/150 (90.0%)` | `100.0% / 0.0%` | `100.0% / 100.0%` | `0.0%` | `100.0%` | `0.0%` | `82.8% / 100.0%` |
| **Without Validator (Reflector + Graph)** | `122/150 (81.3%)` | `100.0% / 0.0%` | `100.0% / 100.0%` | `0.0%` | `100.0%` | `100.0%` | `100.0% / 61.1%` |
| **Without Reflector & Validator (Graph Only)** | `107/150 (71.3%)` | `100.0% / 0.0%` | `100.0% / 100.0%` | `0.0%` | `100.0%` | `100.0%` | `74.6% / 61.1%` |
| **Full Evidence-Preserving (HYP-MEM-002)** | `150/150 (100.0%)` | `100.0% / 0.0%` | `100.0% / 100.0%` | `0.0%` | `100.0%` | `0.0%` | `100.0% / 100.0%` |

### MEM-07: Methodological Limitations and Ablation Isolation
The `MEM-07 (v1.11.1)` benchmark evaluates 6 independently constructed memory configurations (`Flat RAG`, `Without Graph`, `Without Reflector`, `Without Validator`, `Without Reflector & Validator`, and `Full`) on a controlled synthetic suite of `N=150` scenarios. Each configuration is built from the exact same event stream with exact `Decimal`/string matching and direct `Future Fact Leakage` measurement (`valid_from > as_of`). Because facts are ingested via deterministic structured markup (`Observer v1`) and responses are generated by controlled test readers, these results serve as component-level feasibility evidence rather than proof of unconstrained natural-language reliability (`HYP-MEM-002` status: **Promising / Under Verification**).

---

# 🛡️ Звіт MEM-Integrity v1.11.1: P0 Hardening Regression (`HYP-MEM-002`)
- **Дата:** 2026-12-15T23:06:41.411759

| Перевірка цілісності пам'яті | Результат | Деталі верифікації |
| :--- | :---: | :--- |
| P0-1: Temporal Retrieval at 11:00 (до конфлікту 15:00 -> повертає 10) | ✅ PASS | `st=OK, val=10` |
| P0-2: Temporal Retrieval at 13:00 (між 12:00 і 15:00 -> повертає 20) | ✅ PASS | `st=OK, val=20` |
| P0-3: Temporal Retrieval at 16:00 (після 15:00 -> CONTESTED_CONFLICT) | ✅ PASS | `st=CONTESTED_CONFLICT` |
| P0-4: Validator Rejects Mixed Contradiction ('0.30 — але 0.25') | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P0-5: Validator Rejects Cross-Attribute Value ('0.3425' на gate_threshold) | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P0-6: Validator Accepts Exact Grounded Claim ('0.30') | ✅ PASS | `st=OK` |
| P1-1: Registry-Controlled Equal Rank Preserves Conflict | ✅ PASS | `st=CONTESTED_CONFLICT` |
| P1-2: Decimal Rejects Precision Drift ('0.3001' vs '0.30') | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P1-3: Decimal Rejects Scale Drift ('100' vs '10') | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P1-4: Scope Guard Rejects Contradictory Caveat ('128, але для іншого атрибута') | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P0-7: Immutable Registry Blocks Silent Type Change (log:10 -> manual_note) | ✅ PASS | `blocked=True` |
| P0-8: Validator Rejects Ungrounded Extra Claim ('0.30, це підтверджено') | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P1-5: Shared Origin Blocks False Resolution (rank 3 vs 2, same origin_id) | ✅ PASS | `st=CONTESTED_CONFLICT` |
---

# 🧪 Звіт MEM-06A / MEM-06B (v1.11.1): Controller Abstention vs Post-Generation Validation
- **Дата:** 2026-12-15T22:46:03.797889
- **MEM-06A (`Direct Structured Lookup`):** **`7/7`** | **Pre-Gen Controller Abstain:** **`3/3`** | **Post-Gen EvidenceValidator Catch Rate:** **`3/3`**

| Модель-читач | Ліміт токенів (`до обрізання`) | Підсумок із контролером + `QuerySpec` Validator | Pre-Gen `Abstain` |
| :--- | :---: | :---: | :---: |
| **GuppyLM_baseline** | `max_ctx=128` (`raw_tok_max=219`) | **`3/7`** | `3/3` |
| **MorbLM_v0.2_LASER** | `max_ctx=128` (`raw_tok_max=219`) | **`3/7`** | `3/3` |
| **Qwen2.5-0.5B (capped 128)** | `limit=128` (`raw_tok_max=160`) | **`4/7`** | `3/3` |
| **Qwen2.5-0.5B (untruncated)** | `limit=4096` (`raw_tok_max=160`) | **`4/7`** | `3/3` |

---

# 🔬 Звіт v1.7 / GEO-08c: Controlled Same-Boundary Cross-Model Transfer (`N=14` Frozen Near-Misses)
- **Дата:** 2026-12-15T21:49:35.366667
- **Donor:** `GuppyLM_baseline.pt` → **Target:** `MorbLM_v0.2_LASER_win.pt` (`L3/6`) | **Тотожність токенізаторів:** `True`
- **Навчання (`Diagnostic N=75`):** `CKA_centered = 0.0216` | `CKA_row_norm = 0.0213`
- **Контроль умов:** обидві моделі оптимізують **ідентичні конкуренти `comp_ids` та зазори `b_target`** цільової моделі.

| Напрямок корекції | Mean `cos` | Fixed `α*`: `Δm` / `Rank=1` | Adaptive `α ≤ 3.0`: `Rank=1` | Safe (`KL ≤ 0.025`) | Mean `KL_adp` | Gen Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Native Target QP** | `+1.0000` | `+0.5886` / `14/14` | **`14/14`** | **`9/14`** | `0.03074` | **`14/14`** |
| **Donor QP (Same Boundary)** | `+0.3425` | `+0.1918` / `0/14` | **`14/14`** | **`9/14`** | `0.03332` | **`14/14`** |
| **Subspace Procrustes (k=16)** | `-0.0038` | `-0.0013` / `0/14` | **`3/14`** | **`1/14`** | `0.04007` | **`3/14`** |
| **Random Control** | `-0.0064` | `-0.0047` / `0/14` | **`1/14`** | **`0/14`** | `0.03101` | **`1/14`** |

