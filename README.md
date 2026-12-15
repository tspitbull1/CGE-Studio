# 🔬 CGE Studio v1.9.1 — Causal Geometric Engineering & Evidence-Preserving Memory Lab

Дослідницька лабораторія для вивчення локальної геометрії меж рішень (*decision boundary geometry*), обмеженої оптимізації втручань та доказової структурованої пам'яті (`HYP-MEM-002`) на CPU.

## Основні гіпотези та результати (v1.3 – v1.9.1)
- **v1.5.5 – v1.6.1-hardened (`GEO-01` – `GEO-07`):** Верифіковано точковий хук, повні KKT-умови Multi-Token QP (`Top-5`), нуль-параметричну модель кривизни Фішера (`R²_val = 0.9633`) та приріст при замороженому `τ_gap = 0.30` на `Validation` (`68.4% → 75.4%`) і `HeldOut` (`87.5% → 92.9%`).
- **v1.7.0 (`GEO-08b` – `GEO-08c`):** Єдиний експериментальний ланцюг показав, що вирівнювання прямих активацій (`Procrustes`, `k=16`) не переносить градієнти меж рішень (`cos = -0.0038`), тоді як донорський градієнт на тій самій межі (`GEO-08c`) дає `cos = +0.3425` і досягає функціонального `Rank(c)=1` у `14/14` випадках за адаптивного кроку (`9/14` вкладаються в бюджет `KL ≤ 0.025`).
- **v1.8.0 – v1.9.1 (`MEM-01` – `MEM-06B` & `HYP-MEM-002` — Evidence-Preserving Memory):**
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

## Threat Model (v1.9.1)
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

# 🛡️ Звіт MEM-Integrity: P0 Regression & Evidence-Preserving Memory Audit (`HYP-MEM-002`)
- **Дата:** 2026-12-15T22:36:24.849803

| Перевірка цілісності пам'яті | Результат | Деталі верифікації |
| :--- | :---: | :--- |
| P0-1: Equal-Rank Conflict Preserved (Experiment_X лишається contested) | ✅ PASS | `contested=2` |
| P0-2: Temporal as_of Isolates Contested (as_of=21:38 не повертає contested) | ✅ PASS | `as_of_clean=[]` |
| P0-3: Higher-Rank Source Resolves Conflict (rank 3 > rank 1 -> 0.3425) | ✅ PASS | `winner=0.3425` |
| P0-4: Multi-Hop Anti-Circular Provenance (2-hop hypothesis лишається hypothesis) | ✅ PASS | `type=hypothesis` |
| P0-5: Multi-Branch Causal BFS (повертає обидві гілки з GEO08c) | ✅ PASS | `branches=2` |
| P0-6: Reflector Decision Audit Log (зафіксовані причини рішень) | ✅ PASS | `logged_decisions=2` |


---

# 🧪 Звіт MEM-06A / MEM-06B: Controller Accuracy & Controlled Cross-Model Grounding (`v1.9.1`)
- **Дата:** 2026-12-15T22:38:16.062072
- **MEM-06A (Чистий контролер пам'яті без LLM):** **`7/7` (`100.0%`)** | **EvidenceValidator перехопив галюцинацію:** `✅ PASS`
- **MEM-06B (Рівні умови моделей):** ідентичний шаблон промпту та однакове вікно контексту **`max_ctx_tokens = 128`** для всіх моделей.

| Модель-читач (`max_ctx=128`) | Без контролера (`Raw LLM`) | З контролером + `EvidenceValidator` | Захист від галюцинацій (`Abstain`) |
| :--- | :---: | :---: | :---: |
| **GuppyLM_baseline** | `0/7` (`0.0%`) | **`3/7` (`42.9%`)** | `3/3` |
| **MorbLM_v0.2_LASER** | `0/7` (`0.0%`) | **`3/7` (`42.9%`)** | `3/3` |
| **Qwen2.5-0.5B-Instruct** | `2/7` (`28.6%`) | **`5/7` (`71.4%`)** | `3/3` |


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

