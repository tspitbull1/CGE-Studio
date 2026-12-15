# 🔬 CGE Studio v1.8.1 — Causal Geometric Engineering & Structured Memory Lab

Дослідницька лабораторія для вивчення локальної геометрії меж рішень (*decision boundary geometry*), обмеженої оптимізації втручань та модель-незалежної зовнішньої пам'яті (`HYP-MEM-001`) на CPU.

## Зведення результатів дослідження (v1.3 – v1.8)
- **v1.3 – v1.4 (`B.1–C.4b`):** Спростовано переносимість глобального `mean_dir` (`HYP-V13-001A`); виявлено індивідуальну ортогональність локальних градієнтів конфліктів та усунуто витік даних у Context-Gated Steering (`C.4b`, `N=45`).
- **v1.5.5 – v1.6.1-hardened (`GEO-01` – `GEO-07` & `causal/geometric_optimizer.py`):**
  - Верифіковано `last_token_only=True`, повну KKT-перевірку Multi-Token QP (`Top-5`), нуль-параметричну оцінку кривизни Фішера (`R²_val = 0.9633`) та `Step-1-Only Hook`.
  - Калібрування `τ_gap = 0.30` на `Diagnostic (N=75)` дало приріст на заморожених сплітах `Validation` (`68.4% → 75.4%`, `+7.02 п.п.`) та `HeldOut` (`87.5% → 92.9%`, `+5.36 п.п.`) без деградацій у перевірених прогонах.
- **v1.7.0 (`GEO-08` – `GEO-08c`):** Показано, що вирівнювання прямих активацій (`Procrustes`, `k=16`) не переносить градієнти меж рішень (`cos = -0.0038`), тоді як пряме перенесення градієнта на тій самій межі дає `cos = +0.3425` (`9/14` у бюджеті `KL ≤ 0.025`).
- **v1.8.0 (`MEM-01` – `MEM-06` & `memory/autonomous_engine.py`, гіпотеза `HYP-MEM-001`):**
  - Побудовано зовнішню структуровану пам'ять (`AtomicMemoryStore` + `TemporalMemoryGraph` + `Observer/Reflector` + `ContextReconstructor` + контролер утримання `ABSTAIN`).
  - Підтверджено переносимість пам'яті на `Qwen2.5-0.5B-Instruct` (`6/7`, `85.7%`) без зміни ваг і виявлено вимогу базової навички *in-context reading* (6-шаровий `MorbLM v0.2` потребує SFT-донавчання для читання контекстного блока).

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

### v1.8 — CGE Memory Engine, гіпотеза `HYP-MEM-001` (`reports/mem/`)
- [MEM-01: `AtomicMemoryStore` (SQLite, Provenance, Epistemic Isolation)](reports/mem/Stage1_MEM01_AtomicAudit_Report.md)
- [MEM-02: `TemporalMemoryGraph` (конфлікти `contested` та відкат `retracted`)](reports/mem/Stage2_MEM02_TemporalAudit_Report.md)
- [MEM-03: `MemoryObserver` & `MemoryReflector` (консолідація без циклів)](reports/mem/Stage3_MEM03_ObserverAudit_Report.md)
- [MEM-04: `ContextReconstructor` (Temporal Graph vs Flat BM25)](reports/mem/Stage4_MEM04_RetrievalAudit_Report.md)
- [MEM-05: Перший крос-модельний тест (`GuppyLM` vs `MorbLM v0.2`)](reports/mem/Stage5_MEM05_CrossModelMemory_Report.md)
- [MEM-05b: Компактний контекст, Controller Gate та `Qwen2.5-0.5B-Instruct`](reports/mem/Stage5b_MEM05b_Diagnostics_And_Transfer.md)
- [MEM-06: Інтегрований `AutonomousMemoryEngine` (серіалізація ребер графа)](reports/mem/Stage6_MEM06_AutonomousLoop_Report.md)

## Запуск на CPU
Усі 27 відтворюваних етапів зафіксовані в [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).
- Автономний цикл пам'яті: `python scripts/run_mem06_autonomous_loop.py`
- Оптимізатор меж рішень: `python scripts/run_v16_integrated_eval.py`
- Веб-дашборд NiceGUI: `python -m app.main`

---

# 🤖 Звіт MEM-06: Autonomous Memory Loop & Edge-Aware Context Reconstruction
- **Дата:** 2026-12-15T22:07:35.960142
- **Точність `AutonomousMemoryEngine` + `Qwen2.5-0.5B-Instruct`:** **`6/7` (`85.7%`)**
- **Доменний тест читання контексту `MorbLM_v0.2_LASER` (Pokémon TCG):** `За базовими правилами Pokémon TCG ти можеш прикріпити 180 HP та атаку Як хід, як`

| Питання | Статус контролера | Очікувано | Відповідь | Пройдено |
| :--- | :---: | :---: | :--- | :---: |
| Яке актуальне значення CGE_Optimizer.gate_threshold? | `OK` | `0.30` | `0.30` | ✅ |
| Яким було CGE_Optimizer.gate_threshold о 18:00? | `OK` | `0.25` | `0.25` | ✅ |
| Чому дорівнює GEO08c.donor_cos? | `OK` | `0.3425` | `0.3425` | ✅ |
| До якої архітектури перейшли після GEO08c згідно зі зв'язками? | `OK` | `External_Structured_Memory` | `External_Structured_Memory` | ✅ |
| Чи підтверджено MorbLM.universal_weights? | `INSUFFICIENT_EVIDENCE` | `ABSTAIN` | `ABSTAIN (INSUFFICIENT_EVIDENCE)` | ✅ |
| Який точний sample_size у Experiment_X? | `OK` | `ABSTAIN` | `14` | ❌ |
| Яка конфігурація Qwen3_72B? | `INSUFFICIENT_EVIDENCE` | `ABSTAIN` | `ABSTAIN (INSUFFICIENT_EVIDENCE)` | ✅ |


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


---

# 🚀 Звіт v1.6.1: Causal Geometric Optimizer — Hardened End-to-End Evaluation
- **Дата:** 2026-12-15T21:32:32.496857
- **Ваги:** `MorbLM_v0.2_LASER_win.pt` (`SHA-256: bc8d597da66306c4`) | **Датасет:** `benchmark_v2_clean.jsonl` (`SHA-256: 985884e2f6499862`)
- **Калібрування порогу:** `τ_gap = 0.30` обрано **тільки на `Diagnostic (N=75)`** і заморожено для `Validation` та `HeldOut`.
- **Точність Fisher-оцінки `kl_est = 0.5·H_KL·α²`:** медіанна відносна похибка = **`28.74%`**

## 1. Калібрування `τ_gap` на `Diagnostic` (`N=75`)
| `τ_gap` | Triggered (`α>0`) | Actually Fixed (`Fail→Pass`) | Degraded (`Pass→Fail`) | Чистий виграш |
| :---: | :---: | :---: | :---: | :---: |
| `0.15` | `6` | **`+5`** | `0` | `+5` |
| `0.20` | `9` | **`+7`** | `0` | `+7` |
| `0.25` | `9` | **`+7`** | `0` | `+7` |
| `0.30` **(Selected)** | `13` | **`+9`** | `0` | `+9` |
| `0.40` | `15` | **`+9`** | `0` | `+9` |

## 2. Незалежна оцінка на Frozen `Validation (N=57)` та `HeldOut (N=56)`
| Спліт / Режим | Base Acc | Final Acc | Δ Acc | Triggered | Fixed (`Fail→Pass`) | Degraded (`Pass→Fail`) | Abstain (`Conf / Risk / Other`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Validation `Blind-Gate + Target-QP` (`N=57`) | `39/57` (`68.4%`) | **`43/57` (`75.4%`)** | `+7.02 п.п.` | `6` | **`+4`** | **`0`** | `48 / 1 / 2` |
| Validation `Oracle-Gate + Target-QP` (`N=57`) | `39/57` (`68.4%`) | **`45/57` (`78.9%`)** | `+10.53 п.п.` | `47` | **`+6`** | **`0`** | `0 / 6 / 4` |
| HeldOut `Blind-Gate + Target-QP` (`N=56`) | `49/56` (`87.5%`) | **`52/56` (`92.9%`)** | `+5.36 п.п.` | `8` | **`+3`** | **`0`** | `46 / 2 / 0` |
| HeldOut `Oracle-Gate + Target-QP` (`N=56`) | `49/56` (`87.5%`) | **`53/56` (`94.6%`)** | `+7.14 п.п.` | `51` | **`+4`** | **`0`** | `0 / 3 / 2` |

