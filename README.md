# CGE Studio v1.29.2 — Лабораторія причинно-наслідкової геометричної інженерії та пам'яті, що зберігає докази

> **Causal Geometric Engineering & Evidence-Preserving Memory Lab** — дослідницька CPU-first лабораторія для вивчення локальної геометрії представлень, механістичної інтерпретованості (`SAE` / `Transcoder` / `FGL`), причинного керування (`causal steering`) та доказової структурованої пам'яті (`HYP-MEM-002`) **без модифікації базових ваг моделей**.

![Version](https://img.shields.io/badge/version-v1.29.2-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)
![Hardware](https://img.shields.io/badge/compute-CPU--first-orange)
![Prereg](https://img.shields.io/badge/protocols-SHA--256%20locked-success)

---

## Розділення проєктів

Два напрями фізично розділені на два самодостатні репозиторії без дублювання коду:

| Репозиторій | Роль | Що міститься |
| :--- | :--- | :--- |
| **[`CGE-Studio`](https://github.com/tspitbull1/CGE-Studio)** *(цей репозиторій)* | **Дослідницька лабораторія** | Представлення та геометрія меж рішень (`GEO-01`–`GEO-11c`), арифметично-спектральна геометрія (`ASG-01`–`ASG-05`), `ATG-180`, `JET`, `PSR-01`, пререєстрований **Feature Geometry Lab (`FGL-00`–`FGL-06` → `FGL-10`)**, пам'ять, що зберігає докази (`MEM-01`–`MEM-11c`), NiceGUI інспектор аудиту та preregistration-маніфести. |
| **[`morblm-evolution-stage0`](https://github.com/tspitbull1/morblm-evolution-stage0)** | **Модифікація мовної моделі `MorbLM` та модульний Runtime v1.0** | Прикладна еволюція `10.35M` моделі `MorbLM` на основі цих досліджень: `Stage 0–5` (базовий контроль і негативний контроль Full SFT), `Stage 12` (`GOR`), `Stage 13` (`iWSP`), `FGL-01`–`FGL-10` для `MorbLM`, `Stage 14–18` (компілятор органів, Socket-перенесення, 32-байтний протокол, Whisper ASR), `morblm_unified_cli.py`, `MorbLMCompanionAdapter`, Ed25519-маніфест та препринти. |

---

## Дослідницькі напрями

- **Геометрія меж рішень (`GEO-01`–`GEO-11c`):** мульти-токенова QP-оптимізація з верифікацією KKT, модель кривизни Фішера (`R²_val = 0.9633`), двонапрямлене `matched-KL` крос-модельне перенесення, кутова специфічність та геометрія квантування (`FP32` → `Q4` → `Q2` → `Ternary`).
- **Пам'ять, що зберігає докази (`MEM-01`–`MEM-11c`, `HYP-MEM-002`):** SQLite-сховище з відстеженням походження (`provenance`), темпоральний багатогілковий граф конфліктів (`contested` / `retracted`), строга ізоляція `as_of`, `Observer v2` із захистом дослівних цитат та `EvidenceValidator`.
- **Feature Geometry Lab (`FGL-00`–`FGL-10`):** пререєстрований цикл механістичної інтерпретованості на незмінному `GuppyLM_baseline.pt` із запечатаним `HeldOutVault`, TopK SAE, розрідженим MLP Transcoder, тестами Holm–Bonferroni, графами атрибуції та перевіркою виживання фіч під `Q8/Q4/Q2`.
- **Арифметично-спектральна геометрія та самовдосконалення (`ASG-01`–`ASG-05`, `ATG-180`, `JET`, `PSR-01`):** білінійні зонди, перекриття операндів і строгі фальсифікаційні тести.
- **Анти-інфляційний протокол:** трирівневі вердикти (`SUPPORTED` / `INCONCLUSIVE` / `FALSIFIED`), SHA-256 блокування `scripts/stage28_protocol.py` і `scripts/fgl_protocol.py`, контрольні прогони `random` / `permutation` / `matched-KL`.

---

## Ключові верифіковані результати (`v1.29.2`)

| Напрям / Етап | Метрика | Результат | Звіт |
| :--- | :--- | :--- | :--- |
| **`GEO-04` Кривизна Фішера** | 0-параметрична модель кривизни | `R²_val = 0.9633` | [`reports/v16/Stage1_GEO04_CurvatureMapping_Report.md`](reports/v16/Stage1_GEO04_CurvatureMapping_Report.md) |
| **`GEO-08c` Крос-перенесення** | Same-boundary donor QP (`N=14`) | `cos = +0.3425`, `14/14 Rank(c)=1` (`9/14` у `KL ≤ 0.025`) | [`reports/v17/Stage3_GEO08c_ControlledTransfer_Report.md`](reports/v17/Stage3_GEO08c_ControlledTransfer_Report.md) |
| **`GEO-11c` Кутова специфічність** | `MorbLM → Qwen2.5-0.5B` (`M=20/seed`) | **`SUPPORTED`** (`HB=0.049`, `0°:+2.66 / 180°:-2.70`) | [`reports/geo/Stage28A_GEO11c_Specificity.json`](reports/geo/Stage28A_GEO11c_Specificity.json) |
| **`MEM-07` Evidence-Preserving** | 6 незалежних ablation-конфігурацій (`N=150`) | **`150/150` (`100.0%`)**, `0.0%` витоку майбутнього | [`reports/mem/Stage7_MEM07_EvalV2_Report.md`](reports/mem/Stage7_MEM07_EvalV2_Report.md) |
| **`MEM-11c` NL-універсальність** | Стрес-тест довільного NL (`N=240`) | Оновлений пайплайн **`1.0`** проти legacy `0.1667` | [`reports/mem/Stage28B_MEM11c_SlotLocked.json`](reports/mem/Stage28B_MEM11c_SlotLocked.json) |
| **`PSR-01` Self-Refinement** | Внутрішньо- та крос-модельний (`H0→H3`) | **`FALSIFIED`** (заархівовано без змін) | [`reports/geo/Stage28C_PSR01_SelfRefinement.json`](reports/geo/Stage28C_PSR01_SelfRefinement.json) |
| **`FGL-04 / 05 / 06`** | Атрибуція, абляція та `Q8/Q4/Q2` | **`SUPPORTED`** (`L5 K=20: 2.47×`, `Q4 sign=96.7%`) | [`reports/fgl/`](reports/fgl/) |

### Прогрес Feature Geometry Lab (`7 / 11`)

| Етап | Статус | Вердикт | Короткий підсумок |
| :--- | :---: | :---: | :--- |
| `FGL-00` Пререєстрація та Vault | Готово | Locked | Dev `N=480` ізольований від запечатаного `HeldOutVault` `N=240` |
| `FGL-01` TopK SAE (`L4`/`L5`) | Готово | `INCONCLUSIVE` | Val `R² = 0.900–0.928` (краще за PCA/Random); `dead = 0.34–0.53` |
| `FGL-02` Sparse MLP Transcoder | Готово | `INCONCLUSIVE` | Logit recovery `0.956–0.971` (трохи нижче лінійного MLP) |
| `FGL-03` Contrastive Features | Готово | `INCONCLUSIVE` | Holm–Bonferroni `p ≥ 0.69` на 4 контрастних сімействах |
| `FGL-04` Attribution & Patching | Готово | **`SUPPORTED`** | `L4: 1.892`, `L5: 2.471` проти `≤0.318` контролів |
| `FGL-05` Ablation & Amplification | Готово | **`SUPPORTED`** | Необхідність і достатність на `L5` (`NLL drift=0.0`, `d2=0.0`) |
| `FGL-06` Cross-Layer & Quant | Готово | **`SUPPORTED`** | Збіг знаків: `Q8: 1.00`, `Q4: 0.967`, `Q2: 0.533` |
| `FGL-07`–`FGL-10` | Заплановано | — | Вирівнювання, `matched-KL` керування, контури, одноразове відкриття `HeldOutVault` |

> Повні хронологічні таблиці досліджень збережено у **[`docs/EXPERIMENTS_LOG.md`](docs/EXPERIMENTS_LOG.md)**.

<!-- CGE_RELEASES_START -->
## Актуальний стан та релізи

- **Актуальна гілка та коміт:** `main` (`0d730e0`)
- **Заморожений GEO-стек (`v1.7.0..HEAD`):** без змін (заморожено з `v1.7.0`)

| Версія | Що зроблено | Ключова метрика / результат | Звіт / скрипт |
| :--- | :--- | :--- | :--- |
| **`v1.13.3`** | Явні `event_id`/`claim_id` у `_log_trans`, єдиний власник транзакції та відкат після збою | Атомарний відкат у `MemoryAuditService` | `memory/audit_service.py` |
| **`v1.14.0`** | Корпус заземлення 600 прикладів (`361` train / `123` val / `116` heldout, ≤256 токенів) | `600/600` перевірено в ізольованих інстансах | `data/mem_corpus_v1_14_0/` |
| **`v1.14.1`** | Каркас бенчмарку читачів (`GuppyLM`, `MorbLM-v0.2`, `Qwen`) | Валідаційний звіт на `123` кейсах | `reports/mem/Stage14_MEM141_ReaderBenchmark.json` |
| **`v1.15.0`** | SFT копії `MorbLM_v0.3_sft.pt` (2 епохи, 182 кроки) | Val loss `9.040963 -> 2.475012`, Heldout loss `8.333249 -> 3.108489` | `reports/mem/Stage15_MEM150_MorbLM_v03_SFT.json` |
| **`v1.16.0`** | Контрольні baseline: темпоральний граф і лінійний зсув активацій (`alpha=0.05`) | Graph grounded acc: `1.0` | `reports/mem/Stage16_MEM160_Baselines.json` |
| **`v1.17.0`** | Пакет `GEO-09A..D` з matched-KL та random-direction контролями | Boundary alignment: val `0.6`, heldout `0.4167` | `reports/mem/Stage17_MEM170_GEO09_Suite.json` |
<!-- CGE_RELEASES_END -->

---

## Структура репозиторію

```text
CGE-Studio/
├── app/                      # NiceGUI дашборд, переглядач звітів та read-only інспектор пам'яті
├── archive/legacy_setup/     # Історичні bootstrap/patch скрипти v1.0–v1.3 (архів)
├── audit/                    # Знеособлений профіль CPU-обладнання (hardware_report.txt)
├── benchmark/ causal/ core/  # Евалюатори, геометричний оптимізатор, реєстр моделей
├── data/                     # Маніфест корпусу mem_corpus_v1_14_0
├── database/ memory/         # Схеми SQLite, темпоральний граф, Observer v2, EvidenceValidator
├── diagnostics/ donors/      # Діагностика геометрії, Procrustes-вирівнювання, Plato's Key
├── docs/                     # STAGE28_PREREGISTRATION.json, FGL_PREREGISTRATION.json, EXPERIMENTS_LOG.md
├── experiments/ models/      # Дослідницькі пайплайни та завантажувачі моделей
├── interventions/ research/  # Методи локальних втручань і геометричного інтелекту
├── optimization/ analyst/    # Контролер оптимізації та експорт аналітичних звітів
├── reports/                  # Звіти v15–v17, stage_b4, stage_c, mem, geo, jet, asg, atg, fgl
├── scripts/                  # 80 дослідницьких скриптів + fgl_protocol.py і stage28_protocol.py
├── tests/                    # Тести інваріантів, узгодженості версій і гігієни приватності
├── start_cge.sh              # Запуск NiceGUI-інтерфейсу
├── pyproject.toml            # Пакування PEP 621 та опційні екстра-залежності
└── VERSION                   # Єдине джерело правди (v1.29.2)
```

---

## Швидкий старт

```bash
# 1. Скопіюйте портативні змінні середовища (без захардкоджених шляхів)
cp .env.example .env

# 2. Встановіть базові та dev-залежності (додайте [ml] або [ui] за потреби)
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 3. Запустіть легкий набір перевірок (схеми, версії, SHA-256 протоколи, приватність)
pytest tests/test_repo_consistency.py tests/test_privacy_hygiene.py \
       tests/test_stage26_invariants.py tests/test_stage28_results_invariants.py \
       tests/test_fgl00_prereg_invariants.py tests/test_fgl04_attribution_invariants.py \
       tests/test_fgl05_ablation_invariants.py tests/test_fgl06_quant_invariants.py -v

# 4. Запуск дослідницького NiceGUI-інтерфейсу
./start_cge.sh
```

Ваги моделей, активаційні кеші та запечатаний `HeldOutVault.json` не зберігаються в git і підключаються через `CGE_DATA_DIR` (типово `~/CGE_DATA`).

---

## Модель загроз та обмеження

- **Недостовірні джерела:** авторитетність призначається виключно через `SourceAuthorityRegistry`, а не вхідними метаданими повідомлень.
- **Циклічне підтвердження:** `MemoryReflector` блокує автопідтвердження гіпотез зі спільним `_root_source`.
- **Витік майбутніх даних:** `get_relevant_conflicts(as_of)` ізолює суперечності, що виникли після `as_of`.
- **Хибні відповіді читача:** `EvidenceValidator` відхиляє непідтверджені числа, перехресну підстановку атрибутів та зсув точності.
- **Обмеження:** `MEM-07` (`N=150`) працює на детермінованій структурованій розмітці; неструктурований NL-витяг залишається складною задачею для малих моделей. Автоматичні `pytest`-тести перевіряють цілісність коду та схем, але не замінюють наукової перевірки гіпотез.

---

## Документація та пов'язані посилання

- **Хронологія експериментів:** [`docs/EXPERIMENTS_LOG.md`](docs/EXPERIMENTS_LOG.md)
- **Відтворюваність і SHA-256:** [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)
- **Прикладна модифікація `MorbLM` та Runtime v1.0:** [`tspitbull1/morblm-evolution-stage0`](https://github.com/tspitbull1/morblm-evolution-stage0)
- **Керування проєктом:** [`CHANGELOG.md`](CHANGELOG.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md) · [`LICENSE`](LICENSE)
