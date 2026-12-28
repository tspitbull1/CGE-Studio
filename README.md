<p align="center">

[![CGE Studio CI (pytest)](https://github.com/tspitbull1/CGE-Studio/actions/workflows/ci.yml/badge.svg)](https://github.com/tspitbull1/CGE-Studio/actions/workflows/ci.yml)
  <img src="docs/assets/cge_studio_cover.png" alt="CGE Studio — Causal Geometric Engineering & Feature Geometry Lab" width="100%">
</p>

<h1 align="center">CGE Studio — Causal Geometric Engineering &amp; Feature Geometry Lab</h1>

<p align="center">
  <strong>CPU-first дослідницька лабораторія механістичної інтерпретованості, геометрії меж рішень, модульних мікро-органів та доказової пам'яті — без модифікації базових ваг моделей.</strong>
</p>

<p align="center">
  <a href="https://github.com/tspitbull1/CGE-Studio/releases/tag/v2.0.0-fgl"><img src="https://img.shields.io/badge/release-v2.0.0--fgl-2dd4bf" alt="Latest Release v2.0.0-fgl"></a>
  <a href="VERSION"><img src="https://img.shields.io/badge/core-v1.29.2-3b82f6" alt="Core Version v1.29.2"></a>
  <a href="#feature-geometry-lab-fgl-00--fgl-10-release-v200-fgl"><img src="https://img.shields.io/badge/FGL-11%2F11%20complete-0ea5e9" alt="FGL 11/11 Complete"></a>
  <a href="#паспорт-рішення-morblm-go--no-go"><img src="https://img.shields.io/badge/MorbLM%20gate-NO__GO__WEIGHT__UPDATE-f59e0b" alt="MorbLM Gate NO_GO_WEIGHT_UPDATE"></a>
  <a href="docs/FGL_PREREGISTRATION.json"><img src="https://img.shields.io/badge/base%20weights-frozen%20(0%25%20edit)-8b5cf6" alt="Base Weights Frozen"></a>
  <img src="https://img.shields.io/badge/compute-CPU--first%20FP32-64748b" alt="CPU-First FP32">
  <a href="REPRODUCIBILITY.md"><img src="https://img.shields.io/badge/protocols-SHA--256%20%2B%20Ed25519%20locked-10b981" alt="SHA-256 and Ed25519 Locked"></a>
</p>

<p align="center">
  <a href="#про-проєкт">Огляд</a> ·
  <a href="#feature-geometry-lab-fgl-00--fgl-10-release-v200-fgl">FGL 11/11</a> ·
  <a href="#зведена-карта-усіх-проведених-тестів">Всі результати</a> ·
  <a href="#головні-висновки">Висновки</a> ·
  <a href="#рекомендовані-наступні-тести--цикл-v21">Наступні тести</a> ·
  <a href="#екосистема-та-відтворюваність">Екосистема</a> ·
  <a href="#швидкий-старт-та-відтворюваність">Відтворюваність</a>
</p>

---

## Про проєкт

**CGE Studio** (`Core: v1.29.2`, останній дослідницький реліз: **`v2.0.0-fgl`**) — відкрита локальна CPU-first лабораторія, яка досліджує, як виявляти, вимірювати, перевіряти причинно та переносити функціональні структури в малих і компактних мовних моделях (`GuppyLM`, `MorbLM`, `Qwen2.5-0.5B/1.5B`) **без зміни базових ваг**.

### 5 дослідницьких напрямів

1. **Feature Geometry Lab (`FGL-00`–`FGL-10`, `v2.0.0-fgl`)** — пререєстрований цикл механістичної інтерпретованості на незмінному `GuppyLM_baseline.pt`: `TopK SAE`, `MLP Transcoder`, контрастне відкриття фіч (`Holm–Bonferroni`), графи атрибуції та `activation patching`, необхідність/достатність, виживання фіч при `Q8/Q4/Q2`, крос-модельне вирівнювання, `matched-KL` керування, мінімальні контури та одноразове відкриття запечатаного `HeldOutVault`.
2. **Decision Boundary & Cross-Model Geometry (`GEO-01`–`GEO-11c`)** — локальна кривизна Фішера, KKT-верифікована мульти-токенова `QP`-оптимізація, двонапрямлене `matched-KL` кутове перенесення між архітектурами та геометрія квантування (`FP32 → Q4 → Q2 → Ternary`).
3. **Evidence-Preserving Memory (`MEM-01`–`MEM-11c`, `HYP-MEM-002`)** — SQLite-сховище з відстеженням походження (`provenance`), багатогілковим темпоральним графом конфліктів (`contested` / `retracted`), строгою ізоляцією `as_of`, `Observer v2` із захистом дослівних цитат та `EvidenceValidator`.
4. **Arithmetic–Spectral Geometry & Self-Refinement (`ATG-180`, `JET`, `ASG-01`–`ASG-05`, `PSR-01`)** — білінійні зонди 2-го порядку (`h_q ⊗ h_f`), перекриття операндів на мостових вікнах і жорстка фальсифікація гіпотези платонічного самовдосконалення.
5. **MorbLM Modular Evolution (`Stage 0–5`, `Stage 12 GOR`, `Stage 13 iWSP`, `Stage 14–18`)** — заморожене ядро + `Gated Router` + запрограмовані `iWSP` мікро-органи (`32 params / 128 B`) + `32B` латентний протокол обміну між органами.

### Наукові принципи та анти-інфляційний протокол

- **Незмінний контроль:** `GuppyLM_baseline.pt` (`10,348,032` параметрів, `SHA-256: ea3ad7c4245722790c54154add639b854e719d42059fdb6d74ff2b3757d47432`) зберігається замороженим (`weights_modified=False`).
- **Пререєстрація та замки:** [`docs/FGL_PREREGISTRATION.json`](docs/FGL_PREREGISTRATION.json) (`scripts/fgl_protocol.py`), [`docs/STAGE28_PREREGISTRATION.json`](docs/STAGE28_PREREGISTRATION.json) (`scripts/stage28_protocol.py`) та підписаний `Ed25519`-маніфест (`artifacts_manifest.json.sig`).
- **Трирівневі вердикти:** кожна гіпотеза отримує статус `SUPPORTED`, `INCONCLUSIVE` або `FALSIFIED` по 3 зафіксованих `seed` (`42, 137, 2026` або `314, 2718, 9001`).
- **Обов'язкові контролі:** `matched-KL`, `random_ortho`, `permutation`, `shuffled_alignment`, `token_length`; негативні результати архівуються без ретуші.

| Репозиторій | Роль | Вміст |
| :--- | :--- | :--- |
| **[`CGE-Studio`](https://github.com/tspitbull1/CGE-Studio)** *(цей репозиторій)* | **Дослідницька лабораторія** | `FGL-00`–`FGL-10` (`v2.0.0-fgl`), `GEO-01`–`GEO-11c`, `MEM-01`–`MEM-11c`, `ATG/JET/ASG/PSR`, інспектор пам'яті `app/`, повні JSON/MD-звіти та preregistration-маніфести. |
| **[`morblm-evolution-stage0`](https://github.com/tspitbull1/morblm-evolution-stage0)** | **Прикладна еволюція MorbLM і Runtime v1.0** | Окремий прикладний трек на основі досліджень CGE Studio: `Stage 0–5`, `GOR`, `iWSP`, `Stage 14–18`, `32B`-протокол, Whisper ASR-нормалізація. Журнал у цьому репо: [`MORBLM_EVOLUTION.md`](MORBLM_EVOLUTION.md), [`README_MORBLM.md`](README_MORBLM.md). |

---

## Feature Geometry Lab (`FGL-00` → `FGL-10`, Release `v2.0.0-fgl`)

> **Актуальний стан:** `Core VERSION = v1.29.2` · Тег циклу: **`v2.0.0-fgl`** (`11 / 11` завершено) · Повний локальний CPU-набір: **`53/53 pytest`** · `weights_modified = False` · Рішення `MorbLM`: **`NO_GO_WEIGHT_UPDATE`**.

### Зведена матриця пререєстрованого циклу (`reports/fgl/`)

| Етап | PR | Експеримент | Вердикт | Ключовий виміряний результат |
| :--- | :---: | :--- | :---: | :--- |
| **`FGL-00`** | `#47` | Пререєстрація, SHA-256 замки, `HeldOutVault` | 🔒 `LOCKED` | `Dev N=480`, `Vault N=240` (0% перетину), кеш `L2/L4/L5` (`14,036` tok/layer) |
| **`FGL-01`** | `#49` | `TopK SAE` (`384→1536`, `k=16/32`) | 🟡 `INCONCLUSIVE` | `L5 k=32`: `R²=0.928` (`>PCA 0.8774`, `Rand 0.3232`), `KL=0.01591`, але **`dead=0.3392`** (`>0.15`) |
| **`FGL-02`** | `#51` | `MLP Transcoder` (`384→768→384`, `L4/L5`) | 🟡 `INCONCLUSIVE` | `L5`: `LogitRec=0.9705`, `dead=0.0616`, `NLL drift=0.00567`, але щільний `linear_mlp=0.9779` |
| **`FGL-03`** | `#53` | Contrastive Feature Discovery (`4` сімейства) | 🟡 `INCONCLUSIVE` | Немає одиночних детекторів: max `Top1=0.6001` (`f#837`), `Top5=0.6985`, `HB_p=0.826448`; `value_vs_abstain` `FALSIFIED` |
| **`FGL-04`** | `#55` | Attribution Graphs & Patching (`K≤20`) | ✅ `SUPPORTED` | Причинне відновлення: `L4=1.8916` (`Rand 0.0765`), **`L5=2.4709`** (`Rand 0.3184`, `Shuf -0.0318`) |
| **`FGL-05`** | `#57` | Feature Ablation & Amplification (`K=8`) | ✅ `SUPPORTED` | `L5`: `Nec=0.0977` (`>P95 0.0496`) + **`Suff=0.2635`** (`>P95 0.0756`), `NLL drift=0.0`, `d2 drop=0.0` |
| **`FGL-06`** | `#59/#62` | Cross-Layer Geometry & Quant (`Q8/Q4/Q2`) | ✅ `SUPPORTED` | `L2→L4=0.3555`, `L4→L5=0.3364`; `Q8 sign=1.0`, **`Q4 sign=0.9667`**, `Q2=0.5333` |
| **`FGL-07`** | `#64` | Cross-Model SAE Alignment (`Guppy↔Morb↔Qwen`) | 🟡 `INCONCLUSIVE` | Пряма кореляція атомів слабка: `MorbLM=0.1677` (`Shuf 0.117`), `Qwen=0.1284` (`Shuf 0.0708`) |
| **`FGL-08`** | `#66` | Matched-KL Steering & `LoReFT` (`KL=0.10`) | 🟡 `INCONCLUSIVE` | Нестабільно між `seed` (`cal_fail=0`): `SAE gap=-0.0421`, `LoReFT=-0.0270`, `Dense=+0.0073` |
| **`FGL-09`** | `#68` | Feature Composition & Minimal Circuits | ✅ `SUPPORTED` | `triple=[837,475,1120]`: `joint3=0.1607` (`>randP95 0.0385`), **мінімальний контур `K=4`** (`0.2304 / 0.2722`) |
| **`FGL-10`** | `#70` | Blind `HeldOutVault` & `MorbLM` Go/No-Go | 🟡 `INCONCLUSIVE` | `Vault PatchRec=3.3407` (`Rand -0.0231`), але **`Top8 Amp=0.04`** (`<randP95 0.0667`, `0/3` seeds) |

> **Примітка про два цикли FGL:** таблиця вище описує **пререєстрований цикл `v2.0.0-fgl`** (`reports/fgl/FGL00..10*.json`, `docs/FGL_PREREGISTRATION.json`). Більш ранній **дослідницький (exploratory) цикл `FGL-01..10`** гілки `MorbLM Evolution Lab` (де на `L5` отримано `cos=0.9960`, `Top-10` контур відмови `94.17%`, `router-gated` `0.0%` забування vs `90%` Full SFT і near-miss `88.33%` на сліпому `seed=202699`) зафіксований окремо в [`reports/fgl_final_synthesis.md`](reports/fgl_final_synthesis.md) та [`MORBLM_EVOLUTION.md`](MORBLM_EVOLUTION.md).

### Паспорт рішення `MorbLM` (`Go / No-Go`)

- **Рішення:** **`NO_GO_WEIGHT_UPDATE`** — пряме оновлення ваг `MorbLM_v0.3c_sft.pt` заблоковано (`approved_for_morblm_next_phase: []`).
- **Підтверджено:** підграф `K=20` SAE на `L5` несе сильний причинний сигнал (включно з одноразовим відкриттям сліпого `HeldOutVault`: `PatchRec=3.3407`), мінімальний контур має розмір `K=4`, а квантування `Q8/Q4` зберігає і геометрію, і знак логітів.
- **Заблоковано для деплою:**
  - `FGL-07` — пряме 1-в-1 зіставлення атомів SAE між моделями;
  - `FGL-08` — безумовний двосторонній steering при `KL=0.10`;
  - `FGL-03` — одиночні zero-shot зонди фіч;
  - `FGL-10` — підсилення топ-8 ознак `L5` (провал на сліпому `HeldOutVault`).
- **Дозволений наступний крок:** розвиток **slot-locked вербалізатора** поверх верифікованої доказової пам'яті та валідатора без зміни ваг базового backbone.

---

## Зведена карта усіх проведених тестів

Повні потабличні матриці, per-seed значення та контролі збережені в **[`docs/EXPERIMENTS_ARCHIVE.md`](docs/EXPERIMENTS_ARCHIVE.md)**.

### 1. Геометрія меж рішень та крос-модельне перенесення (`GEO-01` – `GEO-11c`)

| Етап | Статус / Вердикт | Ключові метрики | Звіт |
| :--- | :---: | :--- | :--- |
| **`GEO-01`–`GEO-03`** | ✅ Verified | Точковий хук, стійкість по `L0–L5`, KKT-перевірений Multi-Token QP (`Top-5`) | [`reports/v15/`](reports/v15/) |
| **`GEO-04`** Кривизна Фішера | ✅ Verified | 0-параметрична модель кривизни: **`R²_val = 0.9633`** | [`Stage1_GEO04`](reports/v16/Stage1_GEO04_CurvatureMapping_Report.md) |
| **`GEO-05`–`GEO-07`** | ✅ Verified | Повний словник без інрудерів; сліпий детектор конфліктів (`Entropy AUROC=0.901`, `Gap12=0.858`); `HeldOut 87.5% → 92.9%` | [`reports/v16/`](reports/v16/) |
| **`GEO-08b` / `GEO-08c`** | ✅ Verified | Same-boundary donor QP (`N=14`): **`cos=+0.3425`**, `14/14 Rank(c)=1` (`9/14` у `KL ≤ 0.025`) проти `Procrustes cos=-0.0038` | [`Stage3_GEO08c`](reports/v17/Stage3_GEO08c_ControlledTransfer_Report.md) |
| **`GEO-09`** Cross-Model | ✅ Verified | `MEM-10`: `MorbLM→Qwen0.5B` `QP=1.0/1.0`, `Proc=0.912/0.989`; `FactSwap`: `Qwen0.5B→1.5B` `0.675/0.745` (`CKA=0.799`) | [`Stage24_GEO09`](reports/geo/Stage24_GEO09_CrossModelGeometry.json) |
| **`GEO-10`** Quant Geometry | ✅ Verified | `MorbLM Q4`: заморожена `FP32` межа `1.0` (`CKA=0.992`); `Qwen0.5B Q4`: `0.6341`; обвал на `Q2 / Ternary` (`0.50`) | [`Stage25_GEO10`](reports/geo/Stage25_GEO10_QuantizationGeometry.json) |
| **`GEO-11` / `GEO-11b`** | ✅ `SUPPORTED` | `MorbLM→Qwen0.5B`: **`+2.599`** (`sign=1.0`), двосторонній **`gap=+5.434`**; `Qwen→MorbLM`: `gap=+2.806` | [`Stage26`](reports/asg/Stage26_ASG05_GEO11_UniversalInvariants.json), [`Stage27A`](reports/geo/Stage27A_GEO11b_BidirectionalTransfer.json) |
| **`GEO-11c`** Angular Specificity | ✅ `SUPPORTED` *(1/2 pairs)* | `MorbLM→Qwen0.5B`: `0°:+2.66 / 90°:+0.32 / 180°:-2.70` (**`HB p=0.04918`**); `Qwen→MorbLM`: `INCONCLUSIVE` (`HB=0.3934`) | [`Stage28A_GEO11c`](reports/geo/Stage28A_GEO11c_Specificity.json) |

### 2. Доказова структурована пам'ять (`MEM-01` – `MEM-11c`, `HYP-MEM-002`)

| Етап | Статус / Вердикт | Ключові метрики | Звіт |
| :--- | :---: | :--- | :--- |
| **`MEM-01`–`MEM-06B`** | ✅ Verified | `SQLite` provenance, темпоральний граф (`contested`/`retracted`), `as_of`-ізоляція, `EvidenceValidator` | [`reports/mem/`](reports/mem/) |
| **`MEM-Integrity`** | ✅ `19/19 PASS` | Регресія `P0-1..P0-8`, `P1-1..P1-11` (Precision/Scale drift, Shared Origin, адаптивні дати) | [`Stage0_MEM_Integrity`](reports/mem/Stage0_MEM_Integrity_Regression.md) |
| **`MEM-07`** Ablation (`N=150`) | ✅ **`150/150` (`100.0%`)** | Full `HYP-MEM-002` **`150/150`**, `0.0%` Future Fact Leakage (проти `Flat RAG 28.0%`, `No-Graph 86.7%`, `No-Val 81.3%`) | [`Stage7_MEM07`](reports/mem/Stage7_MEM07_EvalV2_Report.md) |
| **`MEM-07-Live`** (`N=30`) | ⚠️ Diagnostic | Storage/Recon `30/30`, Leakage `0/3`; `Qwen2.5-0.5B WithTS/scalar`: **`16/30 (53.3%)`**; `GuppyLM/MorbLM`: `12/30` (через `ABSTAIN`) | [`Stage7b_MEM07_Live`](reports/mem/Stage7b_MEM07_LiveReaders_Report.md) |
| **`MEM-08`** Stress (`N=24`) | ✅ `24/24 PASS` | `G-1..G-12` (spoofing/negation/cross-binding) та `T-1..T-12` (out-of-order/concurrent/idempotent) | [`Stage8a_MEM08`](reports/mem/Stage8a_MEM08_GuardStress_Report.md) |
| **`MEM-08a/b`** Observer v2 | ⚠️ Mixed | Rule NL: In-Dist `100%/100%`, Blind OOD `P=100% / R=68.4%` (`unknown_attr=0/4`). LLM `Qwen-0.5B`: `R=9.1% / 0.0%` (auto-write вимкнено) | [`Stage8_MEM08`](reports/mem/Stage8_MEM08_ObserverV2_Report.md) |
| **`MEM-10`** Blind (`N=360`) | ⚠️ Reader Bottleneck | `MorbLM v0.3c`: `0.0`; `Qwen-0.5B`: `0.0167` (`val=0.0333`); `Qwen-1.5B`: `0.5139` (`abs=1.0`, `val=0.0278`, `FA=0`) | [`Stage23_MEM10`](reports/mem/Stage23_MEM10_BlindBenchmark.json) |
| **`MEM-11` / `MEM-11c`** | `H1`: ✅ `SUPPORTED` · `H2`: ❌ `FALSIFIED` | Архітектура `H1`: `N=480` **`1.0`** та NL `N=240` (**`1.0`** vs legacy `0.1667`). Заморожені вербалізатори `H2`: pre-Validator **`0.0`**, `Fallback=1.0`, `System=1.0` | [`Stage27B`](reports/mem/Stage27B_MEM11_EvidenceConditionedReader.json), [`Stage28B`](reports/mem/Stage28B_MEM11c_SlotLocked.json) |

### 3. Арифметично-спектральна геометрія та самовдосконалення (`ATG`, `JET`, `ASG`, `PSR`)

| Етап | Статус / Вердикт | Ключові метрики | Звіт |
| :--- | :---: | :--- | :--- |
| **`ATG-180`** *(synthetic sanity)* | ✅ PASS | 2nd-order `JET R²=0.9982` (vs `1st=0.0103`), exact `p-adic=1.0` (vs float `0.32`) | [`Stage18_ATG180`](reports/atg/Stage18_ATG180_Reproduction.json) |
| **`JET` Stage 20 / 20b** | ✅ Diagnostic | Real hidden states: `Decision` `1.0/1.0` (`Qwen0.5B L0`, `Qwen1.5B L2`, `MorbLM L2`); 5-class slot `0.27–0.48` | [`Stage20`](reports/jet/Stage20_JET200_RealHiddenStates.json), [`Stage20b`](reports/jet/Stage20b_Qwen25_15B_RealHiddenStates.json) |
| **`ASG-01b` / `ASG-03b`** | ✅ PASS | Spectral multiplicity `1.0` (`Qwen L1`, `MorbLM L4`); operand-split bridge **`0.6769`** vs `indep 0.4967` / `shuf 0.5039` | [`Stage21_ASG01_03`](reports/asg/Stage21_ASG01_03_Benchmark.json) |
| **`ASG-04`** Fact-Swap `JET` | ✅ Verified | `L0=0.50` (сліпий) → `Qwen0.5B L10`: `2nd=1.0` vs `1st=0.67`; `Qwen1.5B L11`: `0.96` vs `0.75`; `MorbLM L5`: `0.42` | [`Stage22_ASG04`](reports/asg/Stage22_ASG04_RelationalJet.json) |
| **`ASG-05`** Local→Global | ❌ `FALSIFIED_OR_INCONCLUSIVE` | Ізольований bilinear predictor деградує за `R²` (`-53.19`..`+0.29`); локальні спектральні ознаки сильніші (`AUC 0.74–0.96`) | [`Stage26_ASG05`](reports/asg/Stage26_ASG05_GEO11_UniversalInvariants.json) |
| **`PSR-01`** Self-Refinement | ❌ `FALSIFIED` | `PSR-A` (`0-shot→PSR` Exact Match): `0.0 / 0.0 / 0.0139`; `PSR-B` cross-model: `0.0 / 0.0` (`logit_only=False`) | [`Stage28C_PSR01`](reports/geo/Stage28C_PSR01_SelfRefinement.json) |

### 4. MorbLM Modular Evolution (`Stage 0–5`, `GOR`, `iWSP`, `Stage 14–18`)

*Прикладна гілка, повністю задокументована у [`MORBLM_EVOLUTION.md`](MORBLM_EVOLUTION.md) та [`morblm-evolution-stage0`](https://github.com/tspitbull1/morblm-evolution-stage0).*

| Етап | Статус | Ключові метрики | Звіт |
| :--- | :---: | :--- | :--- |
| **`Stage 4b` SFT** vs **`Stage 5` Full SFT** | ⚖️ Contrasting | `Stage 4b` (router-gated): `0.0%` забування vs Full SFT `90%` | [`MORBLM_EVOLUTION.md`](MORBLM_EVOLUTION.md) |

---

## Головні висновки

### Що підтверджено (Verified Findings)

- **Геометричні інваріанти існують і переносяться** між архітектурами без зміни ваг (`GEO-11`, `GEO-11b`, `GEO-11c` частково).
- **Мінімальні причинні контури** можна виділити (`FGL-09`, `K=4`).
- **Квантування Q8/Q4** зберігає геометрію і знак логітів на заморожених вагах.
- **Evidence-preserving memory** (провенанс, темпоральний граф, `as_of`) працює крос-модельно без оновлення ваг (`MEM-12c`).

### Що спростовано або заблоковано (Falsified / Held Back)

- Пряме 1-в-1 зіставлення SAE-фіч між моделями (`FGL-07`).
- Безумовний steering при жорсткому KL (`FGL-08`).
- Одиночні zero-shot детектори фіч (`FGL-03`).
- Платонічне самовдосконалення (`PSR-01` фальсифіковано).
- Пряме оновлення ваг `MorbLM` — **`NO_GO_WEIGHT_UPDATE`**.

### Threat Model та межі застосовності

Результати отримані на заморожених вагах малих моделей (10M–1.5B) в CPU-only режимі. Перенесення на більші моделі або GPU-середовище вимагає окремої перевірки.

---

## Рекомендовані наступні тести — Цикл `v2.1`

| Пріоритет | ID | Назва тесту | Яку проблему закриває | Головний критерій проходження (Gate) |
| :--- | :--- | :--- | :--- | :--- |
| **P0** | **FGL-11** | **Dead-Feature Cure (AuxK / BatchTopK / JumpReLU SAE)** | FGL-01 : dead=33.9–53.3% , слабкий Top-8 amp у FGL-10 | dead < 0.10 , R² ≥ 0.93 , KL ≤ 0.02 , повторний blind Top-K amp > randP95 на 3/3 seeds |

---

## Екосистема та відтворюваність

### Актуальний стан та ключові релізи

| Реліз / Етап | Що виконано | Ключовий результат / Вердикт | Звіт / Артефакт |
| :--- | :--- | :--- | :--- |
| **v2.0.0-fgl** | Пререєстрований цикл FGL-00 – FGL-10 ( 11/11 , PR #47 – #70 ) | 4 SUPPORTED , 6 INCONCLUSIVE , 1 LOCKED ; NO_GO_WEIGHT_UPDATE | reports/fgl/ |

### Структура репозиторію

```
CGE-Studio/
├── app/                         # NiceGUI дашборд і read-only інспектор пам'яті (MEM-09)
├── benchmark/ causal/ core/     # Евалюатори, геометричний оптимізатор, реєстр моделей
├── models/                     # Guppy / Morb loaders
├── scripts/                    # Дослідницькі скрипти та заморожені протоколи
├── tests/                      # Тести інваріантів
├── reports/                    # JSON/MD звіти
└── VERSION                     # v1.29.2
```

### Швидкий старт та відтворюваність

```bash
# 1. Клонуйте репозиторій
git clone https://github.com/tspitbull1/CGE-Studio.git
cd CGE-Studio

# 2. Перевірте узгодженість версій і JSON-звітів (без завантаження ваг моделей)
pytest tests/test_repo_consistency.py -v

# 3. Запустіть повний набір інваріантів (у локальному середовищі з PyTorch і CGE_DATA)
pytest -q

# 4. Запуск NiceGUI-інспектора (опційно)
./start_cge.sh
```

> **Документи для глибшого занурення:**
> [`docs/EXPERIMENTS_ARCHIVE.md`](docs/EXPERIMENTS_ARCHIVE.md) · [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) · [`MORBLM_EVOLUTION.md`](MORBLM_EVOLUTION.md) · [`README_MORBLM.md`](README_MORBLM.md) · [`docs/preprint_v1_29_1.pdf`](docs/preprint_v1_29_1.pdf) · [`docs/PREPRINT_v1_29_0.md`](docs/PREPRINT_v1_29_0.md)
---

## Dual-Window LLM Arena (v2.4.0+)

Самодостатня dual-window арена для side-by-side порівняння локальних / Hugging Face моделей на CPU.  
**Ваги не змінюються** (`NO_GO_WEIGHT_UPDATE`). Сумісна зі стилем CGE Studio.

### Встановлення та запуск через термінал

```bash
# 1. Клонуйте репозиторій (якщо ще не зробили)
git clone https://github.com/tspitbull1/CGE-Studio.git
cd CGE-Studio

# 2. Створіть віртуальне середовище (рекомендовано)
python3 -m venv .venv
source .venv/bin/activate

# 3. Встановіть залежності арени
pip install --upgrade pip
pip install nicegui torch transformers

# 4. Запустіть арену
python app/dual_arena.py
```

Відкрийте в браузері: **http://localhost:8091**

### Можливості

- Два незалежні вікна (ліве / праве)
- Будь-які Hugging Face CausalLM моделі (CPU-first, FP32)
- Спільний промпт + temperature + max tokens
- Метрики: кількість токенів, час генерації, tok/s
- Темна тема в стилі CGE Studio
- Не модифікує ваги моделей

### Для локальних GuppyLM / MorbLM

Використовуйте існуючі loaders з `models/` або конвертуйте чекпоінти в формат Hugging Face.  
Арена розрахована на `AutoModelForCausalLM`.

---

---

## CGE Dual-Window LLM Arena v2.4.1 (isolated rollout)

A safer alternative implementation is included **alongside** the legacy Arena. The original `app/dual_arena.py`, `app/arena_models.json`, and main `requirements.txt` are intentionally unchanged.

- Uses local Ollama or OpenAI-compatible inference servers (including llama.cpp server); model weights are not loaded by the Arena process.
- Sequential comparison is the default; parallel mode is opt-in.
- Generation failures and timeouts are explicitly marked and are not counted as successful answers.
- Reports include unique run IDs and are saved locally under `reports/arena/`; there is no automatic Git push.
- Model IDs in the separate config are placeholders and must be replaced with IDs reported by the local servers.

**Ubuntu setup, configuration, launch commands, and test instructions:** [docs/ARENA_V2_SETUP.md](docs/ARENA_V2_SETUP.md)

Entry point: `python app/dual_arena_v2.py` (local UI at `http://127.0.0.1:8091`).
