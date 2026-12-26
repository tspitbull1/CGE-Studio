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
| **`MEM-08` Stress** (`N=24`) | ✅ `24/24 PASS` | `G-1..G-12` (spoofing/negation/cross-binding) та `T-1..T-12` (out-of-order/concurrent/idempotent) | [`Stage8a_MEM08`](reports/mem/Stage8a_MEM08_GuardStress_Report.md) |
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
| **`Stage 4b` SFT** vs **`Stage 5` Full SFT** | ⚖️ Contrast | `v0.4b`: `stage2_v1=94.53%`, `MEM-10=22.78%`. Full SFT `v0.5`: `verifier=13.0%` + катастрофічне забування (`100%→10%`) | [`stage12_13_synthesis`](reports/stage12_13_synthesis.md) |
| **`GOR-01`–`GOR-06b`** Organs | ✅ Verified | `CKA L5=0.6400`; `Donor+Socket 0.57±0.097` vs `Socket-only 0.00`; `INT8 3.97×` (`Δ=0.0`); `Gated Router` (`1,155p`): `0.000→0.900` | [`MORBLM_EVOLUTION.md`](MORBLM_EVOLUTION.md) |
| **`IWS-01..08`** Micro-Organs | ✅ PASS | **`32 params / 128 B`** (`0%` base edit): `100.0%` на 10× OOD (`SHA-256` Text Bottleneck); `IWS-06` `100/100/98.33%`; `IWS-08` fixed-schema `MEM-10 100.0%` (`0.056s`, **130.2×**; арифм. **588.6×**) | [`stage12_13_synthesis`](reports/stage12_13_synthesis.md), [`bench`](reports/morblm_v1_performance_benchmark.json) |
| **`Stage 14.0–14.4`** Organ Compiler | ✅ PASS | 4 нові `iWSP` операції (`100%` OOD); `Guppy→Morb (91.67%)→Qwen0.5B (81.11%, +25.0 п.п.)`; авто-компілятор (`causal 11.7×`) | [`stage14_15_synthesis`](reports/stage14_15_synthesis.md) |
| **`Stage 16.3–17.9`** Runtime v1.0 | ✅ PASS | 3-функціональний transfer; композиція `94.44%`; `32B` протокол (`94.44–95.56%`); `Stage 17.2` `1056` запитів (`p99=0.023/0.373 ms`); `Stage 17.4` `err_prop=0.0`; `Stage 17.9` `300` діалогових запитів **`FP=0.0, FN=0.0`** | [`stage16_final_synthesis`](reports/stage16_final_synthesis.md), [`stage17_final_synthesis`](reports/stage17_final_synthesis.md) |
| **`Stage 18.1–18.3`** Shared Space & ASR | ⚠️ `PARTIAL` / ✅ `PASS` | `18.1–18.2b`: `negation_detect` zero-shot **`50%`** (`MorbLM/Qwen`) — виявлено *Support Coverage Requirement*; `18.3` Whisper ASR (`16` сценаріїв): **`100.0%`** | [`18.2b`](reports/stage18_2b_qwen_procrustes.json), [`18.3`](reports/stage18_3_asr_whisper_robustness.json) |

---

## Головні висновки

### Що підтверджено (Verified Findings)

1. **Причинно-значущі розріджені підграфи існують і переносяться на сліпі дані (`FGL-04/05/09/10`).** Окремі атоми SAE не є надійними zero-shot детекторами (`FGL-03`), але компактні контури (`K=4..20` на `L5`) дають сильне відновлення логітів навіть на повністю сліпому `HeldOutVault` (`PatchRec=3.3407` vs `Rand -0.0231`).
2. **Квантування має чітку фазову зону безпеки (`FGL-06`, `GEO-10`).** `Q8` (`sign=1.0`, `feat_cos=0.9995`) і `Q4` (`sign=0.9667`, `feat_cos=0.9693`) зберігають функціональну геометрію, тоді як `Q2` і `Ternary` руйнують і напрями фіч (`0.3951`), і поведінку (`0.5333` — рівень випадковості).
3. **Крос-модельне перенесення працює на рівні підпросторів, а не 1-в-1 атомів (`GEO-08c/09/11c` vs `FGL-07`).** Через поворот базису координат пряма кореляція атомів SAE слабка (`0.128–0.168`), проте вирівняне `Procrustes`/`QP`-перенесення у `matched-KL` режимі досягає статистично значущої кутової специфічності (`GEO-11c`: `0°:+2.66 / 180°:-2.70`, `HB p=0.04918`).
4. **Відокремлення пам'яті та точних обчислень радикально перевершує дрібномасштабний SFT (`MEM-07/11c`, `IWS-01..08`).** Збереження фактів у доказовому темпоральному графі (`HYP-MEM-002`: `150/150`, NL `N=240`: `1.0`) і винесення детермінованих операцій у `32-параметрові iWSP`-органи (`100%` OOD, `0%` забування) усуває головний bottleneck малих моделей без ризику катастрофічного забування `Stage 5` (`100% → 10%`).

### Що спростовано або заблоковано (Falsified / Held Back)

1. **`NO_GO_WEIGHT_UPDATE` для `MorbLM` (`FGL-10`).** Підсилення топ-8 ознак `L5` не пройшло сліпий `HeldOutVault` (`0.04 < randP95 0.0667`, `0/3` seeds). Пряма ін'єкція змін у ваги заблокована до усунення проблеми `dead features` та проходу нових гейтів.
2. **Одиночні зонди, пряме зіставлення атомів та статичний steering не надійні (`FGL-03`, `FGL-07`, `FGL-08`).** Усі три напрями лишаються `INCONCLUSIVE/FALSIFIED`: безумовний steering на `KL=0.10` має нестабільний знак між `seed` (`SAE gap=-0.0421`), тому для практичного керування потрібен контекстний gate.
3. **Заморожені вербалізатори та `PSR-01` не розв'язують проблему заземлення (`MEM-11c H2`, `PSR-01`, `ASG-05`).** Навіть із повністю валідним контекстом заморожені `GuppyLM`/`MorbLM`/`Qwen-0.5B` дають `VerbalizerAccuracy=0.0` у строгому `slot-locked` контракті (успіх системи `1.0` повністю забезпечується `Validator` + fallback). Платонічне самовдосконалення (`PSR-01`) і передбачення глобального margin із білінійних зондів (`ASG-05`) також фальсифіковані.
4. **Ванільний `TopK SAE` страждає на мертві фічі (`FGL-01`: `33.9–53.3%`).** Поки частка неактивних атомів перевищує поріг `0.15`, словник недовикористовує ємність `384→1536`, що обмежує переносимість і якість підсилення.

### Threat Model та межі застосовності

- **Підроблені або циклічні джерела:** авторитетність визначає виключно `SourceAuthorityRegistry`; `MemoryReflector` блокує автопідтвердження гіпотез зі спільним `origin_id`.
- **Часовий витік та неконсистентні відповіді:** `get_relevant_conflicts(as_of)` ізолює майбутні події (`0.0%` leakage); `EvidenceValidator` відхиляє числа зі зміненою точністю/масштабом та непідкріплені пояснення.
- **Автозапис із LLM-екстрактора вимкнено:** через низький recall `Observer v2-LLM` (`0.0–9.1%`) усі неперевірені записи блокуються hard-gate валідатором.
- **Сфера тверджень:** `MEM-07` (`150/150`) та `IWS-08` (`100%`) доводять надійність структурованої пам'яті й обчислювальних модулів, а **не** довільного розуміння відкритої природної мови малими моделями (`10M–0.5B`).

---

## Рекомендовані наступні тести — Цикл `v2.1`

Пріоритизована шестірка експериментів, безпосередньо мотивована розривами та негативними гейтами `v2.0.0-fgl` і `Stage 28`. Кожен експеримент має пройти пререєстрацію (`SHA-256` замок + `3` seeds + сліпий спліт) до запуску.

| Пріоритет | ID | Назва тесту | Яку проблему закриває | Головний критерій проходження (Gate) |
| :---: | :--- | :--- | :--- | :--- |
| **P0** | **`FGL-11`** | **Dead-Feature Cure (`AuxK` / `BatchTopK` / `JumpReLU` SAE)** | `FGL-01`: `dead=33.9–53.3%`, слабкий `Top-8` amp у `FGL-10` | `dead < 0.10`, `R² ≥ 0.93`, `KL ≤ 0.02`, повторний blind `Top-K` amp `> randP95` на `3/3` seeds |
| **P0** | **`MEM-12`** | **Slot-Locked Verbalizer Benchmark** *(схвалений крок із `FGL-10`)* | `MEM-11c H2`: `VerbalizerAccuracy = 0.0` на заморожених моделях | FSM/grammar decoding vs copy-only LoRA vs `Qwen2.5-1.5B/3B`: `VerbalizerAcc ≥ 0.90`, `SlotIntegrity ≥ 0.98`, `SemSubRate = 0.0` |
| **P1** | **`FGL-12`** | **Subspace-to-Subspace Alignment (`CCA / Procrustes / OT`)** | Розрив між `GEO-11c` (`SUPPORTED`) і `FGL-07` (`INCONCLUSIVE`) + `Stage 18.2b` Support Coverage | Перекриття класів у якорях (`±`); перевищення `shuffled_alignment` і `random_ortho` за `subspace overlap` та `transfer AUC` (`HB p < 0.05`) |
| **P1** | **`FGL-13`** | **Context-Gated Minimal-Circuit Steering (`K=4..8`)** | Розрив між `FGL-10` blind patching (`3.3407`) і `FGL-08` static steering (`-0.0421`) | Стабільний `bidir_gap > 0` на `3/3` seeds при `KL ≤ 0.10`, `collateral drift ≈ 0` на нейтральних запитах |
| **P2** | **`GEO-12`** | **Sub-4-Bit Phase Cliff (`Q4→Q3→Q2`) & Circuit-Protected Mixed Precision** | Обвал геометрії між `Q4` (`sign=0.967`) та `Q2` (`0.533`) у `FGL-06`/`GEO-10` | Утримання `<1%` причинних каналів `K=4..20` у `FP16/Q8` перемагає випадкові захищені канали на `Q2/Ternary` (`+Δsign ≥ 0.15`) |
| **P2** | **`MEM-13`** | **Open-Domain Multi-Turn `Observer v2` Stress Test** | `MEM-08b`: `unknown_attr=0/4`, низький recall `0.5B` LLM-екстрактора | `Q4` `1.5B–3B` екстрактор + `Verbatim Quote Guard` + `unknown_attr` індукція: `Trap Leak = 0%`, `OOD Recall ≥ 0.85` (UK/EN) |

---

## Екосистема та відтворюваність

<!-- CGE_RELEASES_START -->
### Актуальний стан та ключові релізи

- **Актуальна версія ядра (`VERSION`):** `v1.29.2` · **Останній реліз (тег):** **`v2.0.0-fgl`** (`main` / `ec9dcd6` → `a7b5aee`)
- **Заморожені ваги:** `GuppyLM_baseline.pt` (`immutable`), `MorbLM_v0.3c_sft.pt` (`NO_GO_WEIGHT_UPDATE`)

| Реліз / Етап | Що виконано | Ключовий результат / Вердикт | Звіт / Артефакт |
| :--- | :--- | :--- | :--- |
| **`v2.0.0-fgl`** | Пререєстрований цикл `FGL-00`–`FGL-10` (`11/11`, PR `#47`–`#70`) | `4 SUPPORTED`, `6 INCONCLUSIVE`, `1 LOCKED`; `NO_GO_WEIGHT_UPDATE` | [`reports/fgl/`](reports/fgl/) |
| **`v1.29.2`** | `Ed25519` fail-closed маніфест, `Stage 28A/B/C` (`GEO-11c`, `MEM-11c`, `PSR-01`) | `GEO-11c SUPPORTED`, `MEM-11c H1=1.0`, `PSR-01 FALSIFIED` | [`docs/STAGE28_PREREGISTRATION.json`](docs/STAGE28_PREREGISTRATION.json) |
| **`v1.29.1`** | `Stage 17.9` (300 запитів), `Stage 18.1–18.3` (Shared Space, ASR), препринт LaTeX/PDF | `Stage 17.9 FP/FN=0.0`, `ASR 100.0%` | [`docs/preprint_v1_29_1.pdf`](docs/preprint_v1_29_1.pdf) |
| **`v1.29.0`** | `MorbLM Runtime v1.0`, `Stage 16–17` (`32B` протокол, Benchmark v2) | `arith 588.6×`, `MEM-10 130.2×`, `error_prop=0.0` | [`reports/stage17_final_synthesis.md`](reports/stage17_final_synthesis.md) |
| **`v1.17.0`–`v1.28.x`** | `MEM-07` (`150/150`), `MEM-08`, `MEM-10`, `GEO-09/10/11`, `ASG-01..05` | `HYP-MEM-002` верифіковано; `GEO-11b gap=+5.434` | [`docs/EXPERIMENTS_ARCHIVE.md`](docs/EXPERIMENTS_ARCHIVE.md) |
| **`v1.5`–`v1.7`** | Базовий `GEO-01`–`GEO-08c` на `benchmark_v2_clean.jsonl` (`N=188`) | `GEO-04 R²_val=0.9633`, `GEO-08c 14/14 Rank(c)=1` | [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) |
<!-- CGE_RELEASES_END -->

### Структура репозиторію

```text
CGE-Studio/
├── app/                         # NiceGUI дашборд і read-only інспектор пам'яті (MEM-09)
├── benchmark/ causal/ core/     # Евалюатори, геометричний оптимізатор, реєстр моделей
├── database/ memory/            # SQLite provenance, темпоральний граф, Observer v2, EvidenceValidator
├── diagnostics/ donors/         # Аналіз активацій/логітів, Procrustes, крос-модельні донори
├── docs/
│   ├── assets/cge_studio_cover.png   # Титульний банер / Social Preview
│   ├── EXPERIMENTS_ARCHIVE.md        # Повний архів детальних таблиць звітів
│   ├── FGL_PREREGISTRATION.json      # SHA-256 замок циклу FGL-00..10
│   ├── STAGE28_PREREGISTRATION.json  # SHA-256 замок циклу Stage 28A/B/C
│   ├── preprint_v1_29_1.pdf / .tex   # arXiv-препринт (v1.29.1)
│   └── PREPRINT_v1_29_0*.md          # Препринт UA / EN
├── interventions/ optimization/ # Локальні втручання та контролер оптимізації
├── reports/
│   ├── fgl/                          # Пререєстровані JSON-звіти FGL-00..10 (v2.0.0-fgl)
│   ├── geo/ mem/ jet/ asg/ atg/      # Звіти Stage 18–28C
│   ├── v15/ v16/ v17/                # Звіти замороженого GEO-стека
│   └── fgl_final_synthesis.md        # Підсумок раннього exploratory FGL-циклу
├── scripts/                     # Дослідницькі скрипти та заморожені fgl_protocol.py / stage28_protocol.py
├── tests/                       # Тести інваріантів, версій та SHA-256 контрактів
├── MORBLM_EVOLUTION.md          # Журнал прикладної гілки MorbLM (Stage 0–18.2b)
├── README_MORBLM.md             # Стислий опис MorbLM Runtime v1.0
├── REPRODUCIBILITY.md           # Маніфест відтворюваності та SHA-256 артефактів
├── artifacts_manifest.json*     # Підписаний Ed25519 маніфест артефактів
└── VERSION                      # Єдине джерело версії ядра (v1.29.2)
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


> **Audit Clarification (Stage 29):** `MEM 150/150` measures *Storage / Verifier Integrity* only, NOT free-generation LLM Reader Competence. `MEM-12c/12d` `verifier_slot_locked` is now explicitly classified as `oracle_ceiling`; true non-leaky reader selection is tracked in `Stage 29` (`candidate_set_fsm`) and `reports/audit/experiment_registry.json`.


## Latest Research State: `v2.4.0-jepa-memkernel` + `CGE-UMB-02` (`90/90 pytest`, `119` indexed reports)

> **Policy:** `NO_GO_WEIGHT_UPDATE` remains active. Full verdict breakdown (`SUPPORTED` / `FALSIFIED` / `INCONCLUSIVE` / `RECORDED`) is audited automatically in `reports/audit/experiment_registry.json`.

| Track / ID | Focus | Verdict | Key Finding |
| :--- | :--- | :---: | :--- |
| **`CGE-JEPA-01` (P0)** | Predictive Latent Geometry + OOD + Collapse Audit | `INCONCLUSIVE` | No collapse (`std >= 0.21`), high `cos (0.91–0.93)`, but low OOD `top-1 (0.115–0.182)` vs linear (`0.120–0.167`) |
| **`MEM-14` (P0)** | Compact Memory (`MemKernel 128KB/256KB`) vs `MEM Graph` vs `Flat RAG` | `SUPPORTED` | `MemKernel Acc = 1.0000` at `1,070 B` (`3.69 B/fact`, 20× smaller than `MEM Graph`) vs `Flat RAG 0.6194` |
| **`CGE-UMB-01` (P1)** | Universal Modification Benchmark (`IA³`, `LoRA`, `Steering`, `GOR`) | `SUPPORTED` | All 4 hit `ID/OOD = 1.0000` with zero forgetting; `GOR/Steering` use `1.5 KB` vs `LoRA 13.5 KB` |
| **`CGE-UMB-02` (P1)** | Hard Stage 21 OOD Negation (`IA³`, `LoRA`, `Steering`, `GOR`, `ROME`, `TTT`) | `FALSIFIED` | All 6 latent methods hit `ID 0.96–1.00` but drop to `OOD 0.41–0.51` (confirming need for `Stage 21b` verifier) |

## Latest Audited State: `v2.4.0-jepa-memkernel` + Audit Fixes (`92/92 pytest`, `119` indexed reports, `19` Evidence Graph hypotheses)

> **Policy:** `NO_GO_WEIGHT_UPDATE` remains active. All audited hypotheses (including `FALSIFIED` and `INCONCLUSIVE`) are SHA-256 verified in `reports/audit/Research_Evidence_Graph.json` and `reports/audit/experiment_registry.json`.

| Track / ID | Focus | Verdict | Key Finding |
| :--- | :--- | :---: | :--- |
| **`Stage 34 / GEO-12A` (Fix)** | Quantized Representation & Organ Transfer (Fake Quant, Backbone FP32) | `SUPPORTED` | True orthogonal Hadamard padding (`384->512`, `896->1024`) + 4-level `Q2`; `TransferAcc=1.00` |
| **`MEM-13` (Rerun)** | Selective Reader Competence (`abstain_bias` passthrough verified) | `INCONCLUSIVE` | `Qwen cov=0.63/sel_acc=0.57` at `bias=-6`; `MorbLM cov=0.33..0.97` (`sel_acc<=0.14`) |
| **`CGE-JEPA-01` (P0)** | Predictive Latent Geometry + OOD + Collapse Audit | `INCONCLUSIVE` | No collapse (`std>=0.21`), `cos=0.91–0.93`, but low OOD `top-1 (0.115–0.182)` vs linear (`0.120–0.167`) |
| **`MEM-14` (P0)** | Compact Memory (`MemKernel 128KB/256KB`) vs `MEM Graph` vs `Flat RAG` | `SUPPORTED` | `MemKernel Acc=1.0000` at `1,070 B` (`3.69 B/fact`, 20× smaller than `MEM Graph`) vs `Flat RAG 0.6194` |
| **`CGE-UMB-01` (P1)** | Universal Modification Benchmark (`IA³`, `LoRA`, `Steering`, `GOR`) | `SUPPORTED` | All 4 hit `ID/OOD=1.0000`, zero forgetting; `GOR/Steering 1.5 KB` vs `LoRA 13.5 KB` |
| **`CGE-UMB-02` (P1)** | Hard Stage 21 OOD Negation (`IA³`, `LoRA`, `Steering`, `GOR`, `ROME`, `TTT`) | `FALSIFIED` | All 6 latent methods hit `ID 0.96–1.00` but drop to `OOD 0.41–0.51` (confirming need for `Stage 21b` verifier) |

## Latest Release: `v2.3.0-audit-verified` (P0–P2 Audit Fixes, Stage 29–34)

> **Versioning Note:** GitHub releases (`v2.1.0` -> `v2.3.0-audit-verified`) track research milestones; internal report schemas retain the locked core protocol version (`repo_version`). All `115` reports are indexed in `reports/audit/experiment_registry.json` with explicit verdict counts (`SUPPORTED` / `FALSIFIED` / `INCONCLUSIVE` / `RECORDED`). Open tracks are tracked in [`docs/RESEARCH_GAP_REGISTER.md`](docs/RESEARCH_GAP_REGISTER.md).

| Stage / ID | Focus | Verdict | Key Finding |
| :--- | :--- | :---: | :--- |
| **Stage 29 (P0)** | MEM Gold-Leakage Audit | `FALSIFIED` | Non-leaky `candidate_set_fsm`: `0.27–0.43` vs `oracle_ceiling 1.00` (proves reader != verifier) |
| **MEM-13 (P1)** | Selective Reader (Coverage-Risk) | `INCONCLUSIVE` | `GuppyLM cov=0.93/risk=0.74`, `MorbLM cov=0.33/risk=0.92`, `Qwen cov=0.00` |
| **Stage 30 (P1)** | Bidirectional Organ Transfer | `SUPPORTED` | `Procrustes 0.95–1.00`, `CCA 1.00` vs `Rand/Shuf 0.44–0.69` (asymmetric `causal_flip 0.21–0.80`) |
| **Stage 32 (P2)** | Functional Organ Compression | `INCONCLUSIVE` | At 90% pruning, `Random (0.95–0.98) >= Act/Fisher (0.79–0.94)` (distributed signal) |
| **Stage 34 / GEO-12A (P2)** | Quantization Invariant Transfer | `SUPPORTED` | `TransferAcc = 1.00` across `FP32..Ternary_Rotated`; `Ternary_Rotated causal_flip = 1.00` |

## MEM-12..12c: Cross-Model Evidence Transfer & Reader Competence (Frozen Weights)

> **Policy:** `NO_GO_WEIGHT_UPDATE` — backbone weights (`GuppyLM_baseline`, `MorbLM_v0.3c_sft`, `Qwen2.5-0.5B-Instruct`) remain strictly frozen.  
> **Metric separation:** *Storage / Verifier Integrity* is reported separately from *Free-Greedy Reader Competence*.

| Stage | Protocol (3 seeds: `42, 137, 2026`) | Free Greedy (`ValAcc`) | Slot-Locked / Calibrated (`ValAcc` / `SlotInt`) | Key Finding |
| :--- | :--- | :---: | :---: | :--- |
| **MEM-12** | `PrefixTrieFSM` (`[v1, ABSTAIN]`) | `0.00–0.42` | `0.00–0.75` / **`1.00`** | Eliminates semantic substitution (`0.00`); exposes `MorbLM` over-abstention (`ValAcc=0.00`). |
| **MEM-12b** | `ABSTAIN` logit-bias + `verifier_exact_slot` | `0.00–0.42` | **`1.00`** / **`1.00`** (`exact_slot`) | Bias `-4.0` lifts `Qwen` to `1.00`; bias `-10.0` lifts `MorbLM` `0.00 → 0.72`; `verifier_exact_slot` = `1.00` on all 3 models. |
| **MEM-12c** | Temporal + Provenance (`VALUE \| SRC`) + Contradiction | `0.00` | **`1.00`** (`Val/Prov/Temp/Con`, `Unsup=0.00`) | Tokenizer-safe `VALUE \| SRC` proves cross-model evidence transfer without weight updates. |
