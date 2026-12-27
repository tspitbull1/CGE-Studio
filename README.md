<p align="center">
  <img src="docs/assets/cge_studio_cover.png" alt="CGE Studio — Causal Geometric Engineering & Feature Geometry Lab" width="100%">
</p>

<h1 align="center">CGE Studio — Causal Geometric Engineering &amp; Feature Geometry Lab</h1>

<p align="center">
  <strong>CPU-first дослідницька лабораторія механістичної інтерпретованості, геометрії меж рішень, MemKernel, модульних органів та доказової пам'яті — без модифікації базових ваг моделей.</strong>
</p>

[![CGE Studio CI (pytest)](https://github.com/tspitbull1/CGE-Studio/actions/workflows/ci.yml/badge.svg)](https://github.com/tspitbull1/CGE-Studio/actions/workflows/ci.yml)
[![Latest Release v2.4.0-jepa-memkernel](https://img.shields.io/badge/release-v2.4.0--jepa--memkernel-2dd4bf)](https://github.com/tspitbull1/CGE-Studio/releases/tag/v2.4.0-jepa-memkernel)
[![Core Version v1.29.2](https://img.shields.io/badge/core-v1.29.2-3b82f6)](VERSION)
[![Evidence Graph 20 Audited](https://img.shields.io/badge/evidence%20graph-20%20audited%20(12%2B%20%2F%208%20neg)-10b981)](reports/audit/Research_Evidence_Graph.json)
[![121 SHA-256 Reports](https://img.shields.io/badge/reports-121%20SHA--256-0ea5e9)](reports/audit/experiment_registry.json)
[![MorbLM Gate NO_GO_WEIGHT_UPDATE](https://img.shields.io/badge/MorbLM%20gate-NO__GO__WEIGHT__UPDATE-f59e0b)](#паспорт-рішення-morblm-go--no-go)
[![Base Weights Frozen](https://img.shields.io/badge/base%20weights-frozen%20(0%25%20edit)-8b5cf6)](docs/FGL_PREREGISTRATION.json)
![CPU-First FP32](https://img.shields.io/badge/compute-CPU--first%20FP32-64748b)

<p align="center">
  <a href="#про-проєкт">Огляд</a> ·
  <a href="#актуальний-цикл-v23v24--аудит-фікси-pr-112138">Цикл v2.3–v2.4+</a> ·
  <a href="#цикл-v21v22-pr-73109">v2.1–v2.2</a> ·
  <a href="#feature-geometry-lab-fgl-00--fgl-10-release-v200-fgl">FGL 00..10</a> ·
  <a href="#зведена-карта-базових-треків">Базові результати</a> ·
  <a href="#головні-висновки-та-чесні-обмеження">Обмеження</a> ·
  <a href="#автономний-застосунок-cge-bench-порівняння-llm">CGE-Bench</a> ·
  <a href="#висновки-та-рекомендації-v25-roadmap">Висновки й v2.5</a> ·
  <a href="#релізи-структура-та-запуск">Запуск</a>
</p>

---

## Про проєкт

**CGE Studio** (`Core: v1.29.2`, останній реліз: **`v2.4.0-jepa-memkernel`**, актуальний `main` + аудит-фікси `PR #139`) — відкрита локальна CPU-first лабораторія для дослідження представлень, причинних контурів, квантування, компактної пам'яті (`MemKernel`), латентного передбачення (`JEPA`) і модульних мікро-органів у малих мовних моделях (`GuppyLM`, `MorbLM`, `Qwen2.5-0.5B/1.5B`) **без зміни базових ваг (`NO_GO_WEIGHT_UPDATE`)**.

### Наукові принципи та анти-інфляційний протокол

- **Незмінні базові ваги (`NO_GO_WEIGHT_UPDATE`):** `GuppyLM_baseline.pt` (`10,348,032` параметрів, `SHA-256: ea3ad7c4245722790c54154add639b854e719d42059fdb6d74ff2b3757d47432`) і `MorbLM_v0.3c_sft.pt` / `MorbLM_v0.4b_sft.pt` залишаються замороженими (`weights_modified=False`, `0%` змін).
- **Модульні органи та `iWSP` поверх замороженого ядра:** замість ризикованого Full SFT (який спричиняє забування у `MorbLM_v0.5`) застосовуються компактні зовнішні органи — портативні геометричні органи (`GOR`, `Socket`), `32B` латентний протокол обміну та детермінований **`iWSP`** (`Stage 22` Decimal AST: `1.00`, `0%` забування).
- **Суворе розмежування метрик (`Stage 29`):** *Storage / Verifier Integrity* (`150/150` у `MEM-07`, `1.00` у `oracle_ceiling`, а також **`MEM-14` `MemKernel` storage-only** без LLM-читача й `>128 KB` eviction) завжди відокремлюється від справжньої не-витікаючої *LLM Reader Competence* (`free_greedy`, `candidate_set_fsm`).
- **Аудит доказів (`Evidence Graph`):** [`reports/audit/Research_Evidence_Graph.json`](reports/audit/Research_Evidence_Graph.json) перевіряє **`20` гіпотез** (`12 SUPPORTED`, `8 NEG/INC`) за ланцюгом `Hypothesis → Script (SHA-256) → Report (SHA-256) → Verdict`, а [`reports/audit/experiment_registry.json`](reports/audit/experiment_registry.json) індексує **`121`** JSON-звіт (`Indexed ≠ Verified`).
- **Відкриті методологічні застереження:** у **`FGL-11c`** витік калібрування `theta` на `X_ev` виправлено кодом (+ AST-тест), але потрібен локальний перезапуск на `CGE_DATA` з живим `KL`; **`Stage 21c`** (`1.00` на 48 фразах UK/EN) обмежений in-file keyword-маркерами й потребує сліпого `Stage 21d`.
- **Замки пререєстрації:** [`docs/FGL_PREREGISTRATION.json`](docs/FGL_PREREGISTRATION.json), [`docs/STAGE28_PREREGISTRATION.json`](docs/STAGE28_PREREGISTRATION.json) та `Ed25519`-маніфест (`artifacts_manifest.json.sig`).

| Репозиторій | Роль | Вміст |
| :--- | :--- | :--- |
| **[`CGE-Studio`](https://github.com/tspitbull1/CGE-Studio)** *(цей репозиторій)* | **Дослідницька лабораторія** | `FGL-00..11c`, `GEO-01..12A`, `MEM-01..14`, `Stage 19–34`, `CGE-JEPA-01`, `CGE-UMB-01/02`, `ATG/JET/ASG/PSR`, `MorbLM Modular Runtime CLI`, `Evidence Graph`, NiceGUI інспектор `app/` та автономний **`cge_bench/`**. |
| **[`morblm-evolution-stage0`](https://github.com/tspitbull1/morblm-evolution-stage0)** | **Прикладна еволюція MorbLM і Runtime v1.0** | Окремий прикладний трек на основі досліджень CGE Studio: `Stage 0–5`, `GOR`, `iWSP`, `Stage 14–18`, `32B`-протокол, Whisper ASR. Журнал: [`MORBLM_EVOLUTION.md`](MORBLM_EVOLUTION.md), [`README_MORBLM.md`](README_MORBLM.md). |

---

## Актуальний цикл: `v2.3`–`v2.4+` & Аудит-фікси (`PR #112`–`#138+`)

Усі експерименти виконані на **заморожених вагах** (`3` seeds: `42, 137, 2026`, `NO_GO_WEIGHT_UPDATE`). Повний трекер: [`docs/RESEARCH_ROADMAP.md`](docs/RESEARCH_ROADMAP.md) та [`docs/RESEARCH_GAP_REGISTER.md`](docs/RESEARCH_GAP_REGISTER.md).

| Етап / ID | PR | Вердикт | Ключові метрики та чесні обмеження | Звіт |
| :--- | :---: | :---: | :--- | :--- |
| **`Stage 29` (P0 Audit)** | `#107` | ❌ **`FALSIFIED`** | **Аудит витоку gold:** не-витікаючий `candidate_set_fsm`: `Guppy 26.67%` (`val 38.9%`), `Morb 43.33%` (`val 5.6%`), `Qwen-0.5B 40.0%` (`val 0.0%`) vs `oracle_ceiling 100%` | [`Stage29`](reports/mem/Stage29_MEM_Gold_Leakage_Audit.json) |
| **`MEM-13` (Rerun)** | `#109/#132` | 🟡 `INCONCLUSIVE` | `abstain_bias` passthrough виправлено й перезапущено на `CGE_DATA`: `Qwen cov=0.633 / sel_acc=0.571` (`bias=-6`), `Morb cov=0.333..0.967` (`sel_acc<=0.143`), `Guppy cov=0.933..1.00` (`sel_acc=0.233..0.258`) | [`MEM13`](reports/mem/MEM13_Selective_Reader_Coverage_Risk.json) |
| **`Stage 30` (P1)** | `#112` | ✅ `SUPPORTED` | Двонапрямлене перенесення (`Guppy↔Morb↔Qwen`): `Procrustes 0.954–1.00`, `CCA 1.00` vs `Rand/Shuf 0.435–0.69` (асиметричний `causal_flip 0.435–0.796` у Procrustes) | [`Stage30`](reports/transfer/Stage30_Bidirectional_Causal_Portability.json) |
| **`Stage 32` (P2)** | `#114` | 🟡 `INCONCLUSIVE` | Стиснення органа (pruning): на `90%` розрідженості `Random (0.954–0.982) ≥ Act/Fisher (0.787–0.944)` — сигнал розподілений | [`Stage32`](reports/compression/Stage32_Functional_Organ_Compression.json) |
| **`Stage 34 / GEO-12A`** | `#116/#130` | ✅ `SUPPORTED` | Fake-quant представлень і лінійного органа (істинний ортогональний Hadamard padding `384→512`, `896→1024`, 4-рівневий `Q2`): `TransferAcc=1.00` по `FP32..Ternary_Rotated` (`causal_flip=1.00` на `Ternary_Rotated`) | [`Stage34`](reports/quant/Stage34_GEO12_Quantization_Transfer.json) |
| **`CGE-JEPA-01` (P0)** | `#120` | 🟡 `INCONCLUSIVE` | Немає колапсу (`std_min ≥ 0.207`), високий `cos=0.911–0.929`, але низький OOD `top-1` (`0.115–0.182`) проти лінійного (`0.120–0.167`) | [`JEPA01`](reports/jepa/CGE_JEPA01_Predictive_Latent_Geometry.json) |
| **`MEM-14` (P0)** | `#122` | ✅ `SUPPORTED` | **Storage-only** (`zlib` KV-сховище без LLM-читача): `MemKernel Acc=1.00` при **`1,070 B`** (`3.69 B/fact`, у `20×` менше за `MEM Graph 21,520 B`) vs `Flat RAG 0.6194`; `128KB/256KB` обидва `1,070 B` (eviction ще не навантажувався) | [`MEM14`](reports/mem/MEM14_MemKernel_vs_Graph_RAG.json) |
| **`CGE-UMB-01` (P1)** | `#124` | ✅ `SUPPORTED` | Усі 4 методи (`IA³`, `LoRA`, `Steering`, `GOR`) дають `ID/OOD=1.00`, `forgetting=0.0`; `GOR/Steering 1.5 KB` vs `LoRA 13.5 KB` | [`UMB01`](reports/benchmark/CGE_UMB01_Universal_Benchmark.json) |
| **`CGE-UMB-02` (P1)** | `#126` | ❌ **`FALSIFIED`** | Складне заперечення `Stage 21` для **6** латентних методів (`IA³`, `LoRA`, `Steering`, `GOR`, `ROME`, `TTT`): `ID 0.963–1.00`, але **`OOD 0.407–0.509`** | [`UMB02`](reports/benchmark/CGE_UMB02_Hard_OOD_ROME_TTT.json) |
| **`FGL-11c` (P1)** | `#136` | 🟡 *Patched / rerun needed* | Попередній JSON (`MorbLM L4`, `L0=24.0`): `JumpReLU dead=0.42%, R²=0.9368` vs `AuxK dead=29.1%`. **Аудит виявив витік `theta` на `X_ev` і відсутність живого `KL`** — калібрування `theta` перенесено суворо на `X_tr` + AST-тест; потрібен перезапуск на `CGE_DATA` | [`FGL11c`](reports/fgl/FGL11c_Sparsity_Matched_SAE.json) |
| **`Stage 21c` (P1)** | `#138` | ✅ `SUPPORTED` *(scoped)* | `1.00` на 48 фразах UK/EN (`affirmation`, `direct`, `epistemic`, `double`, `causal`). **Застереження:** keyword-маркери підібрані до того самого 48-елементного набору; для чесного OOD потрібен сліпий `Stage 21d` | [`Stage21c`](reports/semantic/Stage21c_Naturalistic_Negation_OOD.json) |

---

## Цикл `v2.1`–`v2.2` (`PR #73`–`#109`)

| Етап | PR | Вердикт | Ключові метрики та застереження | Звіт |
| :--- | :---: | :---: | :--- | :--- |
| **`MEM-12`** Slot-Locked | `#75` | 🟡 `INCONCLUSIVE` | `PrefixTrieFSM` прибирає `SemSub` (`0.00`); `ValAcc`: `Guppy 0.75`, `Morb 0.00`, `Qwen 0.417` | [`MEM12`](reports/mem/MEM12_SlotLocked_Verbalizer.json) |
| **`MEM-12b`** Calibration | `#76` | ✅ `SUPPORTED` | `bias=-4.0`: `Qwen→1.00`; `bias=-10.0`: `Morb→0.722`; `verifier_exact_slot = 1.00` (**`oracle_ceiling`** за `Stage 29`) | [`MEM12b`](reports/mem/MEM12b_AbstainCalibration_VerifierLock.json) |
| **`MEM-12c`** Transfer | `#79/#80` | ✅ `SUPPORTED` | `free_greedy = 0.00`; `VALUE \| SRC` = `1.00` під **`verifier_slot_locked` (`oracle_ceiling`)** | [`MEM12c`](reports/mem/MEM12c_CrossModel_Evidence_Transfer.json) |
| **`Stage 19 / MEM-12d`** | `#90` | ✅ `SUPPORTED` | `Graph Ret=1.00`, `free E2E=0.00–0.167`; `verifier_locked = 1.00` (**`oracle_ceiling`**) | [`MEM12d`](reports/mem/MEM12d_Reader_Competence_MultiHop.json) |
| **`FGL-11`** (`Stage 23`) | `#91` | 🟡 `INCONCLUSIVE` | Мала `L4` вибірка: `TopK dead=56.95%`, `AuxK dead=51.41%`, `BatchTopK dead=69.51%` | [`FGL11`](reports/fgl/FGL11_DeadFeature_Cure.json) |
| **`FGL-11b`** Full Cache | `#103` | ✅ `SUPPORTED` | Повний `FGL-00 L4` (`14,036` tok): `JumpReLU dead=0.0%, R²=0.9791, KL=0.0199` (*застереження:* щільне `L0=209.81`, in-sample, `seed 137 KL=0.0208`); `AuxK dead=17.75%` (`L0=15.81`) | [`FGL11b`](reports/fgl/FGL11b_FullCache_SAE.json) |
| **`Stage 20`** Transfer 2.0 | `#92` | ✅ `SUPPORTED` | `Procrustes 1.00`, `SharedLatent 0.958–1.00` vs `Random/Shuf 0.278–0.653` (*застереження:* баг `ECE` → `≈0.50` у скрипті) | [`Stage20`](reports/transfer/Stage20_Portable_Organ_Transfer2.json) |
| **`Stage 21` / `21b`** | `#93/#101` | ❌ `FALS` / ✅ `SUP` | Лінійний зонд `28.2%–66.7%` (`Morb TPR=0.0`); шаблонний `Stage 21b` verifier `1.00` (обмежений 6 синтетичними шаблонами) | [`Stage21b`](reports/semantic/Stage21b_Structured_Semantic_Verifier.json) |
| **`Stage 22`** iWSP 2.0 | `#97` | ✅ `SUPPORTED` | Decimal AST + `%` + units + prose guard: **`1.00`** по 8 категоріях vs `float 0.7104` (без унарного `+`) | [`Stage22`](reports/iwsp/Stage22_iWSP_Compositional_Arithmetic.json) |
| **`Stage 24`** Packet 32B | `#98` | ✅ `SUPPORTED` | `32B int8`: `99.6–100%` vs `Random 32B 11.7%` (синтетичні Gaussian-стани, ще не живі `L5`) | [`Stage24`](reports/transfer/Stage24_Organ_Communication_Protocol.json) |
| **Modular Runtime CLI** | `#105/#132` | ✅ Active | Єдиний CLI (`Router + iWSP + Stage 21b + Multi-hop Memory + 32B packet`), детермінований вибір джерел | [`morblm_modular_runtime.py`](scripts/morblm_modular_runtime.py) |

---

## Feature Geometry Lab (`FGL-00` → `FGL-10`, Release `v2.0.0-fgl`)

Пререєстрований цикл на незмінному `GuppyLM_baseline.pt` (`weights_modified=False`, `HeldOutVault N=240` відкрито один раз у `FGL-10`).

| Етап | PR | Експеримент | Вердикт | Ключовий виміряний результат |
| :--- | :---: | :--- | :---: | :--- |
| **`FGL-00`** | `#47` | Пререєстрація, SHA-256 замки, `HeldOutVault` | 🔒 `LOCKED` | `Dev N=480`, `Vault N=240` (0% перетину), кеш `L2/L4/L5` (`14,036` tok/layer) |
| **`FGL-01`** | `#49` | `TopK SAE` (`384→1536`, `k=16/32`) | 🟡 `INCONCLUSIVE` | `L5 k=32`: `R²=0.928` (`>PCA 0.8774`), `KL=0.01591`, **`dead=0.3392`** (`>0.15`) |
| **`FGL-02`** | `#51` | `MLP Transcoder` (`384→768→384`, `L4/L5`) | 🟡 `INCONCLUSIVE` | `L5`: `LogitRec=0.9705`, `dead=0.0616`, але щільний `linear_mlp=0.9779` |
| **`FGL-03`** | `#53` | Contrastive Discovery (`4` сімейства) | 🟡 `INCONCLUSIVE` | Max `Top1=0.6001` (`f#837`), `Top5=0.6985`, `HB_p=0.826448` |
| **`FGL-04`** | `#55` | Attribution Graphs & Patching (`K≤20`) | ✅ `SUPPORTED` | `L4=1.8916` (`Rand 0.0765`), **`L5=2.4709`** (`Rand 0.3184`, `Shuf -0.0318`) |
| **`FGL-05`** | `#57` | Ablation & Amplification (`K=8`) | ✅ `SUPPORTED` | `L5`: `Nec=0.0977` + `Suff=0.2635` (`NLL/d2 drift=0.0`) |
| **`FGL-06`** | `#59/#62` | Cross-Layer & Quant (`Q8/Q4/Q2`) | ✅ `SUPPORTED` | `Q8 sign=1.0`, **`Q4 sign=0.9667`**, `Q2=0.5333` |
| **`FGL-07`** | `#64` | Cross-Model SAE Alignment | 🟡 `INCONCLUSIVE` | `MorbLM=0.1677`, `Qwen=0.1284` |
| **`FGL-08`** | `#66` | Matched-KL Steering & `LoReFT` (`KL=0.10`) | 🟡 `INCONCLUSIVE` | `SAE=-0.0421`, `LoReFT=-0.0270`, `Dense=+0.0073` (`cal_fail=0`) |
| **`FGL-09`** | `#68` | Feature Composition & Minimal Circuits | ✅ `SUPPORTED` | `triple=[837,475,1120]`: `joint3=0.1607`, **мінімальний контур `K=4`** |
| **`FGL-10`** | `#70` | Blind `HeldOutVault` & Go/No-Go | 🟡 `INCONCLUSIVE` | `Vault PatchRec=3.3407`, але **`Top8 Amp=0.04`** (`<P95 0.0667`, `0/3` seeds) |

> **Примітка:** ранній дослідницький (exploratory) цикл `FGL-01..10` гілки MorbLM задокументований окремо в [`reports/fgl_final_synthesis.md`](reports/fgl_final_synthesis.md).

### Паспорт рішення `MorbLM` (`Go / No-Go`)

- **Статус:** **`NO_GO_WEIGHT_UPDATE`** — пряме оновлення ваг `MorbLM_v0.3c_sft.pt` заблоковано (`approved_for_morblm_next_phase: []`).
- **Підтверджено:** розріджений підграф `K=4..20` на `L5` узагальнюється на сліпий `HeldOutVault` (`PatchRec=3.3407`); `Q8/Q4` зберігають геометрію і знак логітів.
- **Заблоковано:** `FGL-07` (1-в-1 зіставлення атомів), `FGL-08` (статичний steering `KL=0.10`), `FGL-03` (одиночні zero-shot зонди), `FGL-10` (підсилення `Top-8`), а також `oracle_ceiling` як замінник компетенції читача (`Stage 29`).

---

## Зведена карта базових треків

Повні потабличні матриці та per-seed значення: **[`docs/EXPERIMENTS_ARCHIVE.md`](docs/EXPERIMENTS_ARCHIVE.md)**.

| Трек | Ключові етапи та результати | Звіти |
| :--- | :--- | :--- |
| **`GEO-01`–`GEO-11c`** | `GEO-04` Fisher curvature (`R²_val = 0.9633`); `GEO-07` (`Entropy AUROC=0.901`); `GEO-08c` (`14/14 Rank(c)=1`); `GEO-10` `Q4` safe vs `Q2/Ternary` cliff; `GEO-11b` (`gap=+5.434`); `GEO-11c` `MorbLM→Qwen0.5B` **`SUPPORTED`** (`HB p=0.04918`) | [`v15/`](reports/v15/), [`v16/`](reports/v16/), [`v17/`](reports/v17/), [`geo/`](reports/geo/) |
| **`MEM-01`–`MEM-11c`** | `MEM-Integrity` `19/19`; **`MEM-07`** **`150/150` (`100.0%` *Storage / Verifier Integrity*, `0.0%` Future Fact Leakage vs `Flat RAG 28.0%`)**; `MEM-08` `24/24`; `MEM-10` Blind (`N=360`): `Morb 0.0`, `Qwen-0.5B 0.017`, `Qwen-1.5B 0.514` (`val 0.028`); `MEM-11c` `H1=1.0` vs `H2=0.0` | [`mem/`](reports/mem/) |
| **`ATG / JET / ASG / PSR`** | `ATG-180` synthetic (`JET R²=0.9982`, `p-adic=1.0`); `ASG-03b` bridge `0.677`; `ASG-04` `Qwen0.5B L10`: `2nd=1.0` vs `1st=0.67`; `ASG-05` `FALSIFIED_OR_INCONCLUSIVE`; `PSR-01` **`FALSIFIED`** (`0.0–0.014`) | [`atg/`](reports/atg/), [`jet/`](reports/jet/), [`asg/`](reports/asg/) |
| **`MorbLM Stage 0–18`** | `Stage 4b` (`94.53%`) vs `Stage 5` Full SFT (`13%`, забування `100%→10%`); `GOR-04` (`0.57` vs `0.00`); `IWS-01..08` (`32p / 128B`, `100%` OOD, `588.6×` / `130.2×`); `Stage 17.9` (`300` запитів, `FP/FN=0.0`); `Stage 18.3` Whisper ASR **`100.0%`** | [`MORBLM_EVOLUTION.md`](MORBLM_EVOLUTION.md), [`stage17`](reports/stage17_final_synthesis.md) |

---

## Головні висновки та чесні обмеження

### Підтверджено
1. **Декомпозиція й компактна пам'ять перемагають дрібномасштабний SFT.** Доказовий граф (`HYP-MEM-002`: `150/150`), `MemKernel` (`MEM-14`: `1,070 B` storage-only) і `iWSP`-органи (`Stage 22`: `1.00`, `0%` забування) працюють без зміни ваг ядра.
2. **Латентні методи не вирішують складне заперечення (`CGE-UMB-02`, `Stage 21`).** Усі 6 методів (`IA³`, `LoRA`, `Steering`, `GOR`, `ROME`, `TTT`) дають `ID 0.96–1.00`, але падають до `OOD 0.41–0.51` — потрібен зовнішній символьний/структурований верифікатор.
3. **Крос-модельне перенесення працює у вирівняних підпросторах (`GEO-11c`, `Stage 20`, `Stage 30`, `Stage 34 / GEO-12A`),** а не через 1-в-1 зіставлення атомів SAE (`FGL-07`).
4. **Причинні контури `K=4..20` переносяться на сліпий `HeldOutVault` (`FGL-04/05/09/10`),** а фазова межа квантування — `Q4` (`FGL-06`, `GEO-10`).

### Спростовано, обмежено або потребує перезапуску
- **`Stage 29`:** у чесному `candidate_set_fsm` заморожені `GuppyLM`/`MorbLM`/`Qwen-0.5B` дають **`26.67%–43.33%`** — `MEM-07 (150/150)` і `MEM-12c/12d` `verifier_slot_locked` є виміром цілісності сховища/`oracle_ceiling`, а не компетенції читача.
- **`MEM-13`:** після фіксу `abstain_bias` найкращий компроміс у `Qwen-0.5B` — `cov=0.633 / sel_acc=0.571` (`risk=0.429`); малі `10M` моделі лишаються низькими (`≤0.26`).
- **`FGL-11c`:** витік калібрування `theta` на `X_ev` виправлено + AST-тест; потрібен локальний перезапуск на `CGE_DATA` і додавання живого `KL`-тесту (та перевірка на `GuppyLM_baseline.pt`).
- **`Stage 21c`:** `1.00` отримано під 48 речень того самого файлу (keyword markers) — потрібен сліпий незалежний `Stage 21d`.
- **`Stage 20` / `Stage 24` / `MEM-14` / `FGL-11b`:** `ECE` баг у `Stage 20`, синтетичні Gaussian-стани у `Stage 24`, storage-only (без читача й eviction) у `MEM-14`, щільне `L0=209.81` in-sample у `FGL-11b`.
- **Негативні гіпотези в реєстрі:** `H-FGL10`, `H-FGL11`, `H-ST21`, `H-ST29`, `H-MEM13`, `H-ST32`, `H-JEPA01`, `H-UMB02`.

---

## Відкриті прогалини — Черга `v2.5`

| Пріоритет | Трек | Завдання та критерій успіху |
| :---: | :--- | :--- |
| **P0** | **`FGL-11c` rerun + KL** | Локально перезапустити пропатчений `run_fgl11c_sparsity_matched_sae.py` на `CGE_DATA` (без витоку `theta`), додати живий `KL ≤ 0.02` і контроль на `GuppyLM_baseline.pt`, потім додати `H-FGL11C` в `Evidence Graph` |
| **P0** | **`Stage 21d` Blind Negation** | Незалежний сліпий набір UK/EN (`≥300` фраз, авторські шаблони ізольовані від коду) + відокремити `double_negation` (позитивне vs негативне заперечення) |
| **P1** | **`MEM-14b` Reader + Eviction** | Реальний не-витікаючий `candidate_set_fsm` читач поверх `MemKernel` + навантаження понад `128 KB` (eviction policy) + детермінований вибір джерел |
| **P1** | **`Stage 20b` / `Stage 24b`** | Новий скрипт із виправленим `ECE = abs(acc - confidence)` і перевірка `32B` пакета на живих `L5` активаціях |
| **P2** | **`GEO-12B` / `GEO-12C` / `GEO-13` / `GEO-14`** | Sub-4-bit cliff на перплексії, circuit-protected mixed precision, `162–172 KB` reasoning organ transfer та структурний MoE pruning |

---

## Автономний застосунок CGE-Bench (Порівняння LLM)

**`cge-bench`** ([`cge_bench/README.md`](cge_bench/README.md)) — автономний Linux-застосунок (**`FastAPI` + `uvicorn` + zero-build офлайн ES2022/HTML/CSS/SVG SPA без зовнішніх CDN**, мова за замовчуванням **UK** із перемикачем **UK / EN**, плюс **headless CLI**), який індексує **усі 192 тести** `CGE-Studio` (`135` `scripts/run_*.py` + `11` додаткових eval/audit скриптів + `46` `tests/test_*.py`) і автоматично підбирає сумісні тести під обрані мовні моделі.

> **Статус гілки / PR:** пакет `cge_bench/` наразі розміщений у гілці **`feat/standalone-bench-app`** (відкритий PR `#140` поверх змерджених аудит-фіксів PR `#139`). До злиття PR `#140` у `main` при автономному встановленні передавайте `--branch feat/standalone-bench-app`.

### Встановлення через термінал і основні команди

```bash
git clone --branch feat/standalone-bench-app https://github.com/tspitbull1/CGE-Studio.git
cd CGE-Studio
bash cge_bench/install.sh              # auto CUDA (cu124) / CPU; uv з fallback на python3 -m venv
bash cge_bench/install.sh --dry-run    # план без змін на диску
bash cge_bench/install.sh --cpu        # або --cuda (PyTorch cu124 wheel index)
bash cge_bench/install.sh --uninstall  # (--purge додатково очищує дані/кеш XDG)
```

- Підтримує `--branch <ref>` (для автономного `git clone --depth 1` поза чекаутом) та `--repo <path>`.
- Встановлюється у XDG **`~/.local/share/cge-bench/venv`** із лаунчером **`~/.local/bin/cge-bench`**.
- **CLI-команди:** `cge-bench doctor` · `catalog` · `models` · `serve` · `run` · `report` (`--fmt json|md|html|all` / `--out-dir`) · `upload`.

### Двовіконний робочий процес

1. **Вікно 1 (`#models` — Моделі та залізо):** проба `CPU`/`SIMD`/`RAM`/`disk`/`GPU` і локальних активів (`CGE_DATA`, `guppylm`, `MorbLM`), 6 CPU-friendly пресетів (`tiny-gpt2`, `SmolLM2-135M/360M`, `Qwen2.5-0.5B/1.5B`, `TinyLlama-1.1B`), пошук/завантаження з HuggingFace Hub (SSE), реєстрація локальних HF-директорій / `.pt` / `.pth` / `.gguf` і зовнішніх OpenAI/Ollama API.
2. **Вікно 2 (`#arena` — Арена тестів і звіт):** матриця сумісності 192 тестів із причинами пропуску, живий запуск через SSE із таймаутами й чистим скасуванням, двоосьові картки вердиктів, офлайн SVG-графіки порівняння всіх обраних моделей поруч (`pass / positive / latency / throughput`), двомовний висновок (`UK`/`EN`) з `head_to_head` дельтами й експорти **JSON / Markdown / HTML**.

### Ключові принципи роботи

- **Чесне порівняння кількох локальних HF-моделей (`UniversalModelAdapter`):** зондує **усі обрані локальні white-box HF-моделі (до 4)** поруч на реальних `_PROBE_PROMPTS`, токенізованих локальним `AutoTokenizer` (детермінований fallback лише для синтетичних моделей без файлів токенізатора), вимірюючи `throughput`, `latency`, ентропію, logit margin, анізотропію та ефективний ранг прихованих станів і косинусну стабільність INT8-округлення логітів. Прогони явно позначаються **`HF_ADAPTED_NON_CANONICAL`** — вони не підміняють канонічні скрипти `GuppyLM`/`MorbLM`.
- **Black-box API (OpenAI-сумісні / Ollama):** HTTP text-gen зонд затримки та доступності для тестів `TEXT_GEN_ONLY` (без white-box хуків чи логітів; API-ключ ніколи не зберігається).
- **Повна двоосьова шкала вердиктів (`ExecutionStatus ≠ ScientificVerdict`):** `POSITIVE_SUPPORTED`, `POSITIVE_PASS`, `CONTRACT_VERIFIED`, `PARTIAL`, `INCONCLUSIVE`, `RECORDED_NO_THRESHOLD`, `ORACLE_CEILING_ONLY`, `NEGATIVE_FALSIFIED`, `NEGATIVE_FAIL`, `STUB_EXCLUDED` (плюс `NOT_APPLICABLE` при пропуску/помилці).
- **Універсальний запуск і owner-only GitHub upload:** застосунок працює без GitHub-токена для будь-якого користувача Linux. Пряме завантаження у `tspitbull1/CGE-Studio` (гілка **`benchmark-results`**, ніколи не `main`/`master` і без `force: true`; бандл містить `run.json`, `report_uk.md`, `report_en.md`, `report_uk.html`, `report_en.html`, `manifest.json`) має **потрійний замок власника**: `login.lower() == "tspitbull1"`, `id == 353578039`, `permissions.push == true` (`0600` зберігання токена, `HTTP 403` для всіх інших).

### Чесні обмеження портативності (`cge-bench`)

| Режим / ресурс | Покриття | Примітка |
| :--- | :---: | :--- |
| **Портативний CPU + довільні HF-моделі** | `NO_LLM` (20) + портативні `pytest` + `HF_ADAPTED_NON_CANONICAL` | Працює одразу без приватних даних; `HF_ADAPTED_NON_CANONICAL` дає універсальний геометричний профіль, а не канонічні експерименти `GuppyLM`/`MorbLM`. |
| **Канонічні `GuppyLM` / `MorbLM` / `FGL` скрипти** | `122` потребують `CGE_DATA`, `113` — `guppylm`, `31` — FGL locks | Без локальних активів чесно позначаються як несумісні (`MISSING_CGE_DATA` / `MISSING_GUPPYLM` / `MISSING_DATASET`). |
| **Спеціалізовані залежності** | `18` — `scipy`, `1` — `onnxruntime` | Опційні пакети поза базовим списком `install.sh` (потрібні лише для відповідних тестів). |
| **Black-box API / пам'ять CPU** | Тільки `TEXT_GEN_ONLY` (8 записів у каталозі) | Немає доступу до активацій/логітів; локальне завантаження ваг у `FP32` обмежується вільною RAM CPU. |

---

## Висновки та рекомендації (`v2.5` Roadmap)

- **Що надійно підтверджено на заморожених вагах (`NO_GO_WEIGHT_UPDATE`):** декомпозиція через зовнішні модулі (`iWSP`, `GOR`, `32B` протокол) і структурована пам'ять (`MEM-07`, storage-only `MEM-14`) уникають катастрофічного забування; причинні контури `K=4..20` (`FGL-04/05/09/10`) переносяться на сліпий `HeldOutVault`; фазова межа квантування — `Q4`.
- **Де зафіксовано чесні межі й негативні результати (`8/20` в `Evidence Graph`):** латентні методи не витримують складне заперечення (`CGE-UMB-02`: `OOD 0.407–0.509`), заморожені читачі під не-витікаючим `candidate_set_fsm` обмежені `26.67%–43.33%` (`Stage 29`), а `oracle_ceiling` та storage-only метрики не можна прирівнювати до компетенції читача.
- **Пріоритетні кроки на цикл `v2.5`:**
  1. **P0:** перезапустити пропатчений `FGL-11c` локально на `CGE_DATA` (без витоку `theta`) із живим `KL ≤ 0.02` і контролем на `GuppyLM_baseline.pt`; провести незалежний сліпий **`Stage 21d`** (`≥300` UK/EN фраз, ізольованих від коду верифікатора).
  2. **P1:** побудувати **`MEM-14b`** (реальний не-витікаючий LLM-читач поверх `MemKernel` + `>128 KB` eviction-тест), **`Stage 20b`** (виправлений `ECE`) та **`Stage 24b`** (`32B` пакет на живих `L5`-активаціях).
  3. **P2:** виконати **`GEO-12B/12C/13/14`** (sub-4-bit cliff на перплексії, circuit-protected mixed precision, перенесення `162–172 KB` органу, структурний MoE pruning) та розширити незалежну перевірку довільних HF-моделей через **`cge-bench`**.

---

## Релізи, структура та запуск

<!-- CGE_RELEASES_START -->
### Актуальний стан та ключові релізи

- **Версія ядра (`VERSION`):** `v1.29.2` · **Останній тег:** **`v2.4.0-jepa-memkernel`** (+ `#130`–`#139` та `cge-bench` у PR `#140`)
- **Evidence Graph:** `20` гіпотез (`12 SUPPORTED`, `8 NEG/INC`) · **Registry:** **`121`** SHA-256 звіт · **Політика:** `NO_GO_WEIGHT_UPDATE`

| Реліз / Етап | Що виконано | Ключовий результат / Вердикт | Артефакт |
| :--- | :--- | :--- | :--- |
| **`post-v2.4.0`** | `#130` Hadamard fix, `#132` `MEM-13` rerun, `#134` EG, `#136` `FGL-11c`, `#138` `Stage 21c`, `#139` аудит-фікси | `EG=20`, `Reg=121` (clean); `FGL-11c` leakage fixed (rerun pending) | [`Research_Evidence_Graph.json`](reports/audit/Research_Evidence_Graph.json) |
| **`v2.4.0-jepa-memkernel`** | `CGE-JEPA-01`, `MEM-14`, `CGE-UMB-01`, `CGE-UMB-02` | `MEM-14 1,070 B`, `UMB-01 1.00`, `UMB-02 FALSIFIED`, `JEPA-01 INC` | [`docs/RESEARCH_GAP_REGISTER.md`](docs/RESEARCH_GAP_REGISTER.md) |
| **`v2.3.0-audit-verified`** | `Stage 29`, `Stage 30`, `Stage 32`, `Stage 34 / GEO-12A` | `Stage 29 FALS`, `Stage 30/34 SUP`, `Stage 32 INC` | [`docs/RESEARCH_ROADMAP.md`](docs/RESEARCH_ROADMAP.md) |
| **`v2.1`–`v2.2`** | `MEM-12..12d`, `FGL-11/11b`, `Stage 20–24`, `Modular Runtime CLI` | `Stage 22 1.00`, `Stage 24 32B 99.6%`, `Stage 21 FALS` | [`morblm_modular_runtime.py`](scripts/morblm_modular_runtime.py) |
| **`v2.0.0-fgl`** | Пререєстрований цикл `FGL-00`–`FGL-10` (`11/11`) | `4 SUPPORTED`, `6 INCONCLUSIVE`, `1 LOCKED`; `NO_GO_WEIGHT_UPDATE` | [`reports/fgl/`](reports/fgl/) |
| **`v1.5`–`v1.29.2`** | `GEO-01..11c`, `MEM-01..11c` (`150/150`), `ASG/JET/PSR`, `Runtime v1.0`, препринт | `GEO-04 R²=0.9633`, `Stage 17.9 FP/FN=0.0`, `ASR 100.0%` | [`docs/EXPERIMENTS_ARCHIVE.md`](docs/EXPERIMENTS_ARCHIVE.md) |
<!-- CGE_RELEASES_END -->

### Структура репозиторію

```text
CGE-Studio/
├── .github/workflows/ci.yml      # GitHub Actions CI (portable pytest на CPU)
├── app/                          # NiceGUI дашборд і read-only інспектор пам'яті
├── benchmark/ causal/ core/      # Евалюатори, геометричний оптимізатор, реєстр моделей
├── cge_bench/                    # Автономний 2-віконний LLM-бенчмарк (FastAPI + офлайн SPA + CLI)
├── database/ memory/             # SQLite provenance, темпоральний граф, Observer v2, EvidenceValidator
├── diagnostics/ donors/          # Аналіз активацій/логітів, Procrustes, крос-модельні донори
├── docs/
│   ├── assets/                   # cge_studio_cover.png
│   ├── EXPERIMENTS_ARCHIVE.md    # Архів детальних таблиць v1.5–v2.0.0-fgl
│   ├── RESEARCH_ROADMAP.md       # Поточний трекер v2.0–v2.5
│   ├── RESEARCH_GAP_REGISTER.md  # Реєстр відкритих прогалин
│   ├── FGL_PREREGISTRATION.json  # SHA-256 замок циклу FGL-00..10
│   ├── STAGE28_PREREGISTRATION.json
│   └── preprint_v1_29_1.pdf / .tex
├── reports/
│   ├── audit/                    # Research_Evidence_Graph.json, experiment_registry.json
│   ├── benchmark/ compression/   # CGE-UMB-01/02, Stage 32
│   ├── fgl/ geo/ jepa/ quant/    # FGL-00..11c, GEO, JEPA-01, Stage 34 / GEO-12A
│   ├── iwsp/ mem/ semantic/ transfer/ # Stage 20–24, MEM-01..14, Stage 29, Stage 30
│   └── v15/ v16/ v17/ jet/ asg/ atg/
├── scripts/                      # Дослідницькі скрипти, аудит-білдери, morblm_modular_runtime.py
├── tests/                        # Портативні інваріанти, AST-регресії та live-тести
├── requirements.txt              # CPU-залежності для CI та локального запуску
├── REPRODUCIBILITY.md            # Маніфест відтворюваності та SHA-256 артефактів
└── VERSION                       # Єдине джерело версії ядра (v1.29.2)
```

### Швидкий старт

```bash
git clone https://github.com/tspitbull1/CGE-Studio.git
cd CGE-Studio
pip install -r requirements.txt

# 1. Портативна перевірка (ідентична GitHub Actions CI, без CGE_DATA)
pytest -v \
  --ignore=tests/test_fgl00_prereg_invariants.py \
  --ignore=tests/test_fgl01_sae_invariants.py \
  --ignore=tests/test_fgl02_transcoder_invariants.py \
  --ignore=tests/test_fgl03_contrastive_invariants.py \
  --ignore=tests/test_fgl04_attribution_invariants.py \
  -k "not test_morblm_v1_missing_bundle_compare_views_safe"

# 2. Перезапуск виправленого FGL-11c (локально з CGE_DATA)
python scripts/run_fgl11c_sparsity_matched_sae.py

# 3. Запуск модульного когнітивного рантайму
python scripts/morblm_modular_runtime.py "(347 + 589) - 126"

# 4. Автономний 2-віконний бенчмарк порівняння LLM (гілка PR #140)
bash cge_bench/install.sh && cge-bench serve
```

> **Документація:** [`cge_bench/README.md`](cge_bench/README.md) · [`docs/RESEARCH_ROADMAP.md`](docs/RESEARCH_ROADMAP.md) · [`docs/RESEARCH_GAP_REGISTER.md`](docs/RESEARCH_GAP_REGISTER.md) · [`docs/EXPERIMENTS_ARCHIVE.md`](docs/EXPERIMENTS_ARCHIVE.md) · [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) · [`MORBLM_EVOLUTION.md`](MORBLM_EVOLUTION.md) · [`README_MORBLM.md`](README_MORBLM.md) · [`docs/preprint_v1_29_1.pdf`](docs/preprint_v1_29_1.pdf)
