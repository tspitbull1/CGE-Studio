<p align="center">
  <img src="docs/assets/cge_studio_cover.png" alt="CGE Studio — Causal Geometric Engineering & Feature Geometry Lab" width="100%">
</p>

<h1 align="center">CGE Studio — Causal Geometric Engineering &amp; Feature Geometry Lab</h1>

<p align="center">
  <strong>CPU-first дослідницька лабораторія механістичної інтерпретованості, геометрії меж рішень, модульних мікро-органів та доказової пам'яті — без модифікації базових ваг моделей.</strong>
</p>

<p align="center">
  <a href="https://github.com/tspitbull1/CGE-Studio/actions/workflows/ci.yml"><img src="https://github.com/tspitbull1/CGE-Studio/actions/workflows/ci.yml/badge.svg" alt="CGE Studio CI (pytest)"></a>
  <a href="https://github.com/tspitbull1/CGE-Studio/releases/tag/v2.2.0-modular-runtime"><img src="https://img.shields.io/badge/release-v2.2.0--modular--runtime-2dd4bf" alt="Latest Release v2.2.0-modular-runtime"></a>
  <a href="VERSION"><img src="https://img.shields.io/badge/core-v1.29.2-3b82f6" alt="Core Version v1.29.2"></a>
  <a href="#feature-geometry-lab-fgl-00--fgl-10-release-v200-fgl"><img src="https://img.shields.io/badge/FGL-00..11b-0ea5e9" alt="FGL 00..11b"></a>
  <a href="#паспорт-рішення-morblm-go--no-go"><img src="https://img.shields.io/badge/MorbLM%20gate-NO__GO__WEIGHT__UPDATE-f59e0b" alt="MorbLM Gate NO_GO_WEIGHT_UPDATE"></a>
  <a href="reports/audit/Research_Evidence_Graph.json"><img src="https://img.shields.io/badge/evidence%20graph-11%20audited%20(7%2B%20%2F%204%20neg)-10b981" alt="Evidence Graph 11 Audited"></a>
  <a href="docs/FGL_PREREGISTRATION.json"><img src="https://img.shields.io/badge/base%20weights-frozen%20(0%25%20edit)-8b5cf6" alt="Base Weights Frozen"></a>
  <img src="https://img.shields.io/badge/compute-CPU--first%20FP32-64748b" alt="CPU-First FP32">
</p>

<p align="center">
  <a href="#про-проєкт">Огляд</a> ·
  <a href="#актуальний-цикл-v21v22--stage-29-audit">Цикл v2.1–v2.2 &amp; Stage 29</a> ·
  <a href="#feature-geometry-lab-fgl-00--fgl-10-release-v200-fgl">FGL 00..10</a> ·
  <a href="#зведена-карта-базових-треків">Базові результати</a> ·
  <a href="#головні-висновки-та-чесні-обмеження">Висновки й аудит</a> ·
  <a href="#наступні-кроки--цикл-v23">Наступні кроки</a> ·
  <a href="#релізи-структура-та-запуск">Запуск</a>
</p>

---

## Про проєкт

**CGE Studio** (`Core: v1.29.2`, останній тег: **`v2.2.0-modular-runtime`**, останні аудити на `main`: **`Stage 29`**, **`MEM-13`**) — відкрита локальна CPU-first лабораторія для дослідження представлень, причинних контурів, модульних мікро-органів і доказової пам'яті в компактних мовних моделях (`GuppyLM`, `MorbLM`, `Qwen2.5-0.5B/1.5B`) **без зміни базових ваг (`NO_GO_WEIGHT_UPDATE`)**.

### Наукові принципи та анти-інфляційний протокол

- **Незмінні ваги:** `GuppyLM_baseline.pt` (`10,348,032` параметрів, `SHA-256: ea3ad7c4245722790c54154add639b854e719d42059fdb6d74ff2b3757d47432`) і `MorbLM_v0.3c_sft.pt` лишаються замороженими (`weights_modified=False`).
- **Суворе розмежування метрик (посилено в `Stage 29`):** *Storage / Verifier Integrity* (`150/150` у `MEM-07`, `1.00` у `oracle_ceiling`) завжди відокремлюється від справжньої не-витікаючої *Reader Competence* (`free_greedy` і `candidate_set_fsm`).
- **Автоматизований аудит доказів:** [`reports/audit/Research_Evidence_Graph.json`](reports/audit/Research_Evidence_Graph.json) пов'язує `Hypothesis → Script (SHA-256) → Report (SHA-256) → Verdict` і зберігає негативні/невизначені вердикти (`FALSIFIED` / `INCONCLUSIVE`) без ретуші.
- **Замки пререєстрації:** [`docs/FGL_PREREGISTRATION.json`](docs/FGL_PREREGISTRATION.json), [`docs/STAGE28_PREREGISTRATION.json`](docs/STAGE28_PREREGISTRATION.json) та `Ed25519`-маніфест (`artifacts_manifest.json.sig`).

| Репозиторій | Роль | Вміст |
| :--- | :--- | :--- |
| **[`CGE-Studio`](https://github.com/tspitbull1/CGE-Studio)** *(цей репозиторій)* | **Дослідницька лабораторія** | `FGL-00..11b`, `GEO-01..11c`, `MEM-01..13`, `Stage 19–24`, `Stage 29`, `ATG/JET/ASG/PSR`, `MorbLM Modular Runtime CLI`, `Research Evidence Graph`, NiceGUI інспектор `app/`. |
| **[`morblm-evolution-stage0`](https://github.com/tspitbull1/morblm-evolution-stage0)** | **Прикладна еволюція MorbLM і Runtime v1.0** | Окремий прикладний трек на основі досліджень CGE Studio: `Stage 0–5`, `GOR`, `iWSP`, `Stage 14–18`, `32B`-протокол, Whisper ASR. Журнал у цьому репо: [`MORBLM_EVOLUTION.md`](MORBLM_EVOLUTION.md), [`README_MORBLM.md`](README_MORBLM.md). |

---

## Актуальний цикл: `v2.1`–`v2.2` + `Stage 29` Audit

Усі експерименти нижче виконані на **заморожених вагах** (`3` seeds: `42, 137, 2026`, `NO_GO_WEIGHT_UPDATE`). Поточна дорожня карта відстежується в [`docs/RESEARCH_ROADMAP.md`](docs/RESEARCH_ROADMAP.md).

| Етап | PR | Вердикт | Ключові метрики та чесні застереження | Звіт |
| :--- | :---: | :---: | :--- | :--- |
| **`MEM-12`** Slot-Locked | `#75` | 🟡 `INCONCLUSIVE` | `PrefixTrieFSM` прибирає `SemSub` (`0.00`); `ValAcc`: `Guppy 0.75`, `Morb 0.00`, `Qwen 0.4167` (`Abst=1.00`, `SlotInt=1.00`) | [`MEM12`](reports/mem/MEM12_SlotLocked_Verbalizer.json) |
| **`MEM-12b`** Calibration | `#76` | ✅ `SUPPORTED` | `bias=-4.0` підіймає `Qwen → 1.00`; `bias=-10.0` підіймає `Morb 0.00→0.7222`; `verifier_exact_slot = 1.00` (**`oracle_ceiling`** за `Stage 29`) | [`MEM12b`](reports/mem/MEM12b_AbstainCalibration_VerifierLock.json) |
| **`MEM-12c`** Transfer | `#79/#80` | ✅ `SUPPORTED` | `free_greedy = 0.00`; формат `VALUE \| SRC` дає `1.00` лише під **`verifier_slot_locked` (`oracle_ceiling`)** | [`MEM12c`](reports/mem/MEM12c_CrossModel_Evidence_Transfer.json) |
| **`Stage 19 / MEM-12d`** | `#90` | ✅ `SUPPORTED` | Розділяє `Ret/Read/E2E` (6 категорій, incl. `MULTI_HOP`): `Graph` `Ret=1.00`, `free E2E=0.00–0.1667`; `verifier_locked = 1.00` (**`oracle_ceiling`**) | [`MEM12d`](reports/mem/MEM12d_Reader_Competence_MultiHop.json) |
| **`Stage 29` (P0 Audit)** | `#107` | ❌ **`FALSIFIED`** | **Аудит витоку gold:** не-витікаючий `candidate_set_fsm` (`≥2` дистрактори + `ABSTAIN`): `Guppy 26.67%` (`val 38.9%`), `Morb 43.33%` (`val 5.6%`), `Qwen 40.0%` (`val 0.0%`) vs `oracle_ceiling 100%` | [`Stage29`](reports/mem/Stage29_MEM_Gold_Leakage_Audit.json) |
| **`MEM-13`** Coverage-Risk | `#109` | 🟡 `INCONCLUSIVE` | Записаний JSON мав **баг** (`abstain_bias` не передавався → пласка крива); **баг виправлено у скрипті**, потрібен локальний перезапуск на `CGE_DATA` | [`MEM13`](reports/mem/MEM13_Selective_Reader_Coverage_Risk.json) |
| **`FGL-11`** (`Stage 23`) | `#91` | 🟡 `INCONCLUSIVE` | `L4` мала вибірка: `TopK dead=56.95%`, `AuxK dead=51.41%` (`KL=0.0034`), `BatchTopK dead=69.51%` | [`FGL11`](reports/fgl/FGL11_DeadFeature_Cure.json) |
| **`FGL-11b`** Full Cache | `#103` | ✅ `SUPPORTED` | Повний `FGL-00 L4` (`14,036` tok): `JumpReLU dead=0.0%, R²=0.9791, KL=0.0199` (*застереження:* щільне `L0=209.81`, in-sample, `seed 137 KL=0.0208`, `stab=0.2259`); `AuxK dead=17.75%` (`L0=15.81`) | [`FGL11b`](reports/fgl/FGL11b_FullCache_SAE.json) |
| **`Stage 20`** Transfer 2.0 | `#92` | ✅ `SUPPORTED` | 4 пари моделей: `Procrustes 1.00`, `SharedLatent 0.958–1.00`, `Socket 0.917–1.00` vs `Random/Shuffled 0.278–0.653` (*застереження:* баг формули `ECE` у скрипті → `≈0.50`) | [`Stage20`](reports/transfer/Stage20_Portable_Organ_Transfer2.json) |
| **`Stage 21`** OOD Neg | `#93` | ❌ **`FALSIFIED`** | Лінійний зонд на 6 невидимих структурах (`N=540`): `Guppy 28.22%`, `Morb 66.67%` (`TPR=0.0`), `Qwen 49.11%` | [`Stage21`](reports/semantic/Stage21_Semantic_Generalization.json) |
| **`Stage 21b`** Verifier | `#101` | ✅ `SUPPORTED` | Structured Semantic Verifier: **`1.0000`** (`+0.3333` vs Stage 21). *Обмеження:* правила налаштовані під 6 синтетичних шаблонів Stage 21 (пропускають вільні `"не є"`, `"не активний"`, `"хибне"`) | [`Stage21b`](reports/semantic/Stage21b_Structured_Semantic_Verifier.json) |
| **`Stage 22`** iWSP 2.0 | `#97` | ✅ `SUPPORTED` | Exact Decimal AST + `%` + units + prose guard: **`1.0000`** по 8 категоріях vs `float eval 0.7104` (*дрібниця:* бракує унарного `+`) | [`Stage22`](reports/iwsp/Stage22_iWSP_Compositional_Arithmetic.json) |
| **`Stage 24`** Packet 32B | `#98` | ✅ `SUPPORTED` | `32B int8`: `Ans 99.63%, Unc 99.81%, Prov 100%, CausalFlip 99.63%` vs `Random 32B 11.67%` (*обмеження:* синтетичні Gaussian-стани, ще не живі `L5`) | [`Stage24`](reports/transfer/Stage24_Organ_Communication_Protocol.json) |
| **Modular Runtime CLI** | `#105` | ✅ Active | Єдиний CLI (`Router + Prose Guard + iWSP + Stage 21b + Multi-hop Memory + 32B packet`); детермінований вибір джерела виправлено | [`morblm_modular_runtime.py`](scripts/morblm_modular_runtime.py) |
| **Evidence Graph** | `#99` | ✅ `PASS` | **`11`** перевірених гіпотез (`7 SUPPORTED`, `4 NEG/INC`: `H-FGL10`, `H-FGL11`, `H-ST21`, `H-ST29`), SHA-256 аудит у CI | [`Research_Evidence_Graph.json`](reports/audit/Research_Evidence_Graph.json) |

---

## Feature Geometry Lab (`FGL-00` → `FGL-10`, Release `v2.0.0-fgl`)

Пререєстрований цикл на незмінному `GuppyLM_baseline.pt` (`weights_modified=False`, `HeldOutVault N=240` відкрито один раз у `FGL-10`).

| Етап | PR | Експеримент | Вердикт | Ключовий виміряний результат |
| :--- | :---: | :--- | :---: | :--- |
| **`FGL-00`** | `#47` | Пререєстрація, SHA-256 замки, `HeldOutVault` | 🔒 `LOCKED` | `Dev N=480`, `Vault N=240` (0% перетину), кеш `L2/L4/L5` (`14,036` tok/layer) |
| **`FGL-01`** | `#49` | `TopK SAE` (`384→1536`, `k=16/32`) | 🟡 `INCONCLUSIVE` | `L5 k=32`: `R²=0.928` (`>PCA 0.8774`), `KL=0.01591`, але **`dead=0.3392`** (`>0.15`) |
| **`FGL-02`** | `#51` | `MLP Transcoder` (`384→768→384`, `L4/L5`) | 🟡 `INCONCLUSIVE` | `L5`: `LogitRec=0.9705`, `dead=0.0616`, але щільний `linear_mlp=0.9779` |
| **`FGL-03`** | `#53` | Contrastive Discovery (`4` сімейства) | 🟡 `INCONCLUSIVE` | Max `Top1=0.6001` (`f#837`), `Top5=0.6985`, `HB_p=0.826448`; `value_vs_abstain` `FALSIFIED` |
| **`FGL-04`** | `#55` | Attribution Graphs & Patching (`K≤20`) | ✅ `SUPPORTED` | `L4=1.8916` (`Rand 0.0765`), **`L5=2.4709`** (`Rand 0.3184`, `Shuf -0.0318`) |
| **`FGL-05`** | `#57` | Ablation & Amplification (`K=8`) | ✅ `SUPPORTED` | `L5`: `Nec=0.0977` (`>P95 0.0496`) + `Suff=0.2635` (`>P95 0.0756`), `NLL/d2 drift=0.0` |
| **`FGL-06`** | `#59/#62` | Cross-Layer & Quant (`Q8/Q4/Q2`) | ✅ `SUPPORTED` | `L2→L4=0.3555`, `L4→L5=0.3364`; `Q8 sign=1.0`, **`Q4 sign=0.9667`**, `Q2=0.5333` |
| **`FGL-07`** | `#64` | Cross-Model SAE Alignment | 🟡 `INCONCLUSIVE` | Пряма кореляція атомів слабка: `MorbLM=0.1677`, `Qwen=0.1284` |
| **`FGL-08`** | `#66` | Matched-KL Steering & `LoReFT` (`KL=0.10`) | 🟡 `INCONCLUSIVE` | Нестабільно між `seed` (`cal_fail=0`): `SAE=-0.0421`, `LoReFT=-0.0270`, `Dense=+0.0073` |
| **`FGL-09`** | `#68` | Feature Composition & Minimal Circuits | ✅ `SUPPORTED` | `triple=[837,475,1120]`: `joint3=0.1607` (`>P95 0.0385`), **мінімальний контур `K=4`** |
| **`FGL-10`** | `#70` | Blind `HeldOutVault` & Go/No-Go | 🟡 `INCONCLUSIVE` | `Vault PatchRec=3.3407` (`Rand -0.0231`), але **`Top8 Amp=0.04`** (`<P95 0.0667`, `0/3` seeds) |

> **Примітка:** таблиця вище описує **пререєстрований цикл `v2.0.0-fgl`** (`reports/fgl/`). Ранній дослідницький цикл `FGL-01..10` гілки MorbLM задокументовано окремо в [`reports/fgl_final_synthesis.md`](reports/fgl_final_synthesis.md).

### Паспорт рішення `MorbLM` (`Go / No-Go`)

- **Статус:** **`NO_GO_WEIGHT_UPDATE`** — пряме оновлення ваг `MorbLM_v0.3c_sft.pt` заблоковано (`approved_for_morblm_next_phase: []`).
- **Підтверджено:** причинний підграф `K=4..20` на `L5` узагальнюється на сліпий `HeldOutVault` (`PatchRec=3.3407`); `Q8/Q4` зберігають геометрію і знак логітів.
- **Заблоковано:** `FGL-07` (1-в-1 зіставлення атомів), `FGL-08` (статичний steering `KL=0.10`), `FGL-03` (одиночні zero-shot зонди), `FGL-10` (підсилення `Top-8`), а після `Stage 29` — і використання `oracle_ceiling` як доказу читання.

---

## Зведена карта базових треків

Повні потабличні матриці та per-seed значення збережені в **[`docs/EXPERIMENTS_ARCHIVE.md`](docs/EXPERIMENTS_ARCHIVE.md)**.

| Трек | Ключові етапи та результати | Звіти |
| :--- | :--- | :--- |
| **`GEO-01`–`GEO-11c`** | `GEO-04` Fisher curvature (`R²_val = 0.9633`); `GEO-07` Blind conflict (`Entropy AUROC=0.901`); `GEO-08c` same-boundary QP (`14/14 Rank(c)=1`, `cos=+0.3425`); `GEO-10` `Q4` safe vs `Q2/Ternary` cliff; `GEO-11b` (`gap=+5.434`); `GEO-11c` `MorbLM→Qwen0.5B` **`SUPPORTED`** (`0°:+2.66 / 180°:-2.70`, `HB p=0.04918`) | [`reports/v15/`](reports/v15/), [`v16/`](reports/v16/), [`v17/`](reports/v17/), [`geo/`](reports/geo/) |
| **`MEM-01`–`MEM-11c`** | `MEM-Integrity` `19/19`; **`MEM-07`** **`150/150` (`100.0%` *Storage / Verifier Integrity*, `0.0%` Future Fact Leakage vs `Flat RAG 28.0%`)**; `MEM-08` Guard Stress `24/24`; `MEM-10` Blind (`N=360`): `Morb 0.0`, `Qwen-0.5B 0.0167`, `Qwen-1.5B 0.5139` (`val 0.0278`); `MEM-11c` NL `H1=1.0` (`SUPPORTED`) vs frozen `H2=0.0` (`FALSIFIED`) | [`reports/mem/`](reports/mem/) |
| **`ATG / JET / ASG / PSR`** | `ATG-180` synthetic (`JET R²=0.9982`, `p-adic=1.0`); `ASG-03b` bridge `0.6769` vs `indep 0.4967`; `ASG-04` Fact-Swap `Qwen0.5B L10`: `2nd=1.0` vs `1st=0.67`; `ASG-05` `FALSIFIED_OR_INCONCLUSIVE`; `PSR-01` **`FALSIFIED`** (`Exact 0.0–0.0139`) | [`reports/atg/`](reports/atg/), [`jet/`](reports/jet/), [`asg/`](reports/asg/) |
| **`MorbLM Stage 0–18`** | `Stage 4b` (`stage2_v1 94.53%`) vs `Stage 5` Full SFT (`13%`, забування `100%→10%`); `GOR-04` (`0.57` vs `0.00`); `GOR-05` (`INT8 3.97×`); `GOR-06b` router (`0→0.90`); `IWS-01..08` (`32p / 128B`, `100%` OOD, `588.6×` / `130.2×`); `Stage 17.9` (`300` запитів, `FP/FN=0.0`); `Stage 18.2b` *Support Coverage*; `Stage 18.3` Whisper ASR **`100.0%`** | [`MORBLM_EVOLUTION.md`](MORBLM_EVOLUTION.md), [`stage17`](reports/stage17_final_synthesis.md) |

---

## Головні висновки та чесні обмеження

### Підтверджено
1. **Декомпозиція перемагає дрібномасштабний SFT.** Доказовий граф (`HYP-MEM-002`: `150/150` *Storage Integrity*), точні `Decimal` `iWSP`-органи (`Stage 22`: `1.00`, `0%` забування) і модульний роутинг з `32B`-пакетом дозволяють досягати надійності без зміни ваг ядра.
2. **Розріджені причинні контури існують (`FGL-04/05/09/10`).** Підграфи `K=4..20` на `L5` переносяться на сліпий `HeldOutVault` (`PatchRec=3.3407`), тоді як окремі атоми не є надійними детекторами (`FGL-03`).
3. **Крос-модельне перенесення працює у вирівняних підпросторах (`GEO-11c`, `Stage 20`), а не 1-в-1 по атомах (`FGL-07`).**
4. **Фазова межа квантування — `Q4` (`FGL-06`, `GEO-10`).** `Q8` (`sign=1.0`) і `Q4` (`sign=0.9667`) зберігають геометрію; `Q2/Ternary` руйнують її (`0.5333`).

### Виявлено аудитом, спростовано або обмежено
1. **`Stage 29`: `oracle_ceiling` ≠ компетенція моделі.** І `MEM-07 (150/150)`, і `verifier_slot_locked` у `MEM-12c/12d` вимірюють цілісність сховища/валідатора. У чесному `candidate_set_fsm` заморожені `GuppyLM`/`MorbLM`/`Qwen-0.5B` дають лише **`26.67%–43.33%`** (`val 0.0%–38.9%`).
2. **`MEM-13` баг виправлено, потрібен перезапуск.** Через відсутній аргумент `abstain_bias=bias` опублікований `MEM13_Selective_Reader_Coverage_Risk.json` містить ідентичні значення на всіх 5 точках — його не можна використовувати для висновків до локального перезапуску на `CGE_DATA`.
3. **Методологічні застереження `FGL-11b` / `Stage 20` / `Stage 21b` / `Stage 22` / `Stage 24`:**
   - `FGL-11b` `JumpReLU`: `dead=0.0%` отримано при **`L0=209.81`** (у ~13× щільніше за `AuxK L0=15.81`), in-sample, `seed 137 KL=0.0208`, низька стабільність (`0.2259`).
   - `Stage 20`: формула `ECE` у `eval_probs` порівнює точність із `probs.mean()` замість confidence — потребує патчу й перезапуску (скрипт навмисно не змінено, щоб зберегти SHA-256 `H-ST20`).
   - `Stage 21b`: `1.00` отримано на 6 синтетичних шаблонах Stage 21; довільні українські заперечення (`"не є"`, `"не активний"`, `"не підтверджено"`, `"хибне"`) дають false-positive `affirmation`.
   - `Stage 22`: `_eval_decimal_ast` не підтримує унарний `+` (`"+5 + 3" → ABSTAIN`).
   - `Stage 24`: тестувався на синтетичних Gaussian-прототипах, не на живих `L5` активаціях.
4. **Негативні гіпотези збережено відкрито:** `FGL-10` (`NO_GO_WEIGHT_UPDATE`), `FGL-11` (`INCONCLUSIVE`), `Stage 21` (`FALSIFIED`), `Stage 29` (`FALSIFIED`), `PSR-01` (`FALSIFIED`), `ASG-05` (`FALSIFIED_OR_INCONCLUSIVE`).

---

## Наступні кроки — Цикл `v2.3`

| Пріоритет | Крок | Мета та критерій успіху |
| :---: | :--- | :--- |
| **P0** | **Локальний перезапуск `MEM-13`** | Перегенерувати `MEM13_Selective_Reader_Coverage_Risk.json` на `CGE_DATA` з виправленим `abstain_bias=bias` і додати `H-MEM13` у `Research Evidence Graph` |
| **P0** | **`Stage 20b` (ECE fix) & `Stage 24b` (Live `L5`)** | Виправити `ECE = abs(acc - confidence)` в окремому новому скрипті (без зламу SHA-256 `H-ST20`) і перевірити `32B` пакет на реальних `L5` станах |
| **P1** | **`FGL-11c` Sparsity-Matched HeldOut SAE** | Порівняти `AuxK` vs `JumpReLU` при фіксованому **`L0 ≤ 32`** на окремому validation-спліті (`dead < 0.10`, `R² ≥ 0.93`, `KL ≤ 0.02`, `stab ≥ 0.50`) |
| **P1** | **`Stage 21c` Blind Naturalistic Negation** | Сліпий набір із 300+ вільних українських/англійських заперечень поза шаблонами Stage 21 + pure-Python імпорт для `morblm_modular_runtime.py` |
| **P1** | **`MEM-14` Non-Leaky Reader Scaling** | Перевірити `candidate_set_fsm` (`Stage 29`) на `Qwen2.5-1.5B/3B` і copy-only LoRA (за окремим `Go/No-Go`), не змінюючи базовий `GuppyLM`/`MorbLM` |
| **P2** | **`FGL-13` / `GEO-12`** | Context-gated steering мінімального контуру `K=4..8` і `circuit-protected` квантування на межі `Q4→Q3→Q2` |

---

## Релізи, структура та запуск

<!-- CGE_RELEASES_START -->
### Актуальний стан та ключові релізи

- **Версія ядра (`VERSION`):** `v1.29.2` · **Останній тег:** **`v2.2.0-modular-runtime`** (+ `Stage 29` `#107` і `MEM-13` `#109`)
- **Evidence Graph:** `11` перевірених гіпотез (`7 SUPPORTED`, `4 NEG/INC`) · **Політика:** `NO_GO_WEIGHT_UPDATE`

| Реліз / Етап | Що виконано | Ключовий результат / Вердикт | Артефакт |
| :--- | :--- | :--- | :--- |
| **`post-v2.2.0`** | `Stage 29` Gold-Leakage Audit (`#107`), `MEM-13` (`#109`), аудит-фікси | `Stage 29 FALSIFIED`; `MEM-13` bias-баг виправлено | [`Stage29`](reports/mem/Stage29_MEM_Gold_Leakage_Audit.json) |
| **`v2.2.0-modular-runtime`** | `Stage 21b`, `FGL-11b`, `MorbLM Modular Runtime CLI` | `Stage 21b 1.00` (template); `JumpReLU dead=0.0%` (`L0=209.8`) | [`morblm_modular_runtime.py`](scripts/morblm_modular_runtime.py) |
| **`v2.1.0-research-audit`** | `Stage 19–24`, `FGL-11`, `Research Evidence Graph` | `MEM-12d/St20/St22/St24 SUPPORTED`; `FGL-11 INC`, `St21 FALS` | [`Research_Evidence_Graph.json`](reports/audit/Research_Evidence_Graph.json) |
| **`v2.0.0-fgl`** | Пререєстрований цикл `FGL-00`–`FGL-10` (`11/11`) | `4 SUPPORTED`, `6 INCONCLUSIVE`, `1 LOCKED`; `NO_GO_WEIGHT_UPDATE` | [`reports/fgl/`](reports/fgl/) |
| **`v1.29.2`** | `Ed25519` fail-closed маніфест, `Stage 28A/B/C` (`GEO-11c`, `MEM-11c`, `PSR-01`) | `GEO-11c SUPPORTED`, `MEM-11c H1=1.0`, `PSR-01 FALSIFIED` | [`docs/STAGE28_PREREGISTRATION.json`](docs/STAGE28_PREREGISTRATION.json) |
| **`v1.5`–`v1.29.1`** | `GEO-01..11b`, `MEM-01..11` (`150/150`), `ASG/JET`, `MorbLM Runtime v1.0`, препринт | `GEO-04 R²_val=0.9633`, `Stage 17.9 FP/FN=0.0`, `ASR 100.0%` | [`docs/EXPERIMENTS_ARCHIVE.md`](docs/EXPERIMENTS_ARCHIVE.md) |
<!-- CGE_RELEASES_END -->

### Структура репозиторію

```text
CGE-Studio/
├── .github/workflows/ci.yml     # GitHub Actions CI (portable pytest на CPU)
├── app/                         # NiceGUI дашборд і read-only інспектор пам'яті (MEM-09)
├── benchmark/ causal/ core/     # Евалюатори, геометричний оптимізатор, реєстр моделей
├── database/ memory/            # SQLite provenance, темпоральний граф, Observer v2, EvidenceValidator
├── diagnostics/ donors/         # Аналіз активацій/логітів, Procrustes, крос-модельні донори
├── docs/
│   ├── assets/
│   │   ├── cge_studio_cover.png           # Титульний банер README (1344×756 PNG)
│   │   └── cge_social_preview_1280x640.jpg # GitHub Social Preview (1280×640, 2:1)
│   ├── EXPERIMENTS_ARCHIVE.md   # Повний архів детальних таблиць v1.5–v2.0.0-fgl
│   ├── RESEARCH_ROADMAP.md      # Поточний трекер досліджень і черга v2.3
│   ├── FGL_PREREGISTRATION.json # SHA-256 замок циклу FGL-00..10
│   ├── STAGE28_PREREGISTRATION.json # SHA-256 замок циклу Stage 28A/B/C
│   └── preprint_v1_29_1.pdf / .tex  # arXiv-препринт (v1.29.1)
├── reports/
│   ├── audit/                   # Research_Evidence_Graph.json та experiment_registry.json
│   ├── fgl/ geo/ mem/           # Звіти FGL-00..11b, GEO, MEM-01..13, Stage 29
│   ├── iwsp/ semantic/ transfer/# Звіти Stage 20, 21, 21b, 22, 24
│   └── v15/ v16/ v17/ jet/ asg/ atg/
├── scripts/                     # Експерименти, Evidence Graph, morblm_modular_runtime.py
├── tests/                       # Портативні інваріанти, live-аудит і CI-тести
├── requirements.txt             # Залежності CPU для CI та локального запуску
├── REPRODUCIBILITY.md           # Маніфест відтворюваності та SHA-256 артефактів
└── VERSION                      # Єдине джерело версії ядра (v1.29.2)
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

# 2. Перезапуск виправленого MEM-13 (локально з CGE_DATA та Qwen2.5-0.5B)
python scripts/run_mem13_selective_reader.py

# 3. Запуск модульного когнітивного рантайму
python scripts/morblm_modular_runtime.py "(347 + 589) - 126"
```

> **Документація:** [`docs/RESEARCH_ROADMAP.md`](docs/RESEARCH_ROADMAP.md) · [`docs/EXPERIMENTS_ARCHIVE.md`](docs/EXPERIMENTS_ARCHIVE.md) · [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) · [`MORBLM_EVOLUTION.md`](MORBLM_EVOLUTION.md) · [`README_MORBLM.md`](README_MORBLM.md) · [`docs/preprint_v1_29_1.pdf`](docs/preprint_v1_29_1.pdf)
