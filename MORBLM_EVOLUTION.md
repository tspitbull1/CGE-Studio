# MorbLM Evolution Lab

Локальна дослідницька система для послідовного аудиту, навчання, геометричної та архітектурної модернізації мовної моделі **MorbLM** на ноутбуці **Fasolka** (Ubuntu Linux, Intel Core 5 1200, 32 GB RAM, 1 TB SSD, CPU-first FP32).

> **Версіонування:** `CGE Studio` (інфраструктура та геометричні експерименти, `v1.26.x`) і `MorbLM` (ваги моделі, `v0.2`–`v0.4b+`) версіонуються **незалежно**.
> **Науковий принцип:** `GuppyLM_baseline.pt` зберігається як незмінний контроль; усі зміни проходять через `Train / Validation / Blind`.

## Паспорт базової моделі (`GuppyLM_baseline` / `MorbLM`)
- **Архітектура:** власна GPT-подібна (`custom_gpt`), **10,348,032** параметрів (~41.4 MB у FP32)
- **Конфігурація:** 6 шарів, `d_model=384`, `n_heads=6` (`head_dim=64`), FFN 2× (`768`), LayerNorm, learned `pos_emb`
- **Словник і контекст:** BPE **3,866** токенів у матриці **4,096** (230 вільних слотів, weight tying), `max_seq_len=256`

## Прогрес і результати
| Етап | Статус | Ключовий результат | Артефакти |
|---|---|---|---|
| **Stage 0 — Audit & Passport** | ✅ Done | Підтверджено паспорт 10.3M, SHA-256, `v0.2 == v0.2_LASER_win`, `v0.3_sft` змінив 77 тензорів | [`reports/stage0_audit.md`](reports/stage0_audit.md) |
| **Stage 1 — Behavioral Baseline** | ✅ Done | Baseline: `v0.3c_sft` має `0.0000` на `numeric_direct` і `temporal_transition` (Blind MEM-10) | [`reports/stage1_baseline.md`](reports/stage1_baseline.md) |
| **Stage 2 — Dataset Factory** | ✅ Done | `datasets/stage2_v1`: 3,600 ChatML прикладів (`3000/300/300`), 569 унікальних відповідей, ≤200 BPE токенів | [`datasets/stage2_v1/manifest.json`](datasets/stage2_v1/manifest.json) |
| **Stage 4 — SFT v0.4** | ✅ Done | `stage2_v1` Blind: `strict_exact=0.6797`, `value_exact=0.3594`, `abstain=1.0000` | [`reports/stage4_sft_v04.md`](reports/stage4_sft_v04.md) |
| **Stage 4b — SFT v0.4b + MEM-10** | ✅ Done | `stage2_v1` Blind: `0.9453` (`value=0.8906`); MEM-10 Blind: `strict=0.2278` (`insuff=0.9111`, 39.4s) | [`reports/stage4b_sft_v04b.md`](reports/stage4b_sft_v04b.md) |
| **Stage 12 — Portable Geometric Organ (`GOR-02..04` pilot)** | ✅ Done | Organ `41,569` params (162.38 KB), 0% base change; Donor loss `7.20→5.01` (`Δstrict=0.0`), Target `0.9750→0.9625` (ceiling on `stage2_v1`, `TPR=null`) | [`reports/stage12_gor02_03_passport.json`](reports/stage12_gor02_03_passport.json) |
| **Stage 12 — `GOR-02..04` Binary (`layer_5`)** | ✅ Done | Donor `Δstrict=+0.58`, Frozen `TPR=0.0`, Socket `Δstrict=+0.48` (`TPR=0.8276`, `TPR_loss=1.8349`); формат перенесено, точність близька до chance (0.50) | [`reports/stage12_gor_binary_L5_passport.json`](reports/stage12_gor_binary_L5_passport.json) |
| **Stage 12 — `GOR-06` Multi-Organ Composition** | ✅ Done | Деструктивна інтерференція без роутера: `s2` `1.000→0.233` (L4) / `0.100` (L5) / `0.000` (L4+L5, `L=5.12`) | [`reports/stage12_gor06_composition.json`](reports/stage12_gor06_composition.json) |
| **Stage 12 — `GOR-05` INT8 Organ Quantization** | ✅ Done | `162.38 KB → 40.89 KB` (`3.97×`), `Δstrict_exact=0.0000`, `Δloss=-0.00035` (без деградації) | [`reports/stage12_gor05_quant.json`](reports/stage12_gor05_quant.json) |
| **Stage 5–11** | ⏳ Planned | Verified Reasoning → Alignment → GEO-16 → Architecture → Memory → Quantization | — |

## Обов’язковий стандарт Training Passport (з Stage 12+)
Кожен запуск навчання зберігає JSON-паспорт із полями:
- `src_sha256`, `dst_sha256`, `changed_tensors`, `trainable_params` (та частка від 10.3M)
- `optimizer`, `lr`, `epochs`, `batch_size`, `seed`, `wall_sec`
- `train_loss`, `val_loss`, розділені метрики: **формат** (`abstain_exact`, `format_valid`) vs **навичка** (`value_exact`, `blind_transfer`)
- Порівняння з незмінним `GuppyLM_baseline` і метрика **TPR** (Transfer Performance Ratio):
  $$\text{TPR} = \frac{\Delta \text{Accuracy}_{\text{target}}}{\Delta \text{Accuracy}_{\text{donor}}}$$

## План Stage 12 — Portable Geometric Reasoning Organ (`GOR`)
| Етап | Назва | Мета |
|---|---|---|
| **GOR-01** | Representation Mapping | Перевірка спільних напрямків `GuppyLM` і `MorbLM` |
| **GOR-02** | Organ Extraction | Навчання компактного `GeometricOrgan` (~40K params) на замороженому `GuppyLM` |
| **GOR-03** | Frozen Transfer | Перенесення замороженого ядра на заморожений `MorbLM_v0.4b_sft` (0% змін базових ваг) + контролі (`random`, `permuted`) |
| **GOR-04** | Socket Alignment | Довчання лише `HostSocket` на цільовій моделі |
| **GOR-05** | Quantization | Перевірка збереження навички після стиснення |
| **GOR-06** | Organ Composition | Підключення кількох органів через `RMSNorm Bus` |
| **GOR-07** | Blind Generalization | Фінальна перевірка на нових формулюваннях і `MEM-10 Blind` |
