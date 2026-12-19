# 🧬 MorbLM Evolution Lab

Локальна дослідницька платформа для аудиту, навчання, геометричної та модульної модернізації власної 10.3M-параметрової мовної моделі **MorbLM** на CPU-only обладнанні (**Fasolka**: Ubuntu Linux, Intel Core 5 1200, 32 GB RAM, 1 TB SSD, FP32).

> **Зв'язок із CGE Studio:** `MorbLM Evolution Lab` використовує дослідницьку інфраструктуру [`CGE Studio`](README.md) (`v1.26.x`), але ваги моделі **MorbLM** (`v0.2`–`v0.4b+`) версіонуються незалежно.
> **Науковий контроль:** `GuppyLM_baseline.pt` (10,348,032 params, ~41.4 MB FP32) залишається незмінним; усі перевірки йдуть через `Train / Validation / Blind` та стандарт **Training Passport v2**.

## Ключові результати
- **SFT (`MorbLM_v0.4b_sft`):** `stage2_v1` Blind **`94.53%`** (`value_exact = 89.06%`, `abstain = 100%`); зовнішній `MEM-10 Blind` (`N=360`): `22.78%` (`insuff = 91.11%`, `value = 0.0%` — зафіксовано зсув шаблону).
- **Stage 12 — Portable Geometric Organs (`GOR-01`–`GOR-06b`):**
  - `GOR-01` (CKA): пік узгодження `GuppyLM` vs `MorbLM_v0.4b` на `layer_5` (**`0.6400`**).
  - `GOR-04` (Socket-only Control): заморожене донорське ядро + `HostSocket` (**`0.57 ± 0.097`**) проти випадкового ядра + `Socket-only` (**`0.00`**) за ідентичних `36,865` параметрів (`0%` змін базових ваг).
  - `GOR-05` (INT8): стиснення органа `162.38 KB → 40.89 KB` (`3.97×`) без втрати точності (`Δ = 0.0000`).
  - `GOR-06b` (Gated Router): лінійний роутер (`1,155` params, `4.51 KB`) усунув інтерференцію композиції (`s2` відновлено `0.000 → 0.900`, routing `96.7–100%`).
- **Stage 13 — Interpretable Weight-Space Programming (`iWSP`):**
  - `IWS-01` (`a == b`, 9 params) та `IWS-02` (`max(a,b)` & `b-a`, 17 params + 57-word Text Bottleneck): **`100.0%`** на In-Dist та 10× OOD Blind (`N=1000`) проти `0.0–49.8%` у градієнтного `AdamW`.

- **Stage 13 `IWS-06` (Unified Controller) vs Stage 5 Full SFT:** лінійний Gated Router + iWSP (`1,181` params / `4.61 KB`, `0%` змін базових ваг) дали **`100% / 100% / 98.33%`** E2E на 3 сліпих наборах, тоді як Full SFT (`v0.5`) дав лише `13%` на арифметиці й обвалив `stage2_v1` до `10%`.

- **Stage 13 `IWS-07` & `IWS-08`:** усі 3 iWSP-органи (`32` params / `128 B`) пройшли перевірку **Text Bottleneck** зі 100% збігом SHA-256, а нейро-символічний гібрид `IWS-08` дав **`100.0%`** (`FA=0`, `0.056s`) на зовнішньому `MEM-10 Blind (N=360)`.

## Навігація
- Повний журнал етапів і таблиця результатів: [`MORBLM_EVOLUTION.md`](MORBLM_EVOLUTION.md)
- Відтворюваність і контрольні суми CGE Studio: [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)
- Загальна документація CGE Studio: [`README.md`](README.md)
- Порівняльний звіт **Full SFT vs GOR vs iWSP**: [`reports/stage12_13_synthesis.md`](reports/stage12_13_synthesis.md)
- Фінальний звіт **Feature Geometry Lab (`FGL-01`–`FGL-10`)**: [`reports/fgl_final_synthesis.md`](reports/fgl_final_synthesis.md)
- Фінальний звіт **Stage 14–15 (Portable Program Induction & JEPA)**: [`reports/stage14_15_synthesis.md`](reports/stage14_15_synthesis.md)

## ⚡ Продуктивність MorbLM v1.0 (CPU Fasolka + ONNX INT8 L5)
- **ONNX INT8 `L5` екстрактор** (`9.06 MB`, `lm_head` обрізано): **`8.886 ms`** проти `543.398 ms` PyTorch FP32 (**61.15×** прискорення, `cos = 0.99957`).

| Режим | Mean (ms) | QPS | Точність | Прискорення vs Gen (8 tok) |
|---|---:|---:|---:|---:|
| **iWSP `IWS-03` (арифметика)** | `0.037` | `27,090.4` | `100.0%` | **3969.1×** |
| **iWSP `IWS-08` (`MEM-10`)** | `0.388` | `2,580.6` | `100.0%` | **378.5×** |
| **Stage 14.4 `ABSTAIN` (ONNX INT8)** | `13.366` | `74.8` | `90.0%` | **11.0×** |
| **Stage 15b View Adapter (ONNX INT8)** | `14.122` | `70.8` | `100.0%` | **10.4×** |
| **Baseline `v0.4b` Gen (8 tok)** | `146.858` | `6.8` | `22.8%` | `1.0×` |

- Звіт продуктивності: [`reports/morblm_v1_performance_benchmark.json`](reports/morblm_v1_performance_benchmark.json)
- Звіт ONNX INT8 `L5`: [`reports/morblm_l5_onnx_int8_benchmark.json`](reports/morblm_l5_onnx_int8_benchmark.json)
