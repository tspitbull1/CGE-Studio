# MorbLM Evolution Lab

Локальна дослідницька система для послідовного аудиту, навчання, геометричної та архітектурної модернізації мовної моделі **MorbLM** на ноутбуці **Fasolka** (Ubuntu Linux, Intel Core 5 1200, 32 GB RAM, 1 TB SSD, CPU-first FP32) без орендованих GPU та платних хмарних сервісів.

**Науковий принцип:** `GuppyLM_baseline.pt` зберігається як незмінний контроль; усі зміни проходять через перевірювані спліти `Train / Validation / Blind`.

## Паспорт базової моделі (`GuppyLM_baseline` / `MorbLM`)
- **Архітектура:** власна GPT-подібна (`custom_gpt`), **10,348,032** параметрів (~41.4 MB у FP32)
- **Конфігурація:** 6 шарів, `d_model=384`, `n_heads=6` (`head_dim=64`), FFN 2× (`768`), LayerNorm, learned `pos_emb`
- **Словник і контекст:** BPE **3,866** токенів у матриці **4,096** (230 вільних слотів, weight tying), `max_seq_len=256`

## Прогрес і результати
| Етап | Статус | Ключовий результат | Артефакти |
|---|---|---|---|
| **Stage 0 — Audit & Passport** | ✅ Done | Підтверджено паспорт 10.3M, SHA-256, `v0.2 == v0.2_LASER_win`, `v0.3_sft` змінив 77 тензорів | [`reports/stage0_audit.md`](reports/stage0_audit.md) |
| **Stage 1 — Behavioral Baseline** | ✅ Done | Зафіксовано baseline: `v0.3c_sft` має `0.0000` на `numeric_direct` і `temporal_transition` (Blind MEM10) | [`reports/stage1_baseline.md`](reports/stage1_baseline.md) |
| **Stage 2 — Dataset Factory** | ✅ Done | `datasets/stage2_v1`: 3,600 ChatML прикладів (`3000/300/300`), 569 унікальних відповідей, ≤200 BPE токенів | [`datasets/stage2_v1/manifest.json`](datasets/stage2_v1/manifest.json) |
| **Stage 4 — SFT v0.4** | ✅ Done | Blind `strict_exact`: `0.0000 → 0.6797`, `value_exact`: `0.0000 → 0.3594`, `abstain`: `1.0000` | [`reports/stage4_sft_v04.md`](reports/stage4_sft_v04.md) |
| **Stage 4b — SFT v0.4b + Blind MEM10** | ✅ Done | `stage2_v1` Blind: `0.9453` (`value=0.8906`); MEM-10 Blind: `strict=0.2278` (`insuff=0.9111`, 39.4s) | [`reports/stage4b_sft_v04b.md`](reports/stage4b_sft_v04b.md) |
| **Stage 5–11** | ⏳ Planned | Reasoning & Verifier → Alignment → GEO-16 → Architecture (RoPE/Predictive) → Memory → Quantization | — |
