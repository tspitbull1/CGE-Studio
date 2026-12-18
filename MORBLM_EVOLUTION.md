# MorbLM Evolution Lab — Progress & Results

Локальна еволюція `MorbLM` (10.3M, custom GPT, CPU-first на Ubuntu / 32 GB RAM) зі збереженням `GuppyLM_baseline.pt` як незмінного контролю.

## Статус етапів
| Етап | Статус | Ключовий результат | Звіт |
|---|---|---|---|
| **Stage 0 — Audit & Passport** | ✅ Done | `10,348,032` params, 6 layers, `d_model=384`, `n_heads=6`, `vocab=4096` (BPE 3,866), `ctx=256`, FP32 | [`reports/stage0_audit.md`](reports/stage0_audit.md) |
| **Stage 1 — Behavioral Baseline** | ✅ Done | Зафіксовано baseline: `v0.3c_sft` має `0.0000` на `numeric_direct` і `temporal_transition` (Blind MEM10) | [`reports/stage1_baseline.md`](reports/stage1_baseline.md) |
| **Stage 2 — Dataset Factory** | ✅ Done | `datasets/stage2_v1`: 3,600 ChatML прикладів (3000/300/300), 569 унікальних відповідей, ≤200 BPE токенів | [`datasets/stage2_v1/manifest.json`](datasets/stage2_v1/manifest.json) |
| **Stage 4 — SFT Upgrade (`v0.4`)** | ✅ Done | Blind `strict_exact`: `0.0000 → 0.6797`, `value_exact`: `0.0000 → 0.3594`, `abstain`: `1.0000` | [`reports/stage4_sft_v04.md`](reports/stage4_sft_v04.md) |
