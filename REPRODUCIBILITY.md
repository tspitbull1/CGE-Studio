# 🔁 Reproducibility Manifest — CGE Studio
- **Generated:** 2026-12-13T04:41:29.824707
- **Git Commit:** `ef2598a`
- **Environment:** Python `3.12.3`, PyTorch `2.15.0+cpu`, Transformers `5.27.1`, OS `Linux 7.0.0-44-generic` (CPU-only)

## Checksums (SHA-256, first 16 hex)
- `benchmark_v1.jsonl`: `331db131aa877ac2` *(HeldOutVault split excluded from public repo)*
- `MorbLM_v0.2`: `bc8d597da66306c4`
- External HF models: `HuggingFaceTB/SmolLM2-135M-Instruct`, `Qwen/Qwen2.5-0.5B-Instruct`

## Reproducible Stages on CPU
1. `scripts/run_stage_b4_2a.py` — Near-Miss Jacobian (`MorbLM v0.2`)
2. `scripts/run_stage_b4_2b.py` — Leave-One-Out + 10 Random controls
3. `scripts/run_stage_b4_3_geometry_map.py` — Local Geometry Mapping (`MorbLM v0.2`)
4. `scripts/run_stage_b4_4_smollm_geometry_map.py` — Local Geometry Mapping (`SmolLM2-135M`)
5. `scripts/run_stage_c1_gated_steering.py` — Context-Gated Steering (`MorbLM v0.2`)
6. `scripts/run_stage_c2_qwen_geometry.py` — Local Geometry Mapping (`Qwen2.5-0.5B`)
7. `scripts/run_stage_c3_qwen_gated_steering.py` — Context-Gated Steering (`Qwen2.5-0.5B`, `L17/24`)
8. `scripts/run_stage_c4_gated_audit.py` — Gate Audit & Ablations (`MorbLM v0.2`, `L3/6`, виявлення витоку даних)
9. `scripts/run_stage_c4b_zero_leak_audit.py` — Zero-Leakage Audit (`MorbLM v0.2`, `diag∩val=0`, `diag∩held=0`, `val∩held=0`)
10. `scripts/run_v15_math_audit.py` — GEO-01: Jacobian vs Finite-Difference, Orthogonality & Adaptive `α*`
11. `scripts/build_benchmark_v2_clean.py` — Трирівнева дедуплікація та стратифікований спліт (`benchmark_v2_clean.jsonl`, 188 записів, SHA-256: `985884e2f6499862`)
12. `scripts/run_geo02_layer_trajectory.py` — GEO-02: Layer-wise Jacobian Trajectory (`MorbLM v0.2`, `L0–L5`)
13. `scripts/run_geo03_multitoken_opt.py` — GEO-03: Multi-Token Boundary Optimization (`Top-5` Least-Norm QP vs `1-vs-1` Jacobian)

### Уточнення ядра інтервенцій (v1.5+)
- У `causal/local_intervention.py` додано параметр `last_token_only=True` для точкового зсуву `h[:, -1, :] += α·u` без спотворення `Key/Value` попередніх токенів послідовності.
