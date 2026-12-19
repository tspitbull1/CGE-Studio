# 🔁 Маніфест відтворюваності CGE Studio (v1.3 – v1.29.1)

## 1. Середовище виконання
- **Апаратне середовище:** CPU-only (Intel Core 5 120U, 32 GB RAM, Ubuntu Linux)
- **Середовище Python:** `Python 3.12.3`, `PyTorch 2.15.0+cpu`, `Transformers 5.27.1`, `SciPy 1.18.1`, `NumPy 2.5.5`, `NiceGUI 4.2.0`
- **Активний еталонний датасет (v1.5+):** `benchmark_v2_clean.jsonl` (`188` унікальних записів із `240` після трирівневої дедуплікації; SHA-256 файлу: `985884e2f6499862413de383f0b382ba130571b2b38a420570b39978b8716246`; спліти: `diagnostic=75`, `validation=57`, `heldout=56`, нульовий перетин SHA-256 та Normalized text).

## 2. Критерії відбору `near-miss` та узгодження метрик (GEO-01 – GEO-03)
- **Фільтр вибірки:** із `diagnostic` (`75`) та `validation` (`57`) відбираються завдання, де базова генерація помиляється (`_score_item == False`), а базовий ранг контекстно-вирівняного цільового токена `c_tid` лежить у діапазоні `2 <= rank <= 5`. Це дає строго **`N = 22`** у `Diagnostic` та **`N = 11`** у замороженому `Validation`.
- **Різниця `α*` між GEO-01 та GEO-03:** у `GEO-01` критерієм успіху є обгін лише топ-1 конкурента (`m_1(α) <= -0.05`), тоді як у `GEO-03` обидва методи (`Single-Pair Dir` і `Multi-Token QP`) оцінюються за жорсткішим багатоконкурентним критерієм `Rank = 1` проти всіх `Top-5` конкурентів із запасом `δ = 0.05`.

## 3. Перелік 34 відтворюваних експериментів
1. `scripts/run_stage_b4_2a_jac_vs_pooled.py` *(archived)* — Індивідуальний Jacobian vs `u_pooled` (`MorbLM v0.2`, `L3/6`)
2. `scripts/run_stage_b4_2b_orth_decomp.py` *(archived)* — Ортогональний розклад локальних напрямків (`MorbLM v0.2`, `L3/6`)
3. `scripts/run_stage_b4_3_geometry_map.py` — Local Geometry Mapping (`MorbLM v0.2`, `L3/6`)
4. `scripts/run_stage_b4_4_smollm_geometry_map.py` — Local Geometry Mapping (`SmolLM2-135M`, `L21/30`)
5. `scripts/run_stage_c1_gated_steering.py` — Context-Gated Local Steering (`MorbLM v0.2`, `L3/6`)
6. `scripts/run_stage_c2_qwen_geometry.py` — Local Geometry Mapping (`Qwen2.5-0.5B`, `L17/24`)
7. `scripts/run_stage_c3_qwen_gated_steering.py` — Context-Gated Steering (`Qwen2.5-0.5B`, `L17/24`)
8. `scripts/run_stage_c4_gated_audit.py` — Gate Audit & Ablations (`MorbLM v0.2`, виявлення витоку даних)
9. `scripts/run_stage_c4b_zero_leak_audit.py` — Zero-Leakage Audit (`MorbLM v0.2`, `diag∩val=0`, `diag∩held=0`, `val∩held=0`)
10. `scripts/build_benchmark_v2_clean.py` — Трирівнева дедуплікація та стратифікований спліт (`benchmark_v2_clean.jsonl`)
11. `scripts/run_v15_math_audit.py` — **GEO-01.1–01.5:** Context Token Alignment, Multi-ε Jacobian FD, Leave-One-Out Orthogonality & Grid Constrained Optimizer (`Diagnostic N=22` + `Validation N=11`)
12. `scripts/run_geo02_layer_trajectory.py` — **GEO-02:** Layer-wise Output Effect Persistence & Relative Sensitivity (`MorbLM v0.2`, `L0–L5`, `N=22` + `N=11`)
13. `scripts/run_geo03_multitoken_opt.py` — **GEO-03:** Multi-Token Least-Norm QP з верифікацією KKT проти Single-Pair Direction (`Top-5`, `N=22` + `N=11`)
14. `scripts/run_geo04_curvature_mapping.py` — **GEO-04:** Fisher Information Curvature & Entropy Mapping (`M0` 0-param Fisher `R²_val = 0.9633`)
15. `scripts/run_geo05_qp_robustness.py` — **GEO-05:** Multi-Token QP Numerical Robustness, Regularization Sweep & Collinear Stress Test (`22/22` & `11/11` Post-Hoc Feasibility)
16. `scripts/run_geo06_full_vocab_check.py` — **GEO-06:** Full-Vocabulary Ranking (`V`) & Autoregressive Generation (`Step-1-Only` vs `All-Steps`, `0` intruders)
17. `scripts/run_geo07_blind_detection.py` — **GEO-07:** Blind vs Oracle Conflict Detection (`Entropy AUROC = 0.901`, `Gap12 AUROC = 0.858`, Selective Accuracy curve)
18. `scripts/run_v16_integrated_eval.py` — **v1.29.1 Integrated:** End-to-End Evaluation of `causal/geometric_optimizer.py` on Frozen `Validation (N=57)` & `HeldOut (N=56)`
19. `scripts/run_geo08_cross_model_transfer.py` — **GEO-08:** Initial Cross-Model Transfer (`GuppyLM_baseline` → `MorbLM v0.2`, `L3/6`)
20. `scripts/run_geo08b_subspace_transfer.py` — **GEO-08b:** Subspace (`k=16`) vs Full-Space Procrustes Transfer on Frozen Near-Misses
21. `scripts/run_geo08c_controlled_transfer.py` — **GEO-08c:** Controlled Same-Boundary Cross-Model Transfer with Adaptive `α_transfer` & `KL ≤ 0.025` Risk Budget
22. `scripts/run_mem01_atomic_audit.py` — **MEM-01:** Atomic Memory Engine (`SQLite`, Provenance Guard, Epistemic Isolation, Temporal Versioning)
23. `scripts/run_mem02_temporal_audit.py` — **MEM-02:** Temporal Graph, Contradiction Detection (`contested`) & Erroneous Update Rollback (`retracted`)
24. `scripts/run_mem03_observer_audit.py` — **MEM-03:** Observational Memory (`MemoryObserver` & `MemoryReflector`, Anti-Circular Promotion Guard)
25. `scripts/run_mem04_retrieval_audit.py` — **MEM-04:** Retrieval Geometry & Temporal Graph Context Reconstruction vs Flat BM25
26. `scripts/run_mem05b_cross_model_memory.py` — **MEM-05b:** Cross-Model Structured Memory Transfer (`GuppyLM`, `MorbLM v0.2`, `Qwen2.5-0.5B-Instruct`)
27. `scripts/run_mem06_autonomous_loop.py` — **MEM-06:** Integrated `AutonomousMemoryEngine` End-to-End Loop & In-Domain Grounding Check
28. `scripts/run_mem_integrity_regression.py` — **MEM-Integrity (v1.29.1):** P0-аудит збереження невизначеності, ізоляції `contested` у `as_of` та багатогілкового BFS
29. `scripts/run_mem06_split_benchmark.py` — **MEM-06A / MEM-06B (v1.29.1):** Розділений аудит контролера пам'яті (`EvidenceValidator`) та контрольоване порівняння моделей за однакового `max_ctx=128`

## Повні 64-символьні контрольні суми (`SHA-256`) артефактів
- `MorbLM_v0.2_LASER_win.pt`: `bc8d597da66306c4019bb931e3c7340bf72f8df58aa1ece93066f621441bde94`
- `GuppyLM_baseline.pt`: `ea3ad7c4245722790c54154add639b854e719d42059fdb6d74ff2b3757d47432`
- `benchmark_v2_clean.jsonl`: `985884e2f6499862413de383f0b382ba130571b2b38a420570b39978b8716246`
30. `scripts/run_mem07_eval_v2.py` — **MEM-07 (v1.29.1):** 150-сценарний бенчмарк цілісності пам'яті (`HYP-MEM-002`) з 6 контрольними/ablation системами
31. `scripts/run_mem08_observer_v2_eval.py` — **MEM-08 (v1.29.1):** `Observer v2` (UK/EN природна мова, Verbatim Quote Guard, переходи стану `update` та порівняння з `Qwen2.5-0.5B`)
32. `scripts/run_mem08_guard_stress.py` — **MEM-08 Guard & State-Transition Stress Suite (v1.29.1):** 24 тести цитування, атрибутної прив'язки, заперечень та out-of-order переходів (G-1..G-12, T-1..T-12)
33. `scripts/run_mem07_live_readers.py` — **MEM-07-Live (v1.29.1):** Контрольоване тестування 3 живих читачів (`GuppyLM`, `MorbLM v0.2`, `Qwen2.5-0.5B`) на 30 сценаріях із 5-етапною декомпозицією
34. `scripts/run_mem09_audit_ui_test.py` — **MEM-09 Audit UI Acceptance Suite (v1.29.1):** 9 перевірок read-only інспектора, повного ланцюга походження та виявлення прогалин доказів
