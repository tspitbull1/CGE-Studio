# 🧭 Звіт MEM-04: Retrieval Geometry & Context Reconstruction Benchmark
- **Дата:** 2026-12-15T21:56:22.326970
- **Модуль:** `memory/retrieval_engine.py` (`ContextReconstructor`, `N=6` контрольних сценаріїв)

| Алгоритм відновлення | Sufficiency (повнота фактів/хопів) | Temporal & Epistemic Purity | Abstain / Conflict Guard | Середня ціна (токенів) |
| :--- | :---: | :---: | :---: | :---: |
| **Naive BM25 (Flat RAG)** | `2/3` | `0/3` | **`1/3`** | `18.3` |
| **Temporal-Epistemic BM25** | `1/3` | `1/3` | **`3/3`** | `4.3` |
| **Temporal Graph Reconstruction** | `2/3` | `2/3` | **`3/3`** | `14.7` |
