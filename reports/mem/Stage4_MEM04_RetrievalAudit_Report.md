# 🧭 Звіт MEM-04: Retrieval Geometry & Context Reconstruction Benchmark
- **Дата:** 2026-12-15T21:57:35.294037
- **Модуль:** `memory/retrieval_engine.py` (`ContextReconstructor`, `N=6` контрольних сценаріїв)

| Алгоритм відновлення | Sufficiency (повнота фактів/хопів) | Temporal & Epistemic Purity | Abstain / Conflict Guard | Середня ціна (токенів) |
| :--- | :---: | :---: | :---: | :---: |
| **Naive BM25 (Flat RAG)** | `2/3` | `0/3` | **`1/3`** | `18.3` |
| **Temporal-Epistemic BM25** | `2/3` | `1/3` | **`3/3`** | `6.0` |
| **Temporal Graph Reconstruction** | `3/3` | `2/3` | **`3/3`** | `16.3` |
