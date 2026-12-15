# 🤝 Звіт MEM-05: Cross-Model Structured Memory Transfer (`HYP-MEM-001`)
- **Дата:** 2026-12-15T21:58:14.803975
- **Моделі:** `GuppyLM_baseline` та `MorbLM_v0.2_LASER_win` (спільне сховище `CGE Memory Engine`, `N=6` сценаріїв)

| Модель | Режим пам'яті | Загальна точність (`QA Pass`) | Захист від галюцинацій (`Abstain`) |
| :--- | :--- | :---: | :---: |
| **GuppyLM_baseline** | No Memory (Parametric) | **`0/6` (`0.0%`)** | `0/2` |
| **GuppyLM_baseline** | Naive BM25 (Flat RAG) | **`0/6` (`0.0%`)** | `0/2` |
| **GuppyLM_baseline** | Temporal Graph Memory | **`0/6` (`0.0%`)** | `0/2` |
| **MorbLM_v0.2_LASER** | No Memory (Parametric) | **`0/6` (`0.0%`)** | `0/2` |
| **MorbLM_v0.2_LASER** | Naive BM25 (Flat RAG) | **`0/6` (`0.0%`)** | `0/2` |
| **MorbLM_v0.2_LASER** | Temporal Graph Memory | **`0/6` (`0.0%`)** | `0/2` |
