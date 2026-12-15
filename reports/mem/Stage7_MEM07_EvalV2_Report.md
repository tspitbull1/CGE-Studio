# 📊 Звіт MEM-07: Evidence-Preserving Memory Benchmark (`N=150` Scenarios & Ablations)
- **Дата:** 2026-12-15T22:49:26.217730
- **Склад вибірки (`N=150`):** `30` Temporal + `30` Conflict + `20` Rollback + `25` Graph + `25` Hallucination + `20` Provenance

| Система / Ablation | Загальна точність | Conflict Preservation | False Resolution (ціль 0%) | Temporal Leakage (ціль 0%) | Unsupported Claim (ціль 0%) | Abstention P / R |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Flat RAG (Naive BM25)** | `65/150 (43.3%)` | `0.0%` | `100.0%` | `0.0%` | `100.0%` | `0.0% / 0.0%` |
| **Temporal-Epistemic BM25** | `133/150 (88.7%)` | `100.0%` | `0.0%` | `0.0%` | `37.8%` | `100.0% / 71.7%` |
| **Graph Memory (No Reflector/Validator)** | `133/150 (88.7%)` | `100.0%` | `0.0%` | `0.0%` | `37.8%` | `100.0% / 71.7%` |
| **Ablation: Without Reflector** | `125/150 (83.3%)` | `100.0%` | `0.0%` | `0.0%` | `0.0%` | `70.6% / 100.0%` |
| **Ablation: Without Validator** | `150/150 (100.0%)` | `100.0%` | `0.0%` | `0.0%` | `0.0%` | `100.0% / 100.0%` |
| **Full Evidence-Preserving (HYP-MEM-002)** | `150/150 (100.0%)` | `100.0%` | `0.0%` | `0.0%` | `0.0%` | `100.0% / 100.0%` |
