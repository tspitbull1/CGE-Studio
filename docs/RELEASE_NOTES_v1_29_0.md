## CGE Studio v1.29.0 — MorbLM Runtime v1.0 & Stage 17 Complete

**Scope:** Frozen `MorbLM_v0.4b_sft` (10.3M, `0%` modified) · `MorbLM Runtime v1.0` (`+694.41 KB` / `+2.02%`) · `33/33 pytest` passing.

- **Stage 17.1 (Integrity):** Full `SHA-256` verification of backbone, bundle, and pinned ONNX INT8 L5; safe `compare_views()`; strict inline `MEM-10` parser.
- **Stage 17.2 (Benchmark v2, `1,056` queries, 3 seeds):** `100%` on `10× OOD` arithmetic (`p99 = 0.0234 ms`) and blind `MEM-10` (`p99 = 0.3727 ms`); cold-start `1.05 ms` (lazy) / `121.8 ms` (full + SHA-256); peak RSS `324.5 MB`.
- **Stage 17.3 (Hybrid Semantic Generalization):** `IWS-01` + zero-leakage `AdversarialPairAdapter` reaches **`87.50%`** (`100%` on all 5 Ukrainian categories; `25%` on English paraphrase).
- **Stage 17.4 (Error Propagation, `N=100`):** `0.0%` silent error propagation across 3 fault injection types (`100%` valid chain).
- **Stage 17.5 (Open-Ended Audit, `N=20`):** `0.0%` false iWSP routing; `100%` fallback determinism.
- **Stage 17.6 (Protocol Ablation):** `16B=82.78%` → **`32B=94.44%`** → `64B/128B=95.00%` vs `Random 32B=82.22%` (`+12.22 pp`).
- **Companion Integration:** Added `integrations/morblm_companion_adapter.py` (Tier-0 fast router for `pokemon_companion_app.py`).
