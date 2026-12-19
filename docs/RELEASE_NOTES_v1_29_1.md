## CGE Studio v1.29.1 — Hardening Release, External Manifest & Stage 17.9 Complete

**Backbone Passport:** `MorbLM_v0.4b_sft` (`max_seq_len=256`, `d_model=384`, `6L/6H`, `vocab=4096`, `8.78M` unique / `10.35M` tied `FP32`, `39.47 MiB` uncompressed → `33.50 MiB` zip) · `34/34 pytest` passing.

### Highlights
- **External Root of Trust:** Added `artifacts_manifest.json` with `SHA-256` digests for backbone, bundle, pinned ONNX INT8 L5, and Stage 17.3 adapter, verified *before* `load_guppy()`.
- **Unified Versioning:** `morblm_unified_cli.py` now reads `VERSION` dynamically; synchronized `README.md`, `README_MORBLM.md`, `MORBLM_EVOLUTION.md`, `REPRODUCIBILITY.md`, and all `reports/**/*.json`.
- **Stage 17.9 (300-Query Open-Ended Regression):** `0.0%` false-positive and `0.0%` false-negative iWSP routing across 240 UA/EN/Mixed + 60 structured queries; `100%` paired exact match vs raw `v0.4b`.
- **Stage 18.1 / 18.2 (Shared Latent Space):** Audited frozen 32B supervised bottleneck (`50%` zero-shot on unseen `negation_detect`) and benchmarked geometry-preserving `64d/128d` Autoencoder + Orthogonal Procrustes.
- **Preprint Ready:** Added arXiv-ready LaTeX draft (`docs/preprint_v1_29_1.tex`).
