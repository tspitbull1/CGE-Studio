# Changelog

All notable milestones in **CGE Studio** are documented here. Complete experiment tables are archived in [`docs/EXPERIMENTS_LOG.md`](docs/EXPERIMENTS_LOG.md).

## Unreleased — Repository Management & Privacy Hygiene
- Removed all hardcoded local user paths (replaced with `~/...` / `CGE_DATA_DIR`), removed personal laptop hostname references, and anonymized `audit/hardware_report.txt`.
- Made `scripts/fgl_protocol.py`, `scripts/check_morblm.sh`, and FGL/experiment runners portable across environments; updated locked `fgl_protocol_sha256` in `docs/FGL_PREREGISTRATION.json`.
- Archived 12 legacy `v1.0`–`v1.3` bootstrap/patch scripts into `archive/legacy_setup/`.
- Extracted historical tables into `docs/EXPERIMENTS_LOG.md`, rewrote `README.md` with clear separation between `CGE-Studio` (research lab) and `morblm-evolution-stage0` (applied LLM runtime), and fixed fractured Stage 16–18 tables in `MORBLM_EVOLUTION.md`.
- Added `LICENSE` (MIT), `pyproject.toml`, `.env.example`, `CONTRIBUTING.md`, `SECURITY.md`, GitHub templates, GitHub Actions CI, and `tests/test_privacy_hygiene.py`.

## `v1.29.2` + `FGL-00`–`FGL-06` (December 2026)
- **Feature Geometry Lab (`FGL-00`–`FGL-06`):** Pre-registered protocol & sealed `HeldOutVault` (`N=240`), TopK SAE (`L4`/`L5`), sparse MLP Transcoder, Holm–Bonferroni contrastive discovery, attribution graphs & activation patching (`SUPPORTED`), necessity/sufficiency causal audits (`SUPPORTED`), and cross-layer + Q8/Q4/Q2 survival (`SUPPORTED`).
- **Fail-Closed Hardening (`v1.29.2`):** Ed25519-signed `artifacts_manifest.json`, full 4-artifact SHA-256 verification, strict `MEM-10` schema parser, and tamper/missing-manifest tests.

## `v1.29.1` (December 2026)
- Added external `artifacts_manifest.json`, dynamic CLI `VERSION`, Stage 17.9 open-ended regression (`300` queries, `FP=0%`, `FN=0%`), Stage 18.1–18.3 shared latent space & Whisper ASR robustness, and arXiv LaTeX/PDF preprint (`docs/preprint_v1_29_1.pdf`).

## `v1.29.0` (December 2026)
- Completed Stage 17 (`17.1`–`17.6`): Benchmark v2 (`1,056` queries, `p99 = 0.0234 / 0.3727 ms`), hybrid semantic verification (`87.50%`), fault isolation (`0%` silent error propagation), 32B protocol ablation (`+12.22 pp`), and `MorbLMCompanionAdapter`.

## `v1.26.0`–`v1.28.1` (December 2026)
- Stage 28 pre-registration (`GEO-11c`, `MEM-11c`, `PSR-01`), Stage 16 modular runtime integrity & paired benchmarks (`130–589×` speedup), and ONNX INT8 `L5` acceleration.

## `v1.3`–`v1.25.0` (Early Research Cycles)
- `GEO-01`–`GEO-10` (KKT QP optimization, Fisher curvature `R²_val = 0.9633`, cross-model transfer, quantization geometry), `ASG-01`–`ASG-04`, and Evidence-Preserving Memory (`MEM-01`–`MEM-10`, `150/150` on `MEM-07`).
