# Changelog

All notable research milestones in **CGE Studio** are documented here. Complete historical tables are archived in [`docs/EXPERIMENTS_LOG.md`](docs/EXPERIMENTS_LOG.md). Applied `MorbLM` model evolution and Runtime v1.0 releases live in [`tspitbull1/morblm-evolution-stage0`](https://github.com/tspitbull1/morblm-evolution-stage0).

## Unreleased — Project Separation, Management & Privacy Hygiene
- Physically separated the research lab (`CGE-Studio`) from the applied LLM modification & Runtime v1.0 project (`morblm-evolution-stage0`): removed 62 MorbLM scripts, `morblm_unified_cli.py`, `integrations/`, `datasets/`, MorbLM audits/reports/preprints, and Ed25519 runtime manifest from `CGE-Studio`.
- Removed all hardcoded local user paths (replaced with `~/...` / `CGE_DATA_DIR`), removed personal laptop hostname references, and anonymized `audit/hardware_report.txt`.
- Made `scripts/fgl_protocol.py` and FGL runners portable across environments; updated locked `fgl_protocol_sha256` in `docs/FGL_PREREGISTRATION.json`.
- Archived 12 legacy `v1.0`–`v1.3` bootstrap/patch scripts into `archive/legacy_setup/`.
- Extracted historical experiment tables into `docs/EXPERIMENTS_LOG.md` and focused `README.md` on the core research lab.
- Added `LICENSE` (MIT), `pyproject.toml`, `.env.example`, `CONTRIBUTING.md`, `SECURITY.md`, `.github/` templates, GitHub Actions CI (with SHA-256 protocol lock verification), and `tests/test_privacy_hygiene.py`.

## `v1.29.2` + `FGL-00`–`FGL-06` (December 2026)
- **Feature Geometry Lab (`FGL-00`–`FGL-06`):** Pre-registered protocol & sealed `HeldOutVault` (`N=240`), TopK SAE (`L4`/`L5`), sparse MLP Transcoder, Holm–Bonferroni contrastive discovery, attribution graphs & activation patching (`SUPPORTED`), necessity/sufficiency causal audits (`SUPPORTED`), and cross-layer + Q8/Q4/Q2 survival (`SUPPORTED`).
- **Stage 28 (`GEO-11c`, `MEM-11c`, `PSR-01`):** Angular specificity (`SUPPORTED` for `MorbLM → Qwen`), NL universality stress test (`1.0` vs legacy `0.1667`), and `PSR-01` self-refinement falsification (`FALSIFIED`).

## `v1.3`–`v1.27.0` (Foundational Research Cycles)
- `GEO-01`–`GEO-11b` (KKT QP optimization, Fisher curvature `R²_val = 0.9633`, cross-model transfer, quantization geometry), `ASG-01`–`ASG-05`, `ATG-180`, `JET`, and Evidence-Preserving Memory (`MEM-01`–`MEM-11`, `150/150` on `MEM-07`).
