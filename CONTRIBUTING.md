# Contributing to CGE Studio

Thank you for contributing to **CGE Studio** — the research laboratory for causal geometric engineering and evidence-preserving memory!

## Repository Split

- Submit **research experiments** (`GEO`, `MEM`, `ASG`, `ATG`, `JET`, `PSR`, `FGL-00`–`FGL-10`), preregistration manifests, and NiceGUI audit UI changes to **`CGE-Studio`**.
- Submit **applied `MorbLM` LLM modification, `GOR`/`iWSP` organs, and Runtime v1.0** changes to **[`morblm-evolution-stage0`](https://github.com/tspitbull1/morblm-evolution-stage0)**.

## Branch & Pull Request Workflow

1. Create a focused feature branch from `main` (e.g., `feat/fgl-07-alignment`, `fix/mem-validator`, `chore/docs-cleanup`).
2. Keep pull requests scoped and never commit directly to `main`.
3. Use a GitHub noreply email in local git config (`git config user.email "<id>+<login>@users.noreply.github.com"`).
4. Ensure all lightweight CI checks and `tests/test_privacy_hygiene.py` pass before requesting review.

## Scientific Reproducibility & Anti-Inflation Standards

- **Immutable Reference:** Never modify `GuppyLM_baseline.pt` weights.
- **Single Source of Truth:** Keep `VERSION` aligned across `README.md`, `pyproject.toml`, and `reports/**/*.json`.
- **Locked Protocols:** Do not edit `scripts/stage28_protocol.py` or `scripts/fgl_protocol.py` without updating the corresponding preregistration SHA-256 hash and documenting why.
- **3-State Verdicts:** Preserve `SUPPORTED` / `INCONCLUSIVE` / `FALSIFIED` outcomes verbatim, including negative and near-miss results.
- **Matched Controls:** Report parameter-matched, random, permutation, and KL-budget controls alongside headline metrics.
- **Sealed Splits:** Never leak `HeldOutVault` or blind evaluation records into training or hyperparameter tuning.

## Privacy & Portability Checklist (Mandatory)

- [ ] No hardcoded absolute home-directory paths (e.g., user-specific home folders or `C:\Users\...`) — use `Path.home()`, `CGE_DATA_DIR`, or `~/CGE_DATA`.
- [ ] No personal machine hostnames, email addresses, API keys, or tokens.
- [ ] No raw OS hardware/package/partition dumps in `audit/` or `reports/`.
- [ ] Pre-registration SHA-256 protocol locks match `scripts/stage28_protocol.py` and `scripts/fgl_protocol.py`.
