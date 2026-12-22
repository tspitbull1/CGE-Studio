# Contributing to CGE Studio

Thank you for contributing to the **CGE Studio** research laboratory!

## Repository Split

- Submit **research experiments** (`GEO`, `ASG`, `PSR`, `FGL`, `MEM`), preregistration manifests, and audit UI changes to **`CGE-Studio`**.
- Submit **applied MorbLM model evolution & Runtime v1.0** changes to **`morblm-evolution-stage0`**.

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
- [ ] No edits to `artifacts_manifest.json`, `.sig`, or `.pub` unless intentionally re-signing released artifacts.
