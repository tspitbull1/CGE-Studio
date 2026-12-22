## Summary
- What research experiment, memory safeguard, or infrastructure change does this PR make?
- Scope: [ ] Geometry (`GEO`/`ASG`/`JET`/`PSR`)  [ ] Feature Geometry Lab (`FGL`)  [ ] Memory (`MEM`)  [ ] Hygiene / Docs / CI

## Reproducibility & Tests
- [ ] `VERSION`, `pyproject.toml`, and updated `reports/**/*.json` remain consistent.
- [ ] Locked protocol files (`scripts/stage28_protocol.py`, `scripts/fgl_protocol.py`) match their SHA-256 hashes in `docs/*_PREREGISTRATION.json`.
- [ ] Automated checks ran locally (`pytest` lightweight suite + `py_compile`).

## Privacy & Portability Checklist
- [ ] No hardcoded absolute home-directory paths (e.g., user-specific home folders or `C:\Users\...`).
- [ ] No personal machine hostnames, email addresses, API keys, or tokens.
- [ ] No raw OS hardware/package/partition dumps added to `audit/` or `reports/`.
- [ ] `tests/test_privacy_hygiene.py` passes.
