# Security Policy

## Pre-Registration & Protocol Integrity

CGE Studio locks experimental protocols via `SHA-256` hashes verified in CI before running confirmatory checks:

- **Stage 28 Protocol:** `docs/STAGE28_PREREGISTRATION.json` pins `protocol_module_sha256` for `scripts/stage28_protocol.py`.
- **Feature Geometry Lab Protocol:** `docs/FGL_PREREGISTRATION.json` pins `fgl_protocol_sha256` for `scripts/fgl_protocol.py` and keeps `HeldOutVault.json` sealed until `FGL-10`.
- **Immutable Control:** `GuppyLM_baseline.pt` is preserved read-only across all research runs.

## Untrusted-Input & Memory Boundaries

- **Source Authority:** Memory authority levels are assigned strictly via `SourceAuthorityRegistry`, never untrusted message fields.
- **Quote Grounding:** `Observer v2` enforces verbatim quote checks, entity/attribute binding, and transition ordering before writing facts.
- **Local Audit UI:** `app/memory_audit_ui.py` defaults to `127.0.0.1` (`CGE_AUDIT_HOST`) and operates read-only.
- **Secrets & Privacy:** External checkpoints, SQLite databases, `.env` files, and local caches are excluded via `.gitignore`. Never commit credentials, private keys, or personal system paths.

## Reporting a Vulnerability

Please report security issues privately through **GitHub Security Advisories** on the repository (`Security` → `Report a vulnerability`). Do not open public issues for exploitable vulnerabilities, credential leaks, or validation-bypass bugs.
