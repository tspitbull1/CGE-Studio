# Security Policy

## Cryptographic Artifact Integrity (Fail-Closed)

CGE Studio and MorbLM Runtime v1.0 enforce **fail-closed Ed25519 verification** before loading external model weights or runtime bundles:

- **Manifest:** `artifacts_manifest.json` records `SHA-256` digests for the frozen backbone, runtime bundle, pinned `ONNX INT8` `L5` graph, and Stage 17.3 adversarial adapter.
- **Signature & Key:** `artifacts_manifest.json.sig` is verified against the repository-pinned public key `artifacts_manifest.pub`.
- **Behavior on Tamper or Missing Manifest:** Loading aborts immediately (`FileNotFoundError` / signature verification exception). Never disable `verify_integrity=True` for untrusted artifacts.

## Untrusted-Input & Memory Boundaries

- **Source Authority:** Memory authority levels are assigned strictly via `SourceAuthorityRegistry`, never untrusted message fields.
- **Quote Grounding:** `Observer v2` enforces verbatim quote checks, entity/attribute binding, and transition ordering before writing facts.
- **Local Audit UI:** `app/memory_audit_ui.py` defaults to `127.0.0.1` (`CGE_AUDIT_HOST`) and operates read-only.
- **Secrets & Privacy:** External checkpoints, SQLite databases, `.env` files, and local caches are excluded via `.gitignore`. Never commit credentials, private keys, or personal system paths.

## Reporting a Vulnerability

Please report security issues privately through **GitHub Security Advisories** on the repository (`Security` → `Report a vulnerability`). Do not open public issues for exploitable vulnerabilities, credential leaks, or manifest-bypass bugs.
