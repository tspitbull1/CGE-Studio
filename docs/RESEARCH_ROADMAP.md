# CGE-Studio Research Roadmap & Monitoring Tracker

> **Current `main`:** `v2.0.0-fgl` | **Policy:** `NO_GO_WEIGHT_UPDATE` | **CI:** GitHub Actions `pytest` (green)

## Completed & Verified Milestones

| Stage | Status | Key Metric / Finding |
| :--- | :---: | :--- |
| **FGL-00..10** | `DONE` | 11/11 stages complete; `FGL-10` blind vault -> `NO_GO_WEIGHT_UPDATE` |
| **MEM-12 / 12b / 12c** | `DONE` | `PrefixTrieFSM` + `ABSTAIN` calibration + `VALUE \| SRC` transfer = `1.00` across 3 models |
| **Stage 19 / MEM-12d** | `DONE` | Reader Competence & Multi-hop (`No-Mem` vs `BM25` vs `Graph` vs `Verifier+Lock`), separated `Ret/Read/E2E` |
| **CI + Hygiene** | `DONE` | `.github/workflows/ci.yml` green, `requirements.txt`, `README.md` CI badge |

## Active Research Queue (Full Ordered Plan — Nothing Dropped)

| Order | Stage / Issue | Goal | Pass Criterion |
| :---: | :--- | :--- | :--- |
| **DONE** | **FGL-11 / Stage 23** (`#86`) | Dead-Feature Cure (`AuxK` vs `BatchTopK SAE` on `GuppyLM_baseline`) | `dead_ratio < 0.10`, `R² >= 0.93`, `KL <= 0.02`, 3-seed stability |
| **DONE** | **Stage 20** (`#87`) | Portable Organ Transfer 2.0 (`Direct` / `Procrustes` / `Shared Latent` / `Socket` + `Random`) | Quantify zero-shot vs socket-adapted transfer across models |
| **DONE** | **Stage 21** (`#88`) | Semantic Generalization (Out-of-Template Negation & Contradiction, N=500+) | `Acc >= 0.85` on unseen syntactic structures without `ABSTAIN` collapse |
| **DONE** | **Stage 22** | iWSP Generalization & Compositional Arithmetic (`(a+b)-c`, negatives, decimals, units) | Exact operation/operand routing + zero degradation on free generation |
| **DONE** | **Stage 24** (`#95`) | Organ Communication Protocol (`16B / 32B / 64B / 128B` vs `Random 32B`) | Preserve uncertainty, provenance, and causality across organs |
| **DONE** | **Infra** (`#96`) | Research Evidence Graph, Hypothesis & Negative Results Registry, Independent Auditor | Automated link: `Hypothesis -> Experiment -> Artifact SHA-256 -> Verdict` |

## Next Cycle (v2.2.0 — Closing Negative Results & Runtime Integration)

| Order | Stage | Goal | Pass Criterion |
| :---: | :--- | :--- | :--- |
| **DONE** | **Stage 21b** | Structured Semantic Verifier for OOD Negation & Contradiction | `OOD >= 0.95`, `TPR/TNR >= 0.95` vs Stage 21 probe (`0.67`) |
| **DONE** | **FGL-11b** | AuxK & JumpReLU SAE on full `FGL-00` L4 cache (`14,036` tokens) | `dead_ratio < 0.10`, `R² >= 0.93`, `KL <= 0.02` |
| **DONE** | **MorbLM Runtime CLI** | Unified Modular Cognitive Runtime (`Router + MEM-12d + iWSP + 32B + Verifier`) | End-to-end deterministic routing + zero prose interference |
