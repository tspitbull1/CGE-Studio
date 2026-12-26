# CGE-Studio Research Roadmap & Monitoring Tracker

> **Current `main`:** `v2.0.0-fgl` | **Policy:** `NO_GO_WEIGHT_UPDATE` | **CI:** GitHub Actions `pytest` (green)

## Completed & Verified Milestones

| Stage | Status | Key Metric / Finding |
| :--- | :---: | :--- |
| **FGL-00..10** | `DONE` | 11/11 stages complete; `FGL-10` blind vault -> `NO_GO_WEIGHT_UPDATE` |
| **MEM-12** | `DONE` | `PrefixTrieFSM` -> `SlotInt=1.00`, `SemSub=0.00`; exposed `MorbLM` over-abstention |
| **MEM-12b** | `DONE` | `ABSTAIN` logit-bias + `verifier_exact_slot=1.00` across all 3 models (`SUPPORTED`) |
| **MEM-12c** | `DONE` | Cross-model transfer (`VALUE \| SRC`): `Val/Prov/Temp/Con=1.00`, `Unsup=0.00` (`SUPPORTED`) |
| **CI + Hygiene** | `DONE` | `.github/workflows/ci.yml` green, `requirements.txt`, `README.md` CI badge |

## Active Research Queue (Tracked via GitHub Issues)

| Order | Stage | Goal | Pass Criterion |
| :---: | :--- | :--- | :--- |
| **1** | **MEM-12d (Stage 19)** | MEM Reader Competence + Multi-hop (`No-Memory` vs `BM25` vs `MEM Graph` vs `Verifier + Slot Lock`) | Separate `Retrieval`, `Reader`, `E2E` on blind 3-seed split |
| **2** | **FGL-11 (Stage 23)** | Dead-Feature Cure (`AuxK` vs `BatchTopK SAE` on `GuppyLM_baseline`) | `dead_ratio < 0.10`, `R² >= 0.93`, `KL <= 0.02`, 3-seed stability |
| **3** | **Stage 20** | Portable Organ Transfer 2.0 (`Direct` / `Procrustes` / `Shared Latent` / `Socket` + `Random` controls) | Quantify zero-shot vs socket-adapted transfer across models |
| **4** | **Stage 21** | Semantic Generalization (Negation & Contradiction out-of-template, N=500+) | `Acc >= 0.85` on unseen syntactic structures without `ABSTAIN` collapse |
