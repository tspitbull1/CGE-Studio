# CGE-Studio — Research Gap Register (Post-v2.4.0 Audit)

> **Policy:** `NO_GO_WEIGHT_UPDATE` remains active for MorbLM backbone weights until a method passes independent blind OOD evaluation without catastrophic forgetting.

## 1. Completed Tracks (Archived with Audit Scope Notes)
- **`GEO-12A` (Stage 34, `#116/#130` — `SUPPORTED`):** Fake quantization of hidden representations & linear organ only (orthogonal Hadamard padding `384→512`, `896→1024`, 4-level `Q2`), `TransferAcc = 1.00`, `Ternary_Rotated causal_flip = 1.00`.
- **`CGE-JEPA-01` (`#120` — `INCONCLUSIVE`):** No variance collapse (`std_min ≥ 0.207`), `cos = 0.911–0.929`, but low OOD `top-1` (`0.115–0.182`) vs linear baseline (`0.120–0.167`).
- **`MEM-14` (`#122` — `SUPPORTED`, storage-only):** `zlib` KV `MemKernel` hits `1.00` at `1,070 B` (`3.69 B/fact`) vs `Flat RAG 0.6194`, but does **not** include an LLM reader or `>128 KB` eviction stress.
- **`CGE-UMB-01` (`#124` — `SUPPORTED`) / `CGE-UMB-02` (`#126` — `FALSIFIED`):** All 4 methods achieve `1.00` on easy tasks with zero forgetting, yet all 6 latent methods (`+ROME/+TTT`) drop to `OOD 0.407–0.509` on Stage 21 hard negation.
- **`Stage 21c` (`#138` — `SUPPORTED`, scoped):** `1.00` on 48 in-file UK/EN phrases via keyword markers; true blind OOD remains open (`Stage 21d`).
- **`FGL-11c` (`#136` — patched, rerun pending):** Train-only `theta` calibration fix applied (eliminating eval-set leakage on `X_ev`); awaiting local rerun on `CGE_DATA` with live `KL`.

## 2. Truly Open Research Tracks (`v2.5`)

| Priority | Track ID | Objective | Mandatory Controls / Fix |
| :---: | :--- | :--- | :--- |
| **P0** | **`FGL-11c` (rerun)** | Re-run patched sparsity-matched SAE (`L0 <= 32`) on `GuppyLM_baseline` & `MorbLM`, add live `KL` & `cross_seed_cosine` | Train-only `theta`, `KL <= 0.02`, held-out split, add `H-FGL11C` to Evidence Graph |
| **P0** | **`Stage 21d`** | Blind naturalistic UK/EN negation & epistemic holdout (`N >= 300`, separate from verifier code) | Disjoint author test set, separate positive vs negative double negation |
| **P1** | **`MEM-14b`** | Non-leaky `candidate_set_fsm` + free-gen LLM reader over `MemKernel` + `>128 KB` eviction stress | Zero oracle leakage, deterministic tie-breaking, eviction recall curve |
| **P1** | **`Stage 20b`** | Corrected `ECE = abs(acc - confidence)` transfer evaluation (preserving `H-ST20` SHA-256) | Compare against `Random`/`Shuffled` anchors |
| **P1** | **`Stage 24b`** | `32B` latent organ communication packet on **live `L5` hidden states** (beyond Gaussian prototypes) | `Random 32B`, causal packet swap, provenance fidelity |
| **P2** | **`GEO-12B`** | Sub-4-Bit Phase Cliff on full generative perplexity & reasoning | Weight-only `FP32/BF16/Q8/Q4/Q3/Q2/Ternary` |
| **P2** | **`GEO-12C`** | Circuit-Protected Mixed Precision (`K=4..20` causal channels kept in `FP16/Q8`) | Random protected channels of equal byte budget |
| **P2** | **`GEO-13 / GOR-08`** | Cross-model causal portability & `162–172 KB` reasoning organ transfer | Random organ, adapter, Procrustes, CCA, Optimal Transport |
| **P2** | **`GEO-14`** | Structural MoE / channel pruning (Pack-of-Pups vs Magnitude vs Fisher vs Random) | Equal parameter budget, generative + reasoning retention |

> **Benchmark Runner (`cge-bench`, PR `#140`):** See [`cge_bench/README.md`](../cge_bench/README.md) for portable verification and honest two-axis scoring across arbitrary local HF models and black-box APIs.
