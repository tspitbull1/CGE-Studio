# CGE-Studio Research Roadmap & Monitoring Tracker

> **Current `main`:** `v2.4.0-jepa-memkernel` + `#130`–`#138` & audit fixes | **Core `VERSION`:** `v1.29.2` | **Policy:** `NO_GO_WEIGHT_UPDATE` | **Evidence Graph:** `20` audited (`12 SUP / 8 NEG-INC`) | **Registry:** `121` reports

## Completed Milestones (`v2.0.0-fgl` → `v2.4.0+`)

| Stage / ID | Status | Verdict | Key Metric / Audit Caveat |
| :--- | :---: | :---: | :--- |
| **FGL-00..10** | `DONE` | `4 SUP / 6 INC / 1 LOCK` | 11/11 complete; `FGL-10` blind vault → `NO_GO_WEIGHT_UPDATE` |
| **MEM-12 / 12b / 12c** | `DONE` | `INC / SUP / SUP` | `PrefixTrieFSM` + bias; `verifier_slot_locked` = **`oracle_ceiling`** (per `Stage 29`) |
| **Stage 19 / MEM-12d** | `DONE` | `SUPPORTED` | Separated `Ret/Read/E2E`; `verifier_locked` = **`oracle_ceiling`** (per `Stage 29`) |
| **FGL-11 / Stage 23** (`#86`) | `DONE` | `INCONCLUSIVE` | Small L4 sample: `AuxK dead=51.41%`, `BatchTopK dead=69.51%` |
| **Stage 20** (`#87`) | `DONE` | `SUPPORTED` | Transfer 2.0 (`0.917–1.00`); `ECE` formula bug in recorded script |
| **Stage 21 / 21b** (`#88/#100`) | `DONE` | `FALSIFIED / SUPPORTED` | Linear probe `28.2%–66.7%`; `21b` rules match 6 synthetic templates |
| **Stage 22 / 24** (`#94/#95`) | `DONE` | `SUPPORTED` | `iWSP Decimal 1.00` (no unary `+`); `32B` packet `99.6–100%` (synthetic Gaussian) |
| **FGL-11b** (`#102`) | `DONE` | `SUPPORTED` | Full `L4`: `JumpReLU dead=0.0%, R²=0.9791` at dense `L0=209.81` (in-sample) |
| **MorbLM Runtime CLI** (`#104/#132`) | `DONE` | `ACTIVE` | Unified CLI; deterministic multi-source selection fixed |
| **Stage 29** (`#106`) | `DONE` | **`FALSIFIED`** | P0 Gold-Leakage Audit: non-leaky `candidate_set_fsm` = `26.67%–43.33%` |
| **MEM-13** (`#108/#132`) | `DONE` | `INCONCLUSIVE` | `abstain_bias` fixed & rerun on `CGE_DATA`: `Qwen cov=0.633 / sel_acc=0.571` (`bias=-6`) |
| **Stage 30** (`#112`) | `DONE` | `SUPPORTED` | Bidirectional transfer: `Procrustes 0.954–1.00`, `CCA 1.00` |
| **Stage 32** (`#114`) | `DONE` | `INCONCLUSIVE` | 90% pruning: `Random (0.954–0.982) ≥ Act/Fisher (0.787–0.944)` |
| **Stage 34 / GEO-12A** (`#116/#130`) | `DONE` | `SUPPORTED` | Orthogonal Hadamard (`384→512`, `896→1024`), fake-quant `TransferAcc=1.00` |
| **CGE-JEPA-01** (`#120`) | `DONE` | `INCONCLUSIVE` | No collapse (`std_min ≥ 0.207`), `cos=0.91–0.93`, OOD `top-1=0.115–0.182` |
| **MEM-14** (`#122`) | `DONE` | `SUPPORTED` | Storage-only (`zlib` KV): `1,070 B` (`3.69 B/fact`) vs `Flat RAG 0.619` (no LLM reader/eviction yet) |
| **CGE-UMB-01** (`#124`) | `DONE` | `SUPPORTED` | `IA³/LoRA/Steering/GOR`: `ID/OOD=1.00`, `forgetting=0.0` |
| **CGE-UMB-02** (`#126`) | `DONE` | **`FALSIFIED`** | All 6 latent methods (`+ROME/+TTT`) drop to `OOD 0.407–0.509` on Stage 21 |
| **FGL-11c** (`#136`) | `RERUN NEEDED` | `SUPPORTED` *(pre-fix)* | Train-only `theta` leakage fix applied + AST test; needs local rerun + live `KL` |
| **Stage 21c** (`#138`) | `DONE` | `SUPPORTED` *(scoped)* | `1.00` on 48 in-file UK/EN phrases; requires blind `Stage 21d` holdout |

## Next Cycle (`v2.5` — Leak-Free Reruns, Blind Holdouts & True Sub-4-Bit Tests)

| Priority | Track | Goal | Pass Criterion |
| :---: | :--- | :--- | :--- |
| **P0** | **`FGL-11c` rerun + KL** | Re-run patched `scripts/run_fgl11c_sparsity_matched_sae.py` on `CGE_DATA`, add live `KL` & `GuppyLM_baseline` | `dead < 0.10`, `R² >= 0.93`, `KL <= 0.02` at `L0 <= 32`, register `H-FGL11C` |
| **P0** | **`Stage 21d`** | Blind unseen UK/EN negation & epistemic holdout (`N >= 300`, separate from verifier code) | `OOD >= 0.90`, `TPR/TNR >= 0.85` including positive/negative double negation |
| **P1** | **`MEM-14b`** | Non-leaky `candidate_set_fsm` LLM reader over `MemKernel` + `>128 KB` eviction test | Deterministic tie-break, eviction policy verified, real reader metrics reported |
| **P1** | **`Stage 20b` / `Stage 24b`** | New script fixing `ECE = abs(acc - confidence)`; live `L5` hidden states in `32B` packet | True calibrated `ECE < 0.15`; real `L5` packet beats `Random 32B` |
| **P2** | **`GEO-12B/C` / `GEO-13/14`** | Sub-4-bit generative cliff, circuit-protected mixed precision, `162–172 KB` organ transfer, MoE pruning | Beats random matched-budget controls on held-out tasks |

> **Standalone LLM Benchmark App (PR `#140`):** See [`cge_bench/README.md`](../cge_bench/README.md) for the offline 2-window UI and headless CLI covering all 192 catalog entries (`HF_ADAPTED_NON_CANONICAL` vs canonical `CGE_DATA` suites).
