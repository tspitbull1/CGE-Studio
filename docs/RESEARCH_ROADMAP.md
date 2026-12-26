# CGE-Studio Research Roadmap & Monitoring Tracker

> **Current `main`:** `v2.2.0-modular-runtime` + `Stage 29` (`#107`) & `MEM-13` (`#109`) | **Core `VERSION`:** `v1.29.2` | **Policy:** `NO_GO_WEIGHT_UPDATE` | **CI:** GitHub Actions `pytest` (green)

## Completed Milestones (`v2.0.0-fgl` → `v2.2.0` + Audits)

| Stage | Status | Verdict | Key Metric / Audit Caveat |
| :--- | :---: | :---: | :--- |
| **FGL-00..10** | `DONE` | `4 SUP / 6 INC / 1 LOCK` | 11/11 complete; `FGL-10` blind vault → `NO_GO_WEIGHT_UPDATE` |
| **MEM-12 / 12b / 12c** | `DONE` | `INC / SUP / SUP` | `PrefixTrieFSM` + `ABSTAIN` bias (`Qwen→1.00`); `verifier_slot_locked` = **`oracle_ceiling`** (per `Stage 29`) |
| **Stage 19 / MEM-12d** | `DONE` | `SUPPORTED` | Separated `Ret/Read/E2E` (incl. Multi-hop); `verifier_locked` = **`oracle_ceiling`** (per `Stage 29`) |
| **FGL-11 / Stage 23** (`#86`) | `DONE` | `INCONCLUSIVE` | Small L4 sample: `AuxK dead=51.41%`, `BatchTopK dead=69.51%` |
| **Stage 20** (`#87`) | `DONE` | `SUPPORTED` | Transfer 2.0 (`0.917–1.00` vs `0.278–0.653` controls); *note:* `ECE` formula bug in recorded script |
| **Stage 21** (`#88`) | `DONE` | `FALSIFIED` | Linear probe OOD negation (`N=540`): `28.2%–66.7%` (`Morb TPR=0.0`) |
| **Stage 22** (`#94`) | `DONE` | `SUPPORTED` | iWSP Decimal AST + `%` + units + prose guard (`1.00` vs `0.7104`); lacks unary `+` |
| **Stage 24** (`#95`) | `DONE` | `SUPPORTED` | `32B int8` packet (`99.6–100%` vs `Random 11.7%`); synthetic Gaussian states only |
| **Infra** (`#96`) | `DONE` | `PASS` | Research Evidence Graph (`11` hypotheses: `7 SUP`, `4 NEG/INC`) + SHA-256 auditor (`H-FGL10` fixed, `H-ST29` added) |
| **Stage 21b** (`#100`) | `DONE` | `SUPPORTED` | Structured Semantic Verifier: `1.00` on Stage 21 synthetic templates (needs naturalistic OOD in `21c`) |
| **FGL-11b** (`#102`) | `DONE` | `SUPPORTED` | Full `L4` (`14,036` tok): `JumpReLU dead=0.0%, R²=0.9791, KL=0.0199` at dense `L0=209.81` (in-sample); `AuxK dead=17.75%` (`L0=15.81`) |
| **MorbLM Runtime CLI** (`#104`) | `DONE` | `ACTIVE` | Unified CLI (`Router + MEM-12d + iWSP + 32B + Stage 21b`); deterministic source selection fixed |
| **Stage 29** (`#106`) | `DONE` | **`FALSIFIED`** | P0 Gold-Leakage Audit: non-leaky `candidate_set_fsm` exact = `26.67%–43.33%` (exposes `oracle_ceiling`) |
| **MEM-13** (`#108`) | `RERUN NEEDED` | `INCONCLUSIVE` | `abstain_bias=bias` drop fixed in `scripts/run_mem13_selective_reader.py`; rerun locally on `CGE_DATA` |

## Next Cycle (`v2.3` — Honest Reruns, Sparsity Matching & Naturalistic OOD)

| Priority | Stage | Goal | Pass Criterion |
| :---: | :--- | :--- | :--- |
| **P0** | **MEM-13 rerun** | Re-run fixed `scripts/run_mem13_selective_reader.py` on `CGE_DATA` & register `H-MEM13` | Non-flat Coverage-Risk curve across `[-10..0]` + valid SHA-256 in Evidence Graph |
| **P0** | **Stage 20b / 24b** | Fix `ECE = abs(acc - confidence)` in new script; test `32B` packet on real `L5` hidden states | True calibrated `ECE < 0.15`; real `L5` packet beats `Random 32B` (`>0.90` channels) |
| **P1** | **FGL-11c** | Sparsity-matched (`L0 <= 32`) `AuxK` vs `JumpReLU` SAE on held-out validation split | `dead_ratio < 0.10`, `R² >= 0.93`, `KL <= 0.02`, `stab >= 0.50` (`3/3` seeds) |
| **P1** | **Stage 21c** | Blind naturalistic UK/EN negation & contradiction suite (beyond Stage 21 templates) + torch-free runtime import | `OOD >= 0.90` on unseen phrasings (`"не є"`, `"не активний"`, `"хибне"`) |
| **P1** | **MEM-14** | Non-leaky `candidate_set_fsm` (`Stage 29`) scaling on `Qwen2.5-1.5B/3B` or copy-only LoRA | `exact >= 0.85`, `value >= 0.80`, `abstain >= 0.80` without gold leakage |
| **P2** | **FGL-13 / GEO-12** | Context-gated minimal-circuit steering (`K=4..8`) & circuit-protected mixed precision (`Q4→Q3→Q2`) | `bidir_gap > 0` (`3/3` seeds, `KL <= 0.10`); `+Δsign >= 0.15` vs random protected channels |
