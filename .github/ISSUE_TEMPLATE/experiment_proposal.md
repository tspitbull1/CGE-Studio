---
name: Experiment Proposal
about: Propose a pre-registered CGE Studio research experiment
title: "[exp] "
labels: research
---

## Hypothesis
- **ID / Track:** (e.g., `FGL-07`, `GEO-12`, `MEM-12`)
- **Claim:**

## Anti-Inflation & Controls
- **Immutable Reference:** `GuppyLM_baseline.pt` (`0%` weights modified)
- **Seeds:** (3 independent seeds)
- **Controls:** (random, permutation, token-length, matched-KL, etc.)
- **Falsification Criteria:** (exact conditions for `SUPPORTED` / `INCONCLUSIVE` / `FALSIFIED`)

## Held-Out Isolation
- Confirm sealed evaluation splits (`HeldOutVault` / blind sets) remain untouched during tuning.
