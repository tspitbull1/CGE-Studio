# CGE Studio — Causal Geometric Engineering Research Lab

![Version](https://img.shields.io/badge/version-v1.29.2-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)
![Hardware](https://img.shields.io/badge/compute-CPU--first-orange)
![Manifest](https://img.shields.io/badge/manifest-Ed25519--signed-success)

> **A CPU-first research laboratory for neural representation geometry, mechanistic interpretability (SAE/Transcoder/FGL), causal steering, and evidence-preserving memory — without modifying base model weights.**

---

## Project Ecosystem

This project is split cleanly into two complementary repositories:

| Repository | Role | Scope |
| :--- | :--- | :--- |
| **[`CGE-Studio`](https://github.com/tspitbull1/CGE-Studio)** *(this repo)* | **Research Laboratory** | Representation geometry (`GEO-01`–`GEO-11c`), Arithmetic–Spectral Geometry (`ASG-01`–`ASG-05`), Platonic Self-Refinement (`PSR-01`), Feature Geometry Lab (`FGL-00`–`FGL-06` → `FGL-10`), Evidence-Preserving Memory (`MEM-01`–`MEM-11c`), pre-registration manifests, and NiceGUI audit UI. |
| **[`morblm-evolution-stage0`](https://github.com/tspitbull1/morblm-evolution-stage0)** | **Applied LLM Modification & Runtime** | Practical evolution of the 10.3M-parameter `MorbLM` language model (`Stage 0–18`, Portable Geometric Organs `GOR`, Interpretable Weight-Space Programming `iWSP`, `MorbLM Runtime v1.0` CLI & Companion Adapter) implementing discoveries from `CGE-Studio`. |

---

## Research Pillars

- **Representation & Decision-Boundary Geometry (`GEO-01`–`GEO-11c`):** Multi-token QP optimization with KKT verification, Fisher curvature modeling, bidirectional matched-KL cross-model transfer, angular specificity controls, and quantization geometry (`FP32` → `Q4` → `Q2` → `Ternary`).
- **Feature Geometry Lab (`FGL-00`–`FGL-10`):** Pre-registered mechanistic interpretability on immutable `GuppyLM_baseline.pt` with sealed `HeldOutVault`, TopK SAEs, sparse MLP Transcoders, Holm–Bonferroni contrastive controls, attribution patching, necessity/sufficiency audits, and quantization survival.
- **Arithmetic–Spectral & Self-Refinement Geometry (`ASG-01`–`ASG-05`, `PSR-01`):** Bilinear probes, operand-split bridges, spectral multiplicity, and rigorous falsification tests for geometric self-refinement.
- **Evidence-Preserving Memory (`MEM-01`–`MEM-11c`, `HYP-MEM-002`):** SQLite provenance-tracked memory, temporal multi-branch conflict graphs (`contested` / `retracted`), strict `as_of` isolation, `Observer v2` quote guards, and `EvidenceValidator`.
- **Anti-Inflation Safeguards:** 3-state verdict discipline (`SUPPORTED` / `INCONCLUSIVE` / `FALSIFIED`), SHA-256 locked preregistration manifests, matched-KL and random/permuted controls, and Ed25519 fail-closed artifact verification.

---

## Key Verified Results (`v1.29.2`)

| Track / Stage | Key Metric | Outcome | Reference |
| :--- | :--- | :--- | :--- |
| **`GEO-04` Curvature** | Zero-param Fisher model | `R²_val = 0.9633` | [`reports/v16/Stage1_GEO04_CurvatureMapping_Report.md`](reports/v16/Stage1_GEO04_CurvatureMapping_Report.md) |
| **`GEO-08c` Controlled Transfer** | Same-boundary donor QP (`N=14`) | `cos = +0.3425`, `14/14 Rank(c)=1` (`9/14` within `KL ≤ 0.025`) | [`reports/v17/Stage3_GEO08c_ControlledTransfer_Report.md`](reports/v17/Stage3_GEO08c_ControlledTransfer_Report.md) |
| **`GEO-11c` Angular Specificity** | `MorbLM → Qwen2.5-0.5B` (`M=20/seed`) | `SUPPORTED` (`HB=0.049`, `0°:+2.66 / 180°:-2.70`) | [`reports/geo/Stage28A_GEO11c_Specificity.json`](reports/geo/Stage28A_GEO11c_Specificity.json) |
| **`MEM-07` Evidence-Preserving** | 6 independent ablation configs (`N=150`) | **`150/150` (`100.0%`)**, `0.0%` future leakage | [`reports/mem/Stage7_MEM07_EvalV2_Report.md`](reports/mem/Stage7_MEM07_EvalV2_Report.md) |
| **`MEM-11c` NL Universality** | Adversarial NL stress test (`N=240`) | Upgraded pipeline **`1.0`** vs legacy `0.1667` | [`reports/mem/Stage28B_MEM11c_SlotLocked.json`](reports/mem/Stage28B_MEM11c_SlotLocked.json) |
| **`PSR-01` Self-Refinement** | Intra- & cross-model (`H0→H3`) | `FALSIFIED` (archived verbatim) | [`reports/geo/Stage28C_PSR01_SelfRefinement.json`](reports/geo/Stage28C_PSR01_SelfRefinement.json) |
| **`FGL-04 / 05 / 06`** | Attribution, ablation & Q8/Q4/Q2 survival | `SUPPORTED` (`L5 K=20: 2.47×`, `Q4 sign=96.7%`) | [`reports/fgl/`](reports/fgl/) |

### Feature Geometry Lab Progress (`7 / 11` Complete)

| Stage | Status | Verdict | Key Finding |
| :--- | :---: | :---: | :--- |
| `FGL-00` Preregistration & Vault | Done | Locked | Dev `N=480` disjoint from sealed `HeldOutVault` `N=240` |
| `FGL-01` TopK SAE (`L4`/`L5`) | Done | `INCONCLUSIVE` | Val `R² = 0.900–0.928`, beats PCA/Random; dead ratio `0.34–0.53` |
| `FGL-02` Sparse MLP Transcoder | Done | `INCONCLUSIVE` | Logit recovery `0.956–0.971` (slightly below linear MLP) |
| `FGL-03` Contrastive Features | Done | `INCONCLUSIVE` | Holm–Bonferroni `p ≥ 0.69` across 4 contrastive families |
| `FGL-04` Attribution & Patching | Done | **`SUPPORTED`** | `L4: 1.892`, `L5: 2.471` causal recovery vs `≤0.318` controls |
| `FGL-05` Ablation & Amplification | Done | **`SUPPORTED`** | `L5` necessity & sufficiency supported (`NLL drift=0.0`, `d2=0.0`) |
| `FGL-06` Cross-Layer & Quant | Done | **`SUPPORTED`** | `Q8: 1.00`, `Q4: 0.967`, `Q2: 0.533` sign agreement |
| `FGL-07`–`FGL-10` | Planned | — | Alignment, matched-KL steering, circuits, blind `HeldOutVault` |

> Full chronological experiment tables (`MEM-07-Live`, `MEM-08`, `Stage 15–28`, `FGL-00..06`) are preserved verbatim in **[`docs/EXPERIMENTS_LOG.md`](docs/EXPERIMENTS_LOG.md)**.

<!-- CGE_RELEASES_START -->
## Актуальний стан та релізи

- **Актуальна гілка та коміт:** `main` (`0d730e0`)
- **Заморожений GEO-стек (`v1.7.0..HEAD`):** без змін (заморожено з `v1.7.0`)

| Версія | Що зроблено | Ключова метрика / результат | Звіт / скрипт |
| :--- | :--- | :--- | :--- |
| **`v1.13.3`** | Явні `event_id`/`claim_id` у `_log_trans`, єдиний власник транзакції та відкат після збою | Атомарний відкат у `MemoryAuditService` | `memory/audit_service.py` |
| **`v1.14.0`** | Корпус заземлення 600 прикладів (`361` train / `123` val / `116` heldout, ≤256 токенів) | `600/600` перевірено в ізольованих інстансах | `data/mem_corpus_v1_14_0/` |
| **`v1.14.1`** | Каркас бенчмарку читачів (`GuppyLM`, `MorbLM-v0.2`, `Qwen`) | Валідаційний звіт на `123` кейсах | `reports/mem/Stage14_MEM141_ReaderBenchmark.json` |
| **`v1.15.0`** | SFT копії `MorbLM_v0.3_sft.pt` (2 епохи, 182 кроки) | Val loss `9.040963 -> 2.475012`, Heldout loss `8.333249 -> 3.108489` | `reports/mem/Stage15_MEM150_MorbLM_v03_SFT.json` |
| **`v1.16.0`** | Контрольні baseline: темпоральний граф і лінійний зсув активацій (`alpha=0.05`) | Graph grounded acc: `1.0` | `reports/mem/Stage16_MEM160_Baselines.json` |
| **`v1.17.0`** | Пакет `GEO-09A..D` з matched-KL та random-direction контролями | Boundary alignment: val `0.6`, heldout `0.4167` | `reports/mem/Stage17_MEM170_GEO09_Suite.json` |
<!-- CGE_RELEASES_END -->

---

## Repository Layout

```text
CGE-Studio/
├── app/                     # NiceGUI dashboard, report viewer & memory audit inspector
├── archive/legacy_setup/    # Historical v1.0–v1.3 setup/patch scripts (archival only)
├── audit/                   # Anonymized hardware profile, model passports & inventories
├── benchmark/ causal/ core/ # Evaluators, geometric optimizer, model registry
├── data/ datasets/          # Tracked manifests (heavy JSONL/weights live in CGE_DATA_DIR)
├── database/ memory/        # SQLite schemas, temporal graph, Observer v2, Validator
├── diagnostics/ donors/     # Geometry diagnostics, Procrustes alignment & Plato's Key
├── docs/                    # Preprints (PDF/LaTeX/MD), preregistrations, EXPERIMENTS_LOG.md
├── integrations/            # Companion Tier-0 adapter (MorbLMCompanionAdapter)
├── interventions/ models/   # Steering methods & GuppyLM/MorbLM loaders
├── reports/                 # Structured JSON/Markdown reports (v15–v17, mem, geo, asg, fgl)
├── scripts/                 # Reproducible experiment runners & fgl_protocol.py
├── tests/                   # Schema, invariance, Ed25519 manifest & privacy hygiene tests
├── morblm_unified_cli.py    # Canonical MorbLM Runtime v1.0 CLI
├── artifacts_manifest.json  # Ed25519-signed SHA-256 manifest (.sig + .pub)
├── pyproject.toml           # PEP 621 packaging & optional extras
└── VERSION                  # Single source of truth (v1.29.2)
```

---

## Quick Start

```bash
# 1. Configure portable environment variables (no hardcoded user paths)
cp .env.example .env

# 2. Install base/dev tools (add [ml], [ui], [onnx] as needed for GPU/CPU model runs)
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 3. Run lightweight consistency, schema, and privacy tests
pytest tests/test_repo_consistency.py tests/test_privacy_hygiene.py \
       tests/test_stage26_invariants.py tests/test_stage28_results_invariants.py \
       tests/test_fgl00_prereg_invariants.py tests/test_fgl04_attribution_invariants.py \
       tests/test_fgl05_ablation_invariants.py tests/test_fgl06_quant_invariants.py -v

# 4. Run full runtime CLI or NiceGUI audit UI (requires external CGE_DATA_DIR weights)
python3 morblm_unified_cli.py --info
./start_cge.sh
```

External model checkpoints, activation caches, and `HeldOutVault.json` are excluded from git and resolved portably via `CGE_DATA_DIR` (default `~/CGE_DATA`).

---

## Threat Model & Limitations

- **Untrusted Sources:** Authority is assigned solely via `SourceAuthorityRegistry`, never message metadata.
- **Circular Corroboration:** `MemoryReflector` blocks self-promotion from shared `_root_source` origins.
- **Temporal Leakage:** `get_relevant_conflicts(as_of)` strictly isolates future conflicts.
- **Fabricated / Stale Outputs:** `EvidenceValidator` rejects unsupported, cross-attribute, or precision-drifted claims.
- **Open Limitations:** `MEM-07` (`N=150`) uses deterministic structured markup; unconstrained NL grounding remains harder for ~10M–0.5B models. `MorbLM`'s primarily Ukrainian corpus limits `english_paraphrase` generalization (`25%` in Stage 17.3). Automated `pytest` checks verify software/schema integrity rather than scientific proof.

---

## Documentation Index

- **Experiment Archive:** [`docs/EXPERIMENTS_LOG.md`](docs/EXPERIMENTS_LOG.md)
- **Applied MorbLM Evolution:** [`MORBLM_EVOLUTION.md`](MORBLM_EVOLUTION.md) · [`README_MORBLM.md`](README_MORBLM.md)
- **Reproducibility & SHA-256 Checksums:** [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)
- **Preprints & Release Notes:** [`docs/preprint_v1_29_1.pdf`](docs/preprint_v1_29_1.pdf) · [`docs/preprint_v1_29_1.tex`](docs/preprint_v1_29_1.tex) · [`docs/PREPRINT_v1_29_0_EN.md`](docs/PREPRINT_v1_29_0_EN.md) · [`docs/PREPRINT_v1_29_0.md`](docs/PREPRINT_v1_29_0.md) · [`docs/RELEASE_NOTES_v1_29_1.md`](docs/RELEASE_NOTES_v1_29_1.md)
- **Governance:** [`CHANGELOG.md`](CHANGELOG.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md) · [`LICENSE`](LICENSE)
