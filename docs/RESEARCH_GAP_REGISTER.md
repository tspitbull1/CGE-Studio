# CGE-Studio — Research Gap Register (Post-v2.3.0 Audit)

> **Policy:** `NO_GO_WEIGHT_UPDATE` remains active for MorbLM backbone weights until a method passes independent blind OOD evaluation without catastrophic forgetting.

## 1. Disambiguated Quantization IDs (`GEO-12`)
- **`GEO-12A` (Completed — Stage 34):** Quantization Invariant Transfer (`FP32/BF16/Q8/Q4/Q2/Ternary/Ternary_Rotated`, `TransferAcc = 1.00`, `Ternary_Rotated causal_flip = 1.00`).
- **`GEO-12B` (Open):** Sub-4-Bit Phase Cliff on full generative perplexity & reasoning.
- **`GEO-12C` (Open):** Circuit-Protected Mixed Precision (preserving causal features at higher bit-width).

## 2. Prioritized Open Research Tracks

| Priority | Track ID | Objective | Mandatory Controls |
| :---: | :--- | :--- | :--- |
| **P0** | **`CGE-JEPA-01`** | Predictive Latent Geometry (context encoder -> latent predictor -> target encoder on frozen GuppyLM/MorbLM states + temporal OOD) | Random predictor, Linear predictor, Persistence baseline, Shuffled temporal pairs, Collapse audit |
| **P0** | **`MEM-14`** | Non-leaky Reader + MemKernel (128KB/256KB/512KB) vs MEM Graph vs Flat RAG | Zero oracle leakage (`candidate_set_fsm` + free generation), bytes/fact, recall, conflict rate |
| **P1** | **`FGL-11c`** | Sparse Dead-Feature Cure (`dead_ratio < 10%` **at** `L0 <= 32`, resolving JumpReLU high `L0=209.8`) | TopK baseline, AuxK, BatchTopK, JumpReLU L0-calibrated |
| **P1** | **`GEO-13 / GOR-08`** | Cross-Model Causal Portability & 172KB/162KB Reasoning Organ Benchmark | Random organ, Learned adapter, Procrustes, CCA, Optimal Transport |
| **P1** | **`GEO-14`** | Structural MoE / Channel Pruning (Pack-of-Pups vs Magnitude vs Fisher vs Random) | Equal parameter budget, generative + reasoning retention |
| **P1** | **`CGE-UMB-01`** | Universal Modification Benchmark (LoRA, DoRA, IA³, Adapters, Steering, LoReFT, ROME/MEMIT, TTT) | Identical task suite, parameter budget, RAM, OOD, catastrophic forgetting |
