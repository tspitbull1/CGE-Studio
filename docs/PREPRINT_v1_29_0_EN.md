# MorbLM Runtime v1.0: Modular Neural-Symbolic Organs, Cross-Model Socket Transfer, and 32-Byte Latent Protocols over a Frozen 10.3M Backbone

**Technical Preprint (v1.0)**  
**Framework:** CGE Studio `v1.29.0` (`33/33 pytest` verified)  
**Frozen Backbone:** `MorbLM_v0.4b_sft` (10.3M parameters, `0%` base weight modification)  
**Evaluation Hardware:** CPU-only (Intel Core 5, 32 GB RAM, Ubuntu Linux)  
**Repositories:** `tspitbull1/CGE-Studio` · `tspitbull1/morblm-evolution-stage0`

## Abstract

Full supervised fine-tuning (SFT) of compact language models (~10M parameters) on exact arithmetic and structured memory tasks induces severe catastrophic forgetting—degrading base capabilities by up to `90%` in `MorbLM_v0.5` while achieving only `13%` arithmetic accuracy. We present **MorbLM Runtime v1.0**, a modular neural-symbolic runtime layered atop a completely frozen `MorbLM_v0.4b_sft` backbone (`0%` base weights modified; `+694.41 KB` or `+2.02%` bundle overhead).

The runtime integrates four components: (1) **Interpretable Weight-Space Programming (iWSP)** micro-organs (`32` exact parameters plus `IWS-08`) reconstructed deterministically from text specifications; (2) **10-neuron Sparse Autoencoder (SAE) organs** extracted from layer `L5` and transferred across model architectures via an unsupervised linear `Socket`; (3) **hybrid semantic verification** combining `IWS-01` numeric equality checking with a zero-leakage `AdversarialPairAdapter` (`23.1K` parameters); and (4) a **single-pass 32-byte latent message protocol** for inter-organ state exchange. Across `1,056` queries and 3 independent seeds (**Stage 17.2**), the runtime achieves **`100%`** accuracy on `10× OOD` arithmetic (`p99 = 0.0234 ms`) and structured `MEM-10` retrieval (`p99 = 0.3727 ms`) within `324.5 MB` peak RSS—yielding `130–589×` lower latency than autoregressive fallback on measured structured tasks with `0%` false routing and `0%` generative regression on open-ended dialogue.

## 1. Methodology

### 1.1. Frozen Backbone & Cryptographic Integrity (Stages 16.1, 17.1)
All modular components are packaged in a versioned bundle (`MorbLM_v1_0_bundle.pt`, `694.41 KB`). At initialization (`verify_integrity=True`), the runtime verifies `SHA-256` digests for the frozen `MorbLM_v0.4b_sft.pt` checkpoint, all bundle tensors/specs (SAE slice, linear `Socket`, `View Adapter`, Stage 14.4 spec), and an optional `ONNX INT8` `L5` graph, falling back safely to PyTorch if any ONNX digest is absent or mismatched.

### 1.2. Interpretable Weight-Space Programming — iWSP (Stages 13, 14.1)
Deterministic micro-networks are analytically reconstructed from compact text specifications: `IWS-01` (`9` params, numeric equality), `IWS-02` (`17` params, `max`/`delta`), `IWS-03` (`6` params, scale-invariant `add`/`sub`), and `IWS-08` (structured `MEM-10` solver guarded by strict `Entity.attr = value` schema validation).

### 1.3. SAE Organ Compilation & Cross-Model Socket Transfer (Stages 14.2–14.4, 16.3)
A Sparse Autoencoder is trained on layer `L5` activations of a donor model (`GuppyLM_baseline`), from which 10-neuron functional organs (`mem10_abstain`, `reasoning_vs_facts`, `negation_detect`) are compiled. Frozen organs transfer to target backbones (`MorbLM_v0.4b_sft`, `Qwen2.5-0.5B-Instruct`) exclusively through an unsupervised linear `Socket`, keeping both organ and target backbone weights frozen.

### 1.4. Hybrid Semantic Verification (Stages 15b, 16.5b, 17.3)
Raw `L5` representations exhibit negation collapse (`GuppyLM = -0.012`, `MorbLM = -0.198` cosine separation). While a contrastive adapter (`Stage 15b`) resolved template pairs, out-of-template auditing (`Stage 16.5`) exposed lexical overfitting (`45.83%`). **Stage 17.3** resolves this via a zero-leakage hybrid: `IWS-01` enforces exact numeric consistency (`number_change_only`), while `AdversarialPairAdapter` (`23,153` params, trained on disjoint entities/attributes with hard negatives) evaluates semantic equivalence.

### 1.5. 32-Byte Latent Protocol & Fault Isolation (Stages 16.4, 16.6, 17.4, 17.6)
To avoid redundant backbone passes (`2× L5`), `LatentMessageEncoder` compresses a single `L5` pass into an `8-float` (**32-byte**) latent vector consumed by `ValidatorOrgan` alongside two scalar flags to decide `COMPUTE / CONFLICT / ABSTAIN`. In multi-organ chains (`MEM-10 → IWS-03`), an intermediate `Validator Gate` rejects `ABSTAIN`, `CONFLICT`, malformed, or out-of-range (`|x| > 1e7`) outputs before downstream execution.

## 2. Experimental Results

### Table 1. Structured Task Performance & Latency (Stages 16.2, 17.2, 17.5)

| Benchmark / Task | Sample Size | Accuracy (Runtime vs Gen) | Runtime Latency | Backbone Gen Latency | Notes |
|---|---|---|---|---|---|
| **Stage 16.2** Arithmetic (paired) | `N = 20` | **`100.0%`** vs `0.0%` | `0.093 ms` (mean) | `54.741 ms` | **588.6×** faster than gen fallback |
| **Stage 16.2** MEM-10 (paired) | `N = 20` | **`100.0%`** vs `0.0%` | `0.750 ms` (mean) | `97.653 ms` | **130.2×** faster than gen fallback |
| **Stage 17.2** Arithmetic `10× OOD` | `N = 300` (3 seeds) | **`100.0%`** | **`0.0234 ms`** (`p99`) | — | Cold-start lazy: `1.05 ms` |
| **Stage 17.2** MEM-10 Blind | `N = 456` (3 seeds) | **`100.0%`** | **`0.3727 ms`** (`p99`) | — | Full + `SHA-256`: `121.8 ms`; Peak RSS: `324.5 MB` |
| **Stage 17.5** Open-Ended Audit | `N = 20` | `0.0%` false routing | — | `100%` determinism | Zero regression vs raw `v0.4b` |

### Table 2. Cross-Model Multifunction Transfer via Linear `Socket` (Stage 16.3)

| Functional Organ (10-neuron) | Donor `GuppyLM` | Target `MorbLM_v0.4b` (vs Random) | Target `Qwen2.5-0.5B` (vs Random) |
|---|---|---|---|
| `mem10_abstain` | `92.50%` | **`95.00%`** (`+44.17 pp`) | **`84.17%`** (`+25.00 pp`) |
| `reasoning_vs_facts` | `100.00%` | **`98.89%`** (`+54.45 pp`) | **`98.89%`** (`+50.00 pp`) |
| `negation_detect` | `100.00%` | **`100.00%`** (`+50.00 pp`) | **`96.67%`** (`+48.89 pp`) |

### Table 3. Adversarial Semantic Generalization Progression (Stages 16.5 → 16.5b → 17.3)

| Unseen Category (`N = 24`) | Expected | Stage 16.5 (Adapter 15b) | Stage 16.5b (Adversarial) | Stage 17.3 (Hybrid `IWS-01` + Adv) |
|---|---|---|---|---|
| `unseen_uk_paraphrase` | Good | `75%` | `100%` | **`100%`** |
| `english_paraphrase` | Good | `100%` | `25%` | **`25%`** *(UK backbone limit)* |
| `double_negation` | Good | `100%` | `100%` | **`100%`** |
| `subject_swap` | Bad | `0%` | `100%` | **`100%`** |
| `number_change_only` | Bad | `0%` | `50%` | **`100%`** |
| `causal_contradiction` | Bad | `0%` | `100%` | **`100%`** |
| **Overall Accuracy** | — | **`45.83%`** (Overfit) | **`79.17%`** (+33.34 pp) | **`87.50%`** (`100%` across all 5 UK categories) |

### Table 4. Compositional Reliability & Latent Protocol Bandwidth Ablation (Stages 16.4, 16.6, 17.4, 17.6)

| Configuration | Message Size | Accuracy (3 seeds) | Latency / Fault Metric |
|---|---|---|---|
| **Stage 16.4** `iWSP-only` baseline | — | `33.33%` | Blind to conflicts & missing facts |
| **Stage 16.4** 3-organ chain (2-pass) | — | **`94.44%`** | `14.079 ms` (2-pass baseline) |
| **Stage 16.6** Single-pass 32B protocol | `32 B` (`8 floats`) | **`95.56%`** | **`9.099 ms`** (**1.55×** speedup vs 2-pass) |
| **Stage 17.6** `Random 32B` control | `32 B` (noise + 2 flags) | `82.22% ± 2.55%` | Scalar-flag baseline |
| **Stage 17.6** `16B` learned | `16 B` (`4 floats`) | `82.78% ± 0.96%` | Insufficient channel capacity |
| **Stage 17.6** `32B` learned | `32 B` (`8 floats`) | **`94.44% ± 1.92%`** | **`+12.22 pp`** over Random; saturation knee |
| **Stage 17.6** `64B` / `128B` learned | `64 B` / `128 B` | `95.00%` / `95.00%` | Diminishing returns (`+0.56 pp` vs `32B`) |
| **Stage 17.4** Error Propagation (`N=100`) | — | **`100.0%`** valid | **`0.0%`** silent error propagation (3 fault types) |

## 3. Limitations

1. **Open-Ended Ceiling Unchanged:** Modular organs do not expand the general-purpose fluency or world knowledge of the frozen 10.3M `MorbLM_v0.4b_sft` backbone. In desktop deployment (`MorbLMCompanionAdapter`), open-ended queries escalate to larger local LLMs (`Qwen`/`Lapa`).
2. **Schema Dependence of `IWS-08`:** Sub-millisecond `100%` `MEM-10` accuracy relies on structured `Факти:` / `Entity.attr = value` / `Питання:` inputs rather than arbitrary unstructured prose.
3. **Cross-Lingual Gap:** `english_paraphrase` accuracy remains at `25%` in Stage 17.3, reflecting the predominantly Ukrainian training corpus and tokenizer of the 10.3M backbone.
4. **Controlled Evaluation Benchmarks:** Stage 16.4, 16.6, and 17.3 suites are controlled synthetic/semi-synthetic benchmarks; real-world multi-turn ASR (`Whisper`) noise remains for future field evaluation.
5. **Scope of the 32-Byte Protocol Gain:** Because the `Random 32B` control retains two scalar organ flags (`82.22%`), the net gain attributable to the learned 32-byte latent vector is `+12.22 pp` (`94.44%`), demonstrating channel utility on compositional validation without yet proving generality across arbitrary cognitive tasks.
