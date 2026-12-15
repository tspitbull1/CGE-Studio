# 🧪 Звіт MEM-06A / MEM-06B (v1.9.1): Controller Abstention vs Post-Generation Validation
- **Дата:** 2026-12-15T22:43:52.648617
- **MEM-06A (`Direct Structured Lookup`):** **`6/7`** | **Pre-Gen Controller Abstain:** **`3/3`** | **Post-Gen EvidenceValidator Catch Rate:** **`3/3`**

| Модель-читач | Ліміт токенів (`до обрізання`) | Підсумок із контролером + `QuerySpec` Validator | Pre-Gen `Abstain` |
| :--- | :---: | :---: | :---: |
| **GuppyLM_baseline** | `max_ctx=128` (`raw_tok_max=219`) | **`3/7`** | `3/3` |
| **MorbLM_v0.2_LASER** | `max_ctx=128` (`raw_tok_max=219`) | **`3/7`** | `3/3` |
| **Qwen2.5-0.5B (capped 128)** | `limit=128` (`raw_tok_max=160`) | **`4/7`** | `3/3` |
| **Qwen2.5-0.5B (untruncated)** | `limit=4096` (`raw_tok_max=160`) | **`4/7`** | `3/3` |
