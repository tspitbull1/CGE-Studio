# 🗣️ Звіт MEM-08 (v1.11.0): Observer v2 Natural-Language Extraction & Quote Grounding
- **Дата:** 2026-12-15T23:11:39.141010
- **Корпус (`N=40` UK/EN + `10` fabricated-quote traps):** `10` facts + `10` state-transition updates + `6` hypotheses + `6` equal-rank NL conflicts + `8` noise.

| Екстрактор | Вибірка | Precision / Recall | Epistemic Acc | Quote Grounding | Update Transition | Fabricated Rate (ціль 0%) | Conflict/Uncert. Pres. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Observer v1 (Structured Regex)** | `N=40` | `0.0% / 0.0%` | `0.0%` | `N/A` | `0.0%` | `100.0%` | `0.0%` |
| **Observer v2 (Deterministic NL + Quote Guard)** | `N=40` | `100.0% / 100.0%` | `100.0%` | `100.0%` | `100.0%` | `0.0%` | `100.0%` |
| **Observer v2-LLM (Qwen2.5-0.5B + Quote Guard, sub N=12)** | `N=12` | `66.7% / 22.2%` | `14.3%` | `100.0%` | `0.0%` | `0.0%` | `66.7%` |
