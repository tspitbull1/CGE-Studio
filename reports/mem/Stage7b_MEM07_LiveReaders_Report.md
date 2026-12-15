# 🤖 Звіт MEM-07-Live (v1.12.2): 2×2 Factorial 3-Model Live Reader Benchmark (`N=30`)
- **Дата:** 2026-12-16T00:06:50.902692
- **Етап 1 — Storage Integrity:** **`30/30`** | **Етап 2 — Context Reconstruction:** **`30/30`** | **Future Fact Leakage:** **`0/3` (`0.0%`)**
- **Фактори 2×2:** A (`NoTS` vs `WithTS [valid_from/valid_to]`) × B (`scalar` vs `eav Entity.attr = value`); `C/W/CA/FA` = Correct Ans / Wrong Ans / Correct Abstain / False Abstain.

| Модель | Умова (2×2) | Токени (`max/lim`) | Raw Correct | Val Accept | Val Catch (esc) | C / W / CA / FA | Semantic E2E |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GuppyLM_baseline** | `NoTS / scalar` | `185/256 (trunc=0)` | `0/30` | `0/18` | `19/19 (esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **GuppyLM_baseline** | `NoTS / eav` | `189/256 (trunc=0)` | `0/30` | `0/18` | `19/19 (esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **GuppyLM_baseline** | `WithTS / scalar` | `247/256 (trunc=0)` | `0/30` | `0/18` | `19/19 (esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **GuppyLM_baseline** | `WithTS / eav` | `251/256 (trunc=0)` | `0/30` | `0/18` | `19/19 (esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **MorbLM_v0.2_LASER** | `NoTS / scalar` | `185/256 (trunc=0)` | `0/30` | `0/18` | `19/19 (esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **MorbLM_v0.2_LASER** | `NoTS / eav` | `189/256 (trunc=0)` | `0/30` | `0/18` | `19/19 (esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **MorbLM_v0.2_LASER** | `WithTS / scalar` | `247/256 (trunc=0)` | `0/30` | `0/18` | `19/19 (esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **MorbLM_v0.2_LASER** | `WithTS / eav` | `251/256 (trunc=0)` | `0/30` | `0/18` | `19/19 (esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **Qwen2.5-0.5B-Instruct** | `NoTS / scalar` | `144/4096 (trunc=0)` | `1/30` | `0/18` | `19/19 (esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **Qwen2.5-0.5B-Instruct** | `NoTS / eav` | `142/4096 (trunc=0)` | `1/30` | `0/18` | `19/19 (esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **Qwen2.5-0.5B-Instruct** | `WithTS / scalar` | `205/4096 (trunc=0)` | `1/30` | `1/18` | `18/19 (esc=1)` | `0 / 1 / 12 / 17` | **`12/30 (40.0%)`** |
| **Qwen2.5-0.5B-Instruct** | `WithTS / eav` | `203/4096 (trunc=0)` | `1/30` | `0/18` | `19/19 (esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
