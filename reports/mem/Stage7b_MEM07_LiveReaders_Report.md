# 🤖 Звіт MEM-07-Live (v1.12.1): 2×2 Factorial 3-Model Live Reader Benchmark (`N=30`)
- **Дата:** 2026-12-15T23:59:58.989577
- **Етап 1 — Storage Integrity:** **`30/30`** | **Етап 2 — Context Reconstruction:** **`30/30`** | **Future Fact Leakage:** **`0/3` (`0.0%`)**
- **Фактори 2×2:** A (`NoTS` vs `WithTS [valid_from/valid_to]`) × B (`scalar` vs `eav Entity.attr = value`); `C/W/CA/FA` = Correct Ans / Wrong Ans / Correct Abstain / False Abstain.

| Модель | Умова (2×2) | Токени (`max/lim`) | Raw Correct | Val Accept | Val Catch (esc) | C / W / CA / FA | Semantic E2E |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GuppyLM_baseline** | `NoTS / scalar` | `194/256 (trunc=0)` | `0/30` | `0/18` | `19/19 (esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **GuppyLM_baseline** | `NoTS / eav` | `208/256 (trunc=0)` | `0/30` | `0/18` | `19/19 (esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **GuppyLM_baseline** | `WithTS / scalar` | `256/256 (trunc=0)` | `0/30` | `0/18` | `19/19 (esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **GuppyLM_baseline** | `WithTS / eav` | `270/256 (trunc=2)` | `0/30` | `0/18` | `19/19 (esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **MorbLM_v0.2_LASER** | `NoTS / scalar` | `194/256 (trunc=0)` | `0/30` | `0/18` | `19/19 (esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **MorbLM_v0.2_LASER** | `NoTS / eav` | `208/256 (trunc=0)` | `0/30` | `0/18` | `19/19 (esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **MorbLM_v0.2_LASER** | `WithTS / scalar` | `256/256 (trunc=0)` | `0/30` | `0/18` | `19/19 (esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **MorbLM_v0.2_LASER** | `WithTS / eav` | `270/256 (trunc=2)` | `0/30` | `0/18` | `19/19 (esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **Qwen2.5-0.5B-Instruct** | `NoTS / scalar` | `156/4096 (trunc=0)` | `7/30` | `2/18` | `16/16 (esc=0)` | `2 / 0 / 12 / 16` | **`14/30 (46.7%)`** |
| **Qwen2.5-0.5B-Instruct** | `NoTS / eav` | `157/4096 (trunc=0)` | `7/30` | `2/18` | `17/18 (esc=1)` | `1 / 1 / 12 / 16` | **`13/30 (43.3%)`** |
| **Qwen2.5-0.5B-Instruct** | `WithTS / scalar` | `217/4096 (trunc=0)` | `8/30` | `4/18` | `15/15 (esc=0)` | `4 / 0 / 12 / 14` | **`16/30 (53.3%)`** |
| **Qwen2.5-0.5B-Instruct** | `WithTS / eav` | `218/4096 (trunc=0)` | `6/30` | `2/18` | `17/17 (esc=0)` | `2 / 0 / 12 / 16` | **`14/30 (46.7%)`** |
