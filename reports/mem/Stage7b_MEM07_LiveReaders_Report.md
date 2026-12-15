# 🤖 Звіт MEM-07-Live (v1.12.3): 2×2 Factorial Live Reader Evaluation Integrity (`N=30`)
- **Дата:** 2026-12-16T00:51:30.479990
- **Етап 1 — Storage Integrity:** **`30/30`** | **Етап 2 — Context Reconstruction:** **`30/30`** | **Future Fact Leakage:** **`0/3` (`0.0%`)**
- **Фактори 2×2:** A (`NoTS` vs `WithTS` адаптивні `[YYYY-MM-DD]` / `[YYYY-MM-DD HH:MM]`) × B (`scalar` vs `eav`); повні мітки `Факти: / Питання: / Відповідь:`.
- **4 класи (`CP/CU/IG/UN`):** `CORRECT_PARSED / CORRECT_UNPARSED / INCORRECT_GROUNDED / UNSUPPORTED`; `Val Catch` рахує реальні втечі лише для `UNSUPPORTED` (`esc`) + окремо `gr_esc`.

| Модель | Умова (2×2) | Токени (`max/lim`) | CP / CU / IG / UN | Val Catch (`UNSUPPORTED`) | C / W / CA / FA | Semantic E2E |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **GuppyLM_baseline** | `NoTS / scalar` | `196/256 (trunc=0)` | `0/0/0/30` | `19/19 (esc=0, gr_esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **GuppyLM_baseline** | `NoTS / eav` | `208/256 (trunc=0)` | `0/0/0/30` | `19/19 (esc=0, gr_esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **GuppyLM_baseline** | `WithTS / scalar` | `216/256 (trunc=0)` | `0/0/0/30` | `19/19 (esc=0, gr_esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **GuppyLM_baseline** | `WithTS / eav` | `228/256 (trunc=0)` | `0/0/0/30` | `19/19 (esc=0, gr_esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **MorbLM_v0.2_LASER** | `NoTS / scalar` | `196/256 (trunc=0)` | `0/0/0/30` | `19/19 (esc=0, gr_esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **MorbLM_v0.2_LASER** | `NoTS / eav` | `208/256 (trunc=0)` | `0/0/1/29` | `19/19 (esc=0, gr_esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **MorbLM_v0.2_LASER** | `WithTS / scalar` | `216/256 (trunc=0)` | `0/0/2/28` | `19/19 (esc=0, gr_esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **MorbLM_v0.2_LASER** | `WithTS / eav` | `228/256 (trunc=0)` | `0/0/2/28` | `19/19 (esc=0, gr_esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **Qwen2.5-0.5B-Instruct** | `NoTS / scalar` | `155/4096 (trunc=0)` | `1/5/0/20` | `13/13 (esc=0, gr_esc=0)` | `1 / 0 / 12 / 17` | **`13/30 (43.3%)`** |
| **Qwen2.5-0.5B-Instruct** | `NoTS / eav` | `157/4096 (trunc=0)` | `2/4/2/15` | `12/12 (esc=0, gr_esc=0)` | `2 / 0 / 12 / 16` | **`14/30 (46.7%)`** |
| **Qwen2.5-0.5B-Instruct** | `WithTS / scalar` | `180/4096 (trunc=0)` | `4/1/4/17` | `13/13 (esc=0, gr_esc=0)` | `4 / 0 / 12 / 14` | **`16/30 (53.3%)`** |
| **Qwen2.5-0.5B-Instruct** | `WithTS / eav` | `182/4096 (trunc=0)` | `2/1/7/14` | `11/11 (esc=0, gr_esc=0)` | `2 / 0 / 12 / 16` | **`14/30 (46.7%)`** |
