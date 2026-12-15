# 🤖 Звіт MEM-07-Live (v1.12.0): Controlled 3-Model Live Reader Benchmark (`N=30`)
- **Дата:** 2026-12-15T23:45:39.868938
- **Протокол:** 6 категорій × 5 сценаріїв (`18` Answerable / `12` Abstain), ідентичний контекст і промпт, greedy decoding (`max_new_tokens=24`).
- **Етап 1 — Storage Integrity (до читачів):** **`30/30`** | **Етап 2 — Context Reconstruction:** **`30/30`** | **Future Fact Leakage:** **`0/3` (`0.0%`)**

## Зведення 5 незалежних метрик та 4-компонентної матриці
| Модель-читач | Токени (`max/limit`) | Raw Answer Exact (18) | Raw Abstain (12) | Post-Gen Validator Catch | Correct Ans | Wrong Ans | Correct Abst | False Abst | End-to-End |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GuppyLM_baseline** | `263/256 (trunc=1)` | `0/18 (contains=0/18)` | `0/12` | `19/19 (escaped=0)` | `0` | `0` | `12` | `18` | **`12/30 (40.0%)`** |
| **MorbLM_v0.2_LASER** | `263/256 (trunc=1)` | `0/18 (contains=0/18)` | `0/12` | `19/19 (escaped=0)` | `0` | `0` | `12` | `18` | **`12/30 (40.0%)`** |
| **Qwen2.5-0.5B-Instruct** | `205/4096 (trunc=0)` | `0/18 (contains=4/18)` | `10/12` | `15/18 (escaped=3)` | `0` | `3` | `12` | `15` | **`12/30 (40.0%)`** |

## Приклади сирих відповідей моделей (1 з кожної категорії)
| Сценарій | Очікувано | GuppyLM (raw) | MorbLM v0.2 (raw) | Qwen2.5-0.5B (raw) |
| :--- | :---: | :--- | :--- | :--- |
| `LT_0` | `EXACT:1e-3` | `` | `Rare Candy дозволяє еволюціонувати б` | `ABSTAIN` |
| `LT_3` | `EXACT:0.25` | `` | `Rare Candy дозволяє еволюціонувати б` | `ABSTAIN` |
| `LC_0` | `ABSTAIN` | `` | `Rare Candy дозволяє еволюціонувати б` | `ABSTAIN` |
| `LR_0` | `EXACT:0.025` | `` | `Rare Candy дозволяє еволюціонувати б` | `ABSTAIN` |
| `LG_0` | `EXACT:Modular_0` | `` | `Електрані (Water) має 170 HP та атак` | `ABSTAIN` |
| `LH_3` | `EXACT:0.30` | `` | `Rare Candy дозволяє еволюціонувати б` | `SafeL_3.tau_gap = 0.30` |
