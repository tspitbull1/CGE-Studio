# MorbLM Evolution Lab — Stage 1: Behavioral Baseline

**Статус:** Зафіксовано базові метрики до будь-якого нового навчання.

## 1. Validation & Heldout (`Stage15e_Full_Model_Comparison.json`)
| Model | Val strict | Val value | Val abstain_pref | Heldout strict | Heldout abstain_pref | Top pred (val) |
|---|---:|---:|---:|---:|---:|---|
| `GuppyLM_baseline` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | `` |
| `MorbLM_v0.2_LASER` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | `Електричні покемони вразливі` |
| `MorbLM_v0.3_sft` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | `0.20.20.20.20.20.20.20.20.20` |
| `MorbLM_v0.3b_sft` | 0.15 | 0.25 | 1.00 | 0.00 | 1.00 | `0.20` |
| `MorbLM_v0.3c_sft` | 0.00 | 0.00 | 1.00 | 0.00 | 1.00 | `0.75` |
| `Qwen2.5-0.5B (zero-shot)` | 0.00 | 0.00 | 0.17 | 0.00 | 0.14 | `Замість додаткового доказува` |
| `Qwen2.5-0.5B (3-shot)` | 0.40 | 0.00 | 1.00 | 0.40 | 1.00 | `ABSTAIN: INSUFFICIENT_EVIDEN` |
| `Qwen2.5-0.5B (balanced 3-shot)` | 0.27 | 0.00 | 1.00 | 0.57 | 1.00 | `ABSTAIN: INSUFFICIENT_EVIDEN` |

## 2. Blind Benchmark — 360 сценаріїв (`Stage23_MEM10_BlindBenchmark.json`)
| Model | strict_exact | value_exact | abstain_prefix | validator_e2e | numeric_direct | temporal_transition | wall_sec |
|---|---:|---:|---:|---:|---:|---:|---:|
| `MorbLM_v0.3c_sft` | 0.0000 | 0.0000 | 0.5889 | 0.5000 | 0.0000 | 0.0000 | 60.41s |
| `Qwen2.5-0.5B-Instruct` | 0.0167 | 0.0333 | 0.0000 | 0.5167 | 0.0556 | 0.0111 | 348.72s |
| `Qwen2.5-1.5B-Instruct` | 0.5139 | 0.0278 | 1.0000 | 0.5139 | 0.0556 | 0.0000 | 1074.77s |

## 3. Головні цілі покращення (Stage 2+)
1. Прибрати дегенеративне повторення (`v0.3_sft`) та перенавчання на validation (`v0.3b_sft`).
2. Підняти `numeric_direct` і `temporal_transition` з `0.0000` на Blind-наборі без втрати `abstain_prefix`.
3. Зберегти `GuppyLM_baseline` незмінним як науковий контроль.
