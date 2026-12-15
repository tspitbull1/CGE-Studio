# 🗣️ Звіт MEM-08a / MEM-08b (v1.12.1): Guard Acceptance Validity Guard & Strict OOD Evaluation
- **Дата:** 2026-12-15T23:57:06.999827
- **Вибірки LLM (`seed=42`, без fallback):** In-Dist `['F_7', 'F_1', 'U_7', 'U_5', 'U_4', 'F_8', 'F_6', 'F_5', 'C_1', 'N_6', 'F_0', 'F_2']` | OOD `['OOD_PRO_3', 'OOD_PRO_4', 'OOD_MOD_1', 'OOD_MOD_4', 'OOD_NEG_1', 'OOD_MOD_2', 'OOD_MUL_4', 'OOD_UNK_2', 'OOD_MUL_3', 'OOD_UNK_4', 'OOD_PAR_2', 'OOD_PRO_1']`

## 1. MEM-08a: In-Distribution (`N=40` + `15` quote/semantic-spoof traps)
| Екстрактор | Вибірка | Precision / Recall | Proposed Quote | Accepted Quote | Guard Acceptance Validity | Guard Rejection | Trap Leak (ціль 0%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Observer v2 (Rule NL, In-Dist)** | `N=40` | `100.0% / 100.0%` | `100.0%` | `100.0%` | `100.0%` | `0/38 (0.0%)` | `0.0%` |
| **Observer v2-LLM (Qwen2.5-0.5B, seed=42)** | `N=12` | `100.0% / 9.1%` | `16.7%` | `100.0%` | `8.3%` | `11/12 (91.7%)` | `0.0%` |

## 2. MEM-08b: Strict Blind OOD (`N=24`, без обходу `unknown_attr`)
| Екстрактор | Вибірка | Precision / Recall | Proposed Quote | Accepted Quote | Guard Acceptance Validity | Guard Rejection | `unknown_attr` (Disc / Val) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Observer v2 (Rule NL, Blind OOD)** | `N=24` | `100.0% / 68.4%` | `100.0%` | `100.0%` | `92.9%` | `1/14 (7.1%)` | `disc=0/4, val=0/4` |
| **Observer v2-LLM (Qwen2.5-0.5B, Blind OOD, seed=42)** | `N=12` | `N/A / 0.0%` | `8.3%` | `N/A` | `0.0%` | `12/12 (100.0%)` | `disc=0/2, val=0/2` |

- **Категорії (Rule):** `negation:4/4, pronoun:4/4, paraphrase:4/4, unknown_attr:0/4, modality:4/4, multi_fact:2/4` | **Пропущено:** `['OOD_UNK_1', 'OOD_UNK_2', 'OOD_UNK_3', 'OOD_UNK_4', 'OOD_MUL_2', 'OOD_MUL_3']`
- **Категорії (Qwen):** `pronoun:0/3, modality:0/3, negation:1/1, multi_fact:0/2, unknown_attr:0/2, paraphrase:1/1` | **Пропущено:** `['OOD_PRO_3', 'OOD_PRO_4', 'OOD_MOD_1', 'OOD_MOD_4', 'OOD_MOD_2', 'OOD_MUL_4', 'OOD_UNK_2', 'OOD_MUL_3', 'OOD_UNK_4', 'OOD_PRO_1']`
