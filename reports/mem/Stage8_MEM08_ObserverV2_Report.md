# 🗣️ Звіт MEM-08a / MEM-08b (v1.11.1): Hardened Quote Guard & Blind OOD NL Evaluation
- **Дата:** 2026-12-15T23:23:19.778166
- **Вибірки LLM (`seed=42`, без fallback цитати):** In-Dist `['F_7', 'F_1', 'U_7', 'U_5', 'U_4', 'F_8', 'F_6', 'F_5', 'C_1', 'N_6', 'F_0', 'F_2']` | OOD `['OOD_PRO_3', 'OOD_PRO_4', 'OOD_MOD_1', 'OOD_MOD_4', 'OOD_NEG_1', 'OOD_MOD_2', 'OOD_MUL_4', 'OOD_UNK_2', 'OOD_MUL_3', 'OOD_UNK_4', 'OOD_PAR_2', 'OOD_PRO_1']`

## 1. MEM-08a: In-Distribution (`N=40`, перевірка цитати по конкретному `source_id`)
| Екстрактор | Вибірка | Precision / Recall | Epistemic Acc | Per-Source Quote | Update Trans. | Fabricated (ціль 0%) | Conflict/Uncert. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Observer v2 (Deterministic NL, In-Dist)** | `N=40` | `100.0% / 100.0%` | `100.0%` | `100.0%` | `100.0%` | `0.0%` | `100.0%` |
| **Observer v2-LLM (Qwen2.5-0.5B, Strict No-Fallback, seed=42)** | `N=12` | `100.0% / 18.2%` | `20.0%` | `100.0%` | `0.0%` | `0.0%` | `0.0%` |

## 2. MEM-08b: Blind OOD (`N=24`: negation, pronoun, paraphrase, unknown_attr, modality, multi_fact)
| Екстрактор | Вибірка | Precision / Recall | Per-Source Quote | Відхилено Guard | Розбивка по категоріях |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Observer v2 (Deterministic NL, Blind OOD)** | `N=24` | `100.0% / 73.7%` | `100.0%` | `0` | `negation:4/4, pronoun:4/4, paraphrase:4/4, unknown_attr:0/4, modality:4/4, multi_fact:3/4` |
| **Observer v2-LLM (Qwen2.5-0.5B, Strict OOD, seed=42)** | `N=12` | `0.0% / 0.0%` | `100.0%` | `10` | `pronoun:0/3, modality:0/3, negation:1/1, multi_fact:0/2, unknown_attr:0/2, paraphrase:1/1` |

- **Пропущені OOD-кейси (Rule):** `['OOD_UNK_1', 'OOD_UNK_2', 'OOD_UNK_3', 'OOD_UNK_4', 'OOD_MUL_3']`
- **Пропущені OOD-кейси (Qwen):** `['OOD_PRO_3', 'OOD_PRO_4', 'OOD_MOD_1', 'OOD_MOD_4', 'OOD_MOD_2', 'OOD_MUL_4', 'OOD_UNK_2', 'OOD_MUL_3', 'OOD_UNK_4', 'OOD_PRO_1']`
