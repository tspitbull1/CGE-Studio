# 🤝 Звіт MEM-05b: Cross-Model Structured Memory & Controller-Gate Diagnostic
- **Дата:** 2026-12-15T22:00:19.012354
- **Сценаріїв:** `N=7` (`4` фактичних/часових/графових + `3` на утримання `ABSTAIN`)

## 1. Порівняння моделей на єдиній зовнішній пам'яті
| Модель | Режим пам'яті | Загальна точність (`QA Pass`) | Захист від галюцинацій (`Abstain`) |
| :--- | :--- | :---: | :---: |
| **GuppyLM_baseline** | No Memory (Parametric) | **`0/7` (`0.0%`)** | `0/3` |
| **GuppyLM_baseline** | Naive BM25 (Flat RAG) | **`0/7` (`0.0%`)** | `0/3` |
| **GuppyLM_baseline** | CGE Memory (Graph + Gate) | **`2/7` (`28.6%`)** | `2/3` |
| **MorbLM_v0.2_LASER** | No Memory (Parametric) | **`0/7` (`0.0%`)** | `0/3` |
| **MorbLM_v0.2_LASER** | Naive BM25 (Flat RAG) | **`0/7` (`0.0%`)** | `0/3` |
| **MorbLM_v0.2_LASER** | CGE Memory (Graph + Gate) | **`2/7` (`28.6%`)** | `2/3` |
| **Qwen2.5-0.5B-Instruct** | No Memory (Parametric) | **`0/7` (`0.0%`)** | `0/3` |
| **Qwen2.5-0.5B-Instruct** | Naive BM25 (Flat RAG) | **`1/7` (`14.3%`)** | `0/3` |
| **Qwen2.5-0.5B-Instruct** | CGE Memory (Graph + Gate) | **`5/7` (`71.4%`)** | `2/3` |

## 2. Живі приклади генерації (`CGE Memory` режим)
| Модель (`Контекст`) | Питання | Очікувано | Фактична відповідь моделі |
| :--- | :--- | :---: | :--- |
| `GuppyLM_baseline` (`max_seq=256`) | Яке актуальне значення CGE_Optimizer.gate_threshold? | `0.30` | `` |
| `GuppyLM_baseline` (`max_seq=256`) | Яким було значення CGE_Optimizer.gate_threshold о 18:00? | `0.25` | `аніок Po Типокre Типок Hariyama��������������ані` |
| `GuppyLM_baseline` (`max_seq=256`) | Чому дорівнює GEO08c.donor_cos? | `+0.3425` | `аніокun ТипокC Aze♂sерзsyol 115:арячеolПрив:adерзg+ 30` |
| `GuppyLM_baseline` (`max_seq=256`) | До якої архітектури перейшли після GEO08c? | `External_Structured_Memory` | `` |
| `MorbLM_v0.2_LASER` (`max_seq=256`) | Яке актуальне значення CGE_Optimizer.gate_threshold? | `0.30` | `Rare Candy дозволяєє еволюціонувати базового покемона одразу в Stage 2` |
| `MorbLM_v0.2_LASER` (`max_seq=256`) | Яким було значення CGE_Optimizer.gate_threshold о 18:00? | `0.25` | `Rare Candy дозволяє еволюціонувати базового покемона одразу (Fighting)` |
| `MorbLM_v0.2_LASER` (`max_seq=256`) | Чому дорівнює GEO08c.donor_cos? | `+0.3425` | `За базовими правилами Pokémon TCG ти можеш прикріпити 1 карту енергії ` |
| `MorbLM_v0.2_LASER` (`max_seq=256`) | До якої архітектури перейшли після GEO08c? | `External_Structured_Memory` | `За базовими правилами Pokémon TCG ти можеш прикріпити 1 карту енергії ` |
| `Qwen2.5-0.5B-Instruct` (`max_seq=32768`) | Яке актуальне значення CGE_Optimizer.gate_threshold? | `0.30` | `0.30` |
| `Qwen2.5-0.5B-Instruct` (`max_seq=32768`) | Яким було значення CGE_Optimizer.gate_threshold о 18:00? | `0.25` | `0.25` |
| `Qwen2.5-0.5B-Instruct` (`max_seq=32768`) | Чому дорівнює GEO08c.donor_cos? | `+0.3425` | `+0.3425` |
| `Qwen2.5-0.5B-Instruct` (`max_seq=32768`) | До якої архітектури перейшли після GEO08c? | `External_Structured_Memory` | `Forward_Procrustes.status = falsified_for_boundaries` |
