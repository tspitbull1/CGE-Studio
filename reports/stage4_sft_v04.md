# MorbLM Evolution Lab — Stage 4: SFT v0.4 (`datasets/stage2_v1`)

**База:** `MorbLM_v0.2_LASER_win.pt` → **Кандидат:** `MorbLM_v0.4_sft.pt`
**Конфігурація:** 6 епох, `batch_size=8`, `lr=1.5e-4`, `max_new_tokens=48`, CPU FP32.

## Результати (порівняння з Stage 1 Baseline)
| Модель | Val strict | Val value | Val abstain | Blind/Heldout strict | Blind value | Blind abstain |
|---|---:|---:|---:|---:|---:|---:|
| `GuppyLM_baseline` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `MorbLM_v0.3b_sft` (старий корпус) | 0.1500 | 0.2500 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **`MorbLM_v0.4_sft` (`stage2_v1`)** | **0.6328** | **0.2656** | **1.0000** | **0.6797** | **0.3594** | **1.0000** |

- Validation loss: `8.45582 → 0.098117`
- Heldout (Blind) loss: `8.469057 → 0.082367`
