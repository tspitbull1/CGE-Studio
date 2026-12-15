# 🛡️ Звіт MEM-08 Guard & State-Transition Stress Suite (`v1.11.2`)
- **Дата:** 2026-12-15T23:31:15.231394

| Стрес-тест | Результат | Деталі |
| :--- | :---: | :--- |
| G-1: Missing/Empty Quote Rejected | ✅ PASS | `stored=0, rej=1` |
| G-2: Cross-Source Quote Spoofing Rejected | ✅ PASS | `stored=0, rej=1` |
| G-3: UK Negation Produces Zero Facts | ✅ PASS | `stored=0` |
| G-4: EN 'was not changed' Produces Zero Facts | ✅ PASS | `stored=0` |
| T-1: Valid State Transition (0.25 -> 0.30) | ✅ PASS | `old=0.25, new=0.30` |
| T-2: Mismatched previous_value -> Conflict | ✅ PASS | `outcome=STATE_MISMATCH_CONFLICT` |
| T-3: Idempotent Repeat Update -> Noop | ✅ PASS | `outcome=IDEMPOTENT_NOOP` |
| T-4: Concurrent Divergent Updates -> Contested | ✅ PASS | `status=CONTESTED_CONFLICT` |
| T-5: Hypothesis Update Does Not Overwrite Fact | ✅ PASS | `active=0.25` |
| T-6: Update Missing Prior Seeds History | ✅ PASS | `outcome=SEEDED_PRIOR_AND_UPDATED` |
| G-5: Semantic Value Mismatch Rejected (0.80 vs quote 0.30) | ✅ PASS | `reason=VALUE_NOT_ENTAILED_IN_QUOTE` |
| G-6: Swapped Transition Order Rejected | ✅ PASS | `reason=TRANSITION_ORDER_MISMATCH` |
| G-7: Spoofed Entity Not In Source Rejected | ✅ PASS | `reason=ENTITY_NOT_IN_SOURCE` |
| T-7: Out-of-Order Update Preserves Timeline (0.25->0.28->0.30) | ✅ PASS | `10:30=0.25, 11:30=0.28, curr=0.30` |
