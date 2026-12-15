# 🛡️ Звіт MEM-Integrity v1.9.1: P0 Hardening Regression (`HYP-MEM-002`)
- **Дата:** 2026-12-15T22:45:46.158504

| Перевірка цілісності пам'яті | Результат | Деталі верифікації |
| :--- | :---: | :--- |
| P0-1: Temporal Retrieval at 11:00 (до конфлікту 15:00 -> повертає 10) | ✅ PASS | `st=OK, val=10` |
| P0-2: Temporal Retrieval at 13:00 (між 12:00 і 15:00 -> повертає 20) | ❌ FAIL | `st=INSUFFICIENT_EVIDENCE, val=None` |
| P0-3: Temporal Retrieval at 16:00 (після 15:00 -> CONTESTED_CONFLICT) | ✅ PASS | `st=CONTESTED_CONFLICT` |
| P0-4: Validator Rejects Mixed Contradiction ('0.30 — але 0.25') | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P0-5: Validator Rejects Cross-Attribute Value ('0.3425' на gate_threshold) | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P0-6: Validator Accepts Exact Grounded Claim ('0.30') | ✅ PASS | `st=OK` |
| P1-1: Registry-Controlled Equal Rank Preserves Conflict | ✅ PASS | `st=CONTESTED_CONFLICT` |
