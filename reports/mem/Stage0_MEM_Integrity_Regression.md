# 🛡️ Звіт MEM-Integrity v1.12.3: P0 Hardening Regression (`HYP-MEM-002`)
- **Дата:** 2026-12-16T00:45:36.389914

| Перевірка цілісності пам'яті | Результат | Деталі верифікації |
| :--- | :---: | :--- |
| P0-1: Temporal Retrieval at 11:00 (до конфлікту 15:00 -> повертає 10) | ✅ PASS | `st=OK, val=10` |
| P0-2: Temporal Retrieval at 13:00 (між 12:00 і 15:00 -> повертає 20) | ✅ PASS | `st=OK, val=20` |
| P0-3: Temporal Retrieval at 16:00 (після 15:00 -> CONTESTED_CONFLICT) | ✅ PASS | `st=CONTESTED_CONFLICT` |
| P0-4: Validator Rejects Mixed Contradiction ('0.30 — але 0.25') | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P0-5: Validator Rejects Cross-Attribute Value ('0.3425' на gate_threshold) | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P0-6: Validator Accepts Exact Grounded Claim ('0.30') | ✅ PASS | `st=OK` |
| P1-1: Registry-Controlled Equal Rank Preserves Conflict | ✅ PASS | `st=CONTESTED_CONFLICT` |
| P1-2: Decimal Rejects Precision Drift ('0.3001' vs '0.30') | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P1-3: Decimal Rejects Scale Drift ('100' vs '10') | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P1-4: Scope Guard Rejects Contradictory Caveat ('128, але для іншого атрибута') | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P0-7: Immutable Registry Blocks Silent Type Change (log:10 -> manual_note) | ✅ PASS | `blocked=True` |
| P0-8: Validator Rejects Ungrounded Extra Claim ('0.30, це підтверджено') | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P1-5: Shared Origin Blocks False Resolution (rank 3 vs 2, same origin_id) | ✅ PASS | `st=CONTESTED_CONFLICT` |
| P1-6: Adversarial Right Value + Wrong Attribute ('DecTest.b = 0.30') | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P1-7: Adversarial Right Value + Wrong Entity ('OtherEnt.a = 0.30') | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P1-8: Adversarial Right Value + Wrong Date ('0.30 (2026-12-05)') | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P1-9: Adversarial Two Claims One False ('0.30; b = 999') | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P1-10: Adversarial Fact + Ungrounded Explanation | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P1-11: Adaptive Timestamps (date-only across days, HH:MM intra-day) | ✅ PASS | `day=TsTest.lr = 1e-3 [2026-12-01..2026-12-05] | hr=SameDay.v = 10 [2026-12-15 10:00]; SameDay.v = 20 [2026-12-15 11:00]` |
