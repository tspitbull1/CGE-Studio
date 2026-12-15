# 🖥️ Звіт MEM-09 (v1.13.1): NiceGUI Audit Integrity Hardening Suite
- **Дата:** 2026-12-16T01:04:10.730453

| Тест | Результат | Деталі |
| :--- | :---: | :--- |
| UI-0: Empty DB Stays Empty Without Explicit Demo Seed | ✅ PASS | `count=0` |
| UI-1: Atomic Facts Explorer Lists Seeded Facts | ✅ PASS | `count=6` |
| UI-2: Temporal History Preserves Out-of-Order Timeline | ✅ PASS | `timeline=['0.25', '0.28', '0.30']` |
| UI-3: Conflict Inspector Surfaces Contested MorbLM.batch_size | ✅ PASS | `vals=['32', '64']` |
| UI-4: Transition Audit Logs OUT_OF_ORDER_HISTORICAL_INSERT | ❌ FAIL | `outcomes=[]` |
| UI-5: Exact Provenance Chain With claim_id (Zero Gaps) | ✅ PASS | `claim_id=clm_b460e92c9fb4, gaps=[]` |
| UI-6: Provenance Flags Missing Source/Guard Gaps | ✅ PASS | `gaps=['MISSING_RAW_SOURCE', 'NO_GUARD_AUDIT_RECORD']` |
| UI-7: Same Source Different Timestamps Keep Distinct claim_id | ✅ PASS | `c08=clm_0934d922a66a, c09=clm_1c5ee1799412` |
| UI-8: EvidenceValidator Inspector Accepts 0.30 & Blocks 0.99 | ❌ FAIL | `ok=CONTESTED_CONFLICT, bad=CONTESTED_CONFLICT` |
| UI-9: EvidenceValidator Inspector Abstains On Contested Fact | ✅ PASS | `status=CONTESTED_CONFLICT` |
