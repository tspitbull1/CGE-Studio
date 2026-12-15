# 🌉 Звіт v1.7 / GEO-08b: Subspace vs Full-Space Cross-Model Transfer (`N=18` Frozen Near-Misses)
- **Дата:** 2026-12-15T21:36:59.537962
- **Donor (Model A):** `GuppyLM_baseline.pt` → **Target (Model B):** `MorbLM_v0.2_LASER_win.pt` (`L3/6`)
- **Навчання (`Diagnostic N=75`):** `CKA_raw = 0.0216` | `CKA_norm = 0.0213`
- **Тестова вибірка (`Validation + HeldOut`):** **`N=14`** `near-miss` конфліктів (інтервенція при `α*` цільової моделі)

| Напрямок корекції | Mean `cos(u, u_native)` | Mean `Δm` (зсув межі) | Mean `KL` | Full-Vocab `Rank(c)=1` | Generation Pass |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Native Target QP** | `+1.0000` | `+0.5886` | `0.03074` | **`14/14`** | **`14/14`** |
| **Unmapped Donor (u_donor)** | `+0.1773` | `+0.1035` | `0.00130` | **`0/14`** | **`0/14`** |
| **Subspace Procrustes (k=16)** | `-0.0324` | `-0.0211` | `0.00104` | **`0/14`** | **`0/14`** |
| **Full-Space Procrustes (D×D)** | `-0.0020` | `-0.0029` | `0.00031` | **`0/14`** | **`0/14`** |
| **Random Control** | `-0.0064` | `-0.0047` | `0.00033` | **`0/14`** | **`0/14`** |
