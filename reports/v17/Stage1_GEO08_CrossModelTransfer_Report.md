# 🌉 Звіт v1.7 / GEO-08: Cross-Model Geometric Transfer (`Plato's Key` + `CGE`)
- **Дата:** 2026-12-15T21:35:08.997136
- **Donor (Model A):** `GuppyLM_baseline.pt` → **Target (Model B):** `MorbLM_v0.2_LASER_win.pt` (`L3/6`)
- **Навчання Procrustes:** `Diagnostic N=75` (повний простір активацій) | **Train CKA:** `0.0216`
- **Тестові `near-miss` (`Validation + HeldOut`):** `N=1` (інтервенція при `α*` цільової моделі)

| Напрямок корекції | Mean `cos(u, u_native)` | Mean `Δm` (зсув межі) | Mean `KL` | Full-Vocab `Rank(c)=1` | Generation Pass |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Native Target QP** | `+1.0000` | `+0.7609` | `0.06035` | **`1/1`** | **`1/1`** |
| **Plato's Key (R @ u_donor)** | `-0.0461` | `-0.0311` | `0.00026` | **`0/1`** | **`0/1`** |
| **Unmapped Donor (u_donor)** | `+0.2918` | `+0.2222` | `0.00502` | **`0/1`** | **`0/1`** |
| **Random Control** | `-0.0051` | `-0.0038` | `0.00036` | **`0/1`** | **`0/1`** |
