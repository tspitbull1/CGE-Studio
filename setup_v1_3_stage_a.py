from pathlib import Path

BASE_DIR = Path.home() / "CGE-Studio"
(BASE_DIR / "causal").mkdir(parents=True, exist_ok=True)
(BASE_DIR / "causal/__init__.py").touch()
(BASE_DIR / "scripts").mkdir(parents=True, exist_ok=True)

# 1. database/schema_v13.sql
(BASE_DIR / "database/schema_v13.sql").write_text("""PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS hypotheses (
    hyp_id TEXT PRIMARY KEY,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    source TEXT,
    statement TEXT NOT NULL,
    target_arch TEXT,
    falsification_rule TEXT,
    status TEXT CHECK(status IN (
        'Нова', 'В роботі', 'Підтверджена локально',
        'Кандидат на універсальність', 'Універсально підтверджена',
        'Спростована', 'Невизначена'
    )) DEFAULT 'Нова'
);

CREATE TABLE IF NOT EXISTS causal_runs (
    run_id TEXT PRIMARY KEY,
    hyp_id TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    model_arch TEXT,
    layer_idx INTEGER,
    method TEXT,
    control_type TEXT,
    param_val REAL,
    val_acc REAL,
    val_acc_delta REAL,
    forget_rate REAL,
    d_g REAL,
    cka REAL,
    gls_score REAL,
    mcnemar_p REAL,
    ci_low REAL,
    ci_high REAL,
    passed_fdr INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS task_predictions (
    run_id TEXT,
    task_id TEXT,
    split TEXT,
    correct INTEGER,
    PRIMARY KEY (run_id, task_id)
);

CREATE TABLE IF NOT EXISTS heldout_audits (
    audit_id TEXT PRIMARY KEY,
    unlocked_at TEXT DEFAULT CURRENT_TIMESTAMP,
    candidate_id TEXT,
    model_arch TEXT,
    dataset_sha256 TEXT,
    weights_sha256 TEXT,
    heldout_acc REAL,
    baseline_acc REAL,
    delta_acc REAL,
    mcnemar_p REAL,
    notes TEXT
);
""", encoding="utf-8")

# 2. database/v13_repo.py
(BASE_DIR / "database/v13_repo.py").write_text("""import sqlite3
from pathlib import Path

DB_PATH = Path.home() / "CGE_DATA" / "cge_studio.db"
SCHEMA_V13 = Path.home() / "CGE-Studio" / "database" / "schema_v13.sql"

def init_v13_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.executescript(SCHEMA_V13.read_text(encoding="utf-8"))
        conn.commit()

def upsert_hypothesis(hyp_id: str, source: str, statement: str, target_arch: str, falsification_rule: str, status: str = "Нова"):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            \"\"\"INSERT OR REPLACE INTO hypotheses (hyp_id, source, statement, target_arch, falsification_rule, status)
               VALUES (?, ?, ?, ?, ?, ?)\"\"\",
            (hyp_id, source, statement, target_arch, falsification_rule, status),
        )
        conn.commit()

def log_causal_run(row: dict, task_preds: list[tuple[str, str, int]] | None = None):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            \"\"\"INSERT OR REPLACE INTO causal_runs
               (run_id, hyp_id, model_arch, layer_idx, method, control_type, param_val,
                val_acc, val_acc_delta, forget_rate, d_g, cka, gls_score, mcnemar_p, ci_low, ci_high, passed_fdr)
               VALUES (:run_id, :hyp_id, :model_arch, :layer_idx, :method, :control_type, :param_val,
                       :val_acc, :val_acc_delta, :forget_rate, :d_g, :cka, :gls_score, :mcnemar_p, :ci_low, :ci_high, :passed_fdr)\"\"\",
            row,
        )
        if task_preds:
            conn.executemany(
                "INSERT OR REPLACE INTO task_predictions (run_id, task_id, split, correct) VALUES (?, ?, ?, ?)",
                [(row["run_id"], tid, sp, int(c)) for tid, sp, c in task_preds],
            )
        conn.commit()

def log_heldout_audit(row: dict):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            \"\"\"INSERT OR REPLACE INTO heldout_audits
               (audit_id, candidate_id, model_arch, dataset_sha256, weights_sha256,
                heldout_acc, baseline_acc, delta_acc, mcnemar_p, notes)
               VALUES (:audit_id, :candidate_id, :model_arch, :dataset_sha256, :weights_sha256,
                       :heldout_acc, :baseline_acc, :delta_acc, :mcnemar_p, :notes)\"\"\",
            row,
        )
        conn.commit()
""", encoding="utf-8")

# 3. causal/metrics.py (Нова формула GLS та D_g)
(BASE_DIR / "causal/metrics.py").write_text("""import numpy as np

def compute_geometric_distance(acts_base: np.ndarray, acts_mod: np.ndarray, weight_delta_norm: float = 0.0) -> float:
    \"\"\"D_g: нормалізована величина геометричного втручання (активації + ваги).\"\"\"
    diff = np.linalg.norm(acts_mod - acts_base, axis=1)
    base_n = np.linalg.norm(acts_base, axis=1) + 1e-8
    act_shift = float(np.mean(diff / base_n))
    return round(act_shift + float(weight_delta_norm), 6)

def compute_gls(delta_acc_val: float, forget_rate: float, d_g: float, lam: float = 2.0, eps: float = 0.01) -> float:
    \"\"\"
    GLS = (ΔAcc_val - λ * F) / (ε + D_g)
    delta_acc_val та forget_rate у частках [0..1] (наприклад, +0.025 для +2.5 п.п.).
    \"\"\"
    return round(float((delta_acc_val - lam * forget_rate) / (eps + max(d_g, 0.0))), 4)
""", encoding="utf-8")

# 4. causal/stats.py (McNemar test, Bootstrap CI, Holm-Bonferroni)
(BASE_DIR / "causal/stats.py").write_text("""import math
import numpy as np

def mcnemar_exact_p(base_correct: list[int], mod_correct: list[int]) -> tuple[float, int, int]:
    \"\"\"Точний двосторонній біноміальний тест МакНемара. Повертає (p_value, fixed, forgotten).\"\"\"
    b = sum(1 for x, y in zip(base_correct, mod_correct) if x == 0 and y == 1)  # fixed
    c = sum(1 for x, y in zip(base_correct, mod_correct) if x == 1 and y == 0)  # forgotten
    n = b + c
    if n == 0:
        return 1.0, b, c
    k = min(b, c)
    # P(X <= k) для Binomial(n, 0.5)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    p = min(1.0, 2.0 * tail)
    return round(float(p), 5), b, c

def bootstrap_delta_ci(base_correct: list[int], mod_correct: list[int], n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    \"\"\"95% довірчий інтервал для ΔAcc (у відсоткових пунктах).\"\"\"
    rng = np.random.default_rng(seed)
    a = np.array(base_correct, dtype=np.float32)
    b = np.array(mod_correct, dtype=np.float32)
    n = len(a)
    if n == 0:
        return 0.0, 0.0
    idx = rng.integers(0, n, size=(n_boot, n))
    deltas = (b[idx].mean(axis=1) - a[idx].mean(axis=1)) * 100.0
    return round(float(np.percentile(deltas, 2.5)), 2), round(float(np.percentile(deltas, 97.5)), 2)

def holm_bonferroni(p_values: list[float], alpha: float = 0.05) -> list[bool]:
    \"\"\"Контроль множинних порівнянь (Holm-Bonferroni).\"\"\"
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    passed = [False] * m
    for rank, idx in enumerate(order):
        thresh = alpha / (m - rank)
        if p_values[idx] <= thresh:
            passed[idx] = True
        else:
            break
    return passed
""", encoding="utf-8")

# 5. causal/vault.py (Ізольований HeldOutVault)
(BASE_DIR / "causal/vault.py").write_text("""import json
import os
import stat
from pathlib import Path
from core.model_registry import sha256_file

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"
VAULT_DIR = DATA_DIR / "vault"
VAULT_FILE = VAULT_DIR / "held_out_locked.jsonl"
VAULT_META = VAULT_DIR / "vault_manifest.json"

def seal_heldout_vault() -> dict:
    \"\"\"Відокремлює held_out в ізольований файл лише для читання (0400) з фіксацією SHA-256.\"\"\"
    VAULT_DIR.mkdir(parents=True, exist_ok=True)
    if VAULT_FILE.exists():
        os.chmod(VAULT_FILE, stat.S_IRUSR | stat.S_IWUSR)

    items = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    held = [it for it in items if it.get("split") == "held_out"]
    VAULT_FILE.write_text("\\n".join(json.dumps(x, ensure_ascii=False) for x in held) + "\\n", encoding="utf-8")
    digest = sha256_file(VAULT_FILE)
    os.chmod(VAULT_FILE, stat.S_IRUSR)  # 0400 read-only

    meta = {"file": str(VAULT_FILE), "count": len(held), "sha256": digest, "mode": "0400_readonly"}
    VAULT_META.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta
""", encoding="utf-8")

# 6. causal/counterfactual.py (4-сторонній контрфактичний контроль)
(BASE_DIR / "causal/counterfactual.py").write_text("""import torch

def make_orthogonal_rotation_hook(direction: torch.Tensor, theta_val: float):
    \"\"\"Ортогональне 2D-обертання відносно заданого одиничного напрямку зі збереженням норми.\"\"\"
    if abs(theta_val) < 1e-6:
        return None
    u = direction / (direction.norm() + 1e-8)
    theta = torch.tensor(theta_val, dtype=torch.float32)
    c, s = torch.cos(theta), torch.sin(theta)

    def _hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        proj_scalar = (h @ u).unsqueeze(-1)
        proj = proj_scalar * u
        orth = h - proj
        orth_norm = orth.norm(dim=-1, keepdim=True)
        orth_dir = orth / (orth_norm + 1e-6)
        mask = (proj_scalar > 0).float()
        h_rot = proj_scalar * (c * u - s * orth_dir) + orth_norm * (s * u + c * orth_dir)
        h2 = mask * h_rot + (1.0 - mask) * h
        return (h2,) + out[1:] if isinstance(out, tuple) else h2
    return _hook

def sample_random_directions(dim: int, k: int = 5, base_seed: int = 100) -> list[torch.Tensor]:
    dirs = []
    for i in range(k):
        g = torch.Generator().manual_seed(base_seed + i)
        v = torch.randn(dim, generator=g)
        dirs.append(v / (v.norm() + 1e-8))
    return dirs
""", encoding="utf-8")

# 7. scripts/run_stage_a_verify.py — Верифікація Етапу A на GuppyLM / MorbLM v0.2 / v0.3
(BASE_DIR / "scripts/run_stage_a_verify.py").write_text("""import json
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark.evaluator import _score_item
from causal.counterfactual import make_orthogonal_rotation_hook, sample_random_directions
from causal.metrics import compute_geometric_distance, compute_gls
from causal.stats import bootstrap_delta_ci, holm_bonferroni, mcnemar_exact_p
from causal.vault import seal_heldout_vault
from database.v13_repo import init_v13_db, log_causal_run, upsert_hypothesis
from donors.alignment import _linear_cka
from models.guppy.loader import generate_reply, load_guppy
from research.geometric_intelligence import capture_all_blocks

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"
MORB_V2 = DATA_DIR / "validated_models" / "MorbLM_v0.2_LASER_win.pt"
if not MORB_V2.exists():
    MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"

def eval_items(model, config, tokenizer, items: list[dict], hook_fn=None) -> tuple[float, list[int], list[tuple[str, str, int]]]:
    hd = model.blocks[-1].register_forward_hook(hook_fn) if hook_fn is not None else None
    correct_flags = []
    preds = []
    try:
        for it in items:
            rep = generate_reply(model, config, tokenizer, it["prompt"], max_new_tokens=36)["text"]
            ok = int(_score_item(rep, it["expected"], it.get("eval_method", "contains_keyword")))
            correct_flags.append(ok)
            preds.append((it["id"], it["split"], ok))
    finally:
        if hd is not None:
            hd.remove()
    acc = round((sum(correct_flags) / len(items)) * 100, 2) if items else 0.0
    return acc, correct_flags, preds

def main():
    init_v13_db()
    vault_meta = seal_heldout_vault()
    print(f"🔒 HeldOutVault запечатано: {vault_meta['count']} завдань | SHA-256: {vault_meta['sha256'][:16]}... | {vault_meta['mode']}")

    hyp_id = "HYP-V13-001"
    upsert_hypothesis(
        hyp_id=hyp_id,
        source="StageA_Verification",
        statement="Від'ємне ортогональне обертання (-0.04 / -0.08) у block_5 MorbLM v0.2 дає вищий приріст точності, ніж протилежне (+θ) та 5 випадкових ортогональних обертань того ж масштабу.",
        target_arch="GuppyLM/MorbLM",
        falsification_rule="Якщо випадкові обертання або протилежний кут дають >= точності цільового напрямку, гіпотеза спростовується.",
        status="В роботі",
    )

    items = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    diag_prompts = [it["prompt"] for it in items if it.get("split") == "diagnostic"][:24]
    val_items = [it for it in items if it.get("split") == "validation"]  # усі 60 validation

    model, cfg, tok, _ = load_guppy(MORB_V2)
    last_idx = len(model.blocks) - 1
    acts_base = capture_all_blocks(model, cfg, tok, diag_prompts)[last_idx]
    mean_dir = torch.tensor(acts_base.mean(axis=0), dtype=torch.float32)
    mean_dir = mean_dir / (mean_dir.norm() + 1e-8)

    print(f"📊 Базова оцінка MorbLM v0.2 на всіх {len(val_items)} validation завданнях...")
    base_acc, base_flags, base_preds = eval_items(model, cfg, tok, val_items, None)
    base_ok_count = max(sum(base_flags), 1)
    print(f"  ✓ Baseline (v0.2, θ=0.00): {base_acc}% ({sum(base_flags)}/{len(val_items)})")

    rand_dirs = sample_random_directions(cfg.d_model, k=5, base_seed=100)
    tests = [
        ("target_-0.04", "target", mean_dir, -0.04),
        ("target_-0.08", "target", mean_dir, -0.08),
        ("opposite_+0.04", "opposite", mean_dir, +0.04),
        ("opposite_+0.08", "opposite", mean_dir, +0.08),
    ] + [(f"random_{i+1}_0.08", "random", rd, -0.08) for i, rd in enumerate(rand_dirs)]

    rows = []
    p_vals = []
    for name, ctype, direction, theta in tests:
        hk = make_orthogonal_rotation_hook(direction, theta)
        acc, flags, preds = eval_items(model, cfg, tok, val_items, hk)
        acts_mod = capture_all_blocks(model, cfg, tok, diag_prompts, [(model.blocks[-1], hk)])[last_idx]

        d_g = compute_geometric_distance(acts_base, acts_mod)
        cka = round(_linear_cka(acts_base, acts_mod), 5)
        p_val, fixed, forgotten = mcnemar_exact_p(base_flags, flags)
        ci_l, ci_h = bootstrap_delta_ci(base_flags, flags)
        delta_frac = (acc - base_acc) / 100.0
        forget_rate = forgotten / base_ok_count
        gls = compute_gls(delta_frac, forget_rate, d_g)

        row = {
            "run_id": f"RUN-STGA-{name}",
            "hyp_id": hyp_id,
            "model_arch": "MorbLM_v0.2",
            "layer_idx": last_idx,
            "method": "OrthogonalAngularSteering",
            "control_type": ctype,
            "param_val": theta,
            "val_acc": acc,
            "val_acc_delta": round(acc - base_acc, 2),
            "forget_rate": round(forget_rate, 4),
            "d_g": d_g,
            "cka": cka,
            "gls_score": gls,
            "mcnemar_p": p_val,
            "ci_low": ci_l,
            "ci_high": ci_h,
            "passed_fdr": 0,
            "_fixed": fixed,
            "_forgotten": forgotten,
            "_preds": preds,
        }
        rows.append(row)
        p_vals.append(p_val)

    fdr_flags = holm_bonferroni(p_vals, alpha=0.05)
    for r, ok_fdr in zip(rows, fdr_flags):
        r["passed_fdr"] = int(ok_fdr)
        db_row = {k: v for k, v in r.items() if not k.startswith("_")}
        log_causal_run(db_row, r["_preds"])

    # Оцінка гіпотези
    best_target = max([r for r in rows if r["control_type"] == "target"], key=lambda x: x["val_acc"])
    best_random = max([r for r in rows if r["control_type"] == "random"], key=lambda x: x["val_acc"])
    best_opp = max([r for r in rows if r["control_type"] == "opposite"], key=lambda x: x["val_acc"])

    if best_target["val_acc"] > max(best_random["val_acc"], best_opp["val_acc"], base_acc):
        verdict = "Підтверджена локально"
    elif best_target["val_acc"] <= base_acc:
        verdict = "Спростована"
    else:
        verdict = "Невизначена"

    upsert_hypothesis(hyp_id, "StageA_Verification", "Target -θ vs Opposite +θ vs 5 Random Rotations (block_5)", "GuppyLM/MorbLM", "Target > max(Random, Opposite, Base)", verdict)

    lines = [
        "# 🧪 Звіт верифікації Етапу A (CGE Studio v1.3 — Causal Core)",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Baseline (MorbLM v0.2, 60 validation):** `{base_acc}%`",
        f"- **HeldOutVault:** запечатано (`{vault_meta['count']}` завдань, `chmod 0400`, SHA-256 `{vault_meta['sha256'][:16]}...`)",
        f"- **Статус гіпотези `{hyp_id}`:** **`{verdict}`**",
        "",
        "| Варіант | Тип | Val Acc | Δ (п.п.) | Fixed/Forg | D_g | CKA | GLS | McNemar p | 95% CI |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['run_id'].replace('RUN-STGA-', '')}` | {r['control_type']} | {r['val_acc']}% | {r['val_acc_delta']:+.2f} "
            f"| +{r['_fixed']}/-{r['_forgotten']} | {r['d_g']:.4f} | {r['cka']} | **{r['gls_score']}** | {r['mcnemar_p']} | [{r['ci_low']:+.1f}, {r['ci_high']:+.1f}] |"
        )

    out_p = DATA_DIR / "knowledge_base" / "StageA_Verification_Report.md"
    out_p.write_text("\\n".join(lines) + "\\n", encoding="utf-8")
    print("\\n" + out_p.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
