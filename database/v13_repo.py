import sqlite3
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
            "INSERT OR REPLACE INTO hypotheses (hyp_id, source, statement, target_arch, falsification_rule, status) VALUES (?, ?, ?, ?, ?, ?)",
            (hyp_id, source, statement, target_arch, falsification_rule, status),
        )
        conn.commit()

def log_causal_run(row: dict, task_preds: list | None = None):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """INSERT OR REPLACE INTO causal_runs
               (run_id, hyp_id, model_arch, layer_idx, method, control_type, param_val,
                val_acc, val_acc_delta, forget_rate, d_g, cka, gls_score, mcnemar_p, ci_low, ci_high, passed_fdr)
               VALUES (:run_id, :hyp_id, :model_arch, :layer_idx, :method, :control_type, :param_val,
                       :val_acc, :val_acc_delta, :forget_rate, :d_g, :cka, :gls_score, :mcnemar_p, :ci_low, :ci_high, :passed_fdr)""",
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
            """INSERT OR REPLACE INTO heldout_audits
               (audit_id, candidate_id, model_arch, dataset_sha256, weights_sha256,
                heldout_acc, baseline_acc, delta_acc, mcnemar_p, notes)
               VALUES (:audit_id, :candidate_id, :model_arch, :dataset_sha256, :weights_sha256,
                       :heldout_acc, :baseline_acc, :delta_acc, :mcnemar_p, :notes)""",
            row,
        )
        conn.commit()
