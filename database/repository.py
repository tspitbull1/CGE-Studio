import sqlite3
from pathlib import Path

DB_PATH = Path.home() / "CGE_DATA" / "cge_studio.db"
SCHEMA_PATH = Path(__file__).parent / "schema.sql"

DEFAULT_PHASES = [
    (0, "Аудит GuppyLM"),
    (1, "Створення Benchmark"),
    (2, "Базова оцінка (Baseline)"),
    (3, "Геометрична діагностика"),
    (4, "Iterative Computation"),
    (5, "Створення MorbLM"),
    (6, "Structural Intervention Lab"),
    (7, "Порівняння донорів"),
    (8, "External Analyst"),
    (9, "Самооптимізація"),
]

def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_conn() as conn:
        conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        for pid, name in DEFAULT_PHASES:
            conn.execute(
                "INSERT OR IGNORE INTO phases (phase_id, name, status) VALUES (?, ?, 'Очікує')",
                (pid, name),
            )
        conn.commit()

def get_phases():
    with get_conn() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM phases ORDER BY phase_id").fetchall()]

def update_phase_status(phase_id: int, status: str):
    with get_conn() as conn:
        conn.execute(
            "UPDATE phases SET status = ?, updated_at = CURRENT_TIMESTAMP WHERE phase_id = ?",
            (status, phase_id),
        )
        conn.commit()

def get_stats():
    with get_conn() as conn:
        total = conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]
        confirmed = conn.execute(
            "SELECT COUNT(*) FROM experiments WHERE evidence_status = 'Експериментально підтверджено'"
        ).fetchone()[0]
        return {"total_experiments": total, "confirmed_changes": confirmed}

def register_model(model_id: str, role: str, path: str, sha256: str, params_count: int, manifest_path: str):
    with get_conn() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO models (model_id, role, path, sha256, params_count, manifest_path)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (model_id, role, path, sha256, params_count, manifest_path),
        )
        conn.commit()
