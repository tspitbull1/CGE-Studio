import sqlite3
from pathlib import Path
from database.v13_repo import DB_PATH, init_v13_db, upsert_hypothesis

def get_all_hypotheses() -> list[dict]:
    init_v13_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT hyp_id, created_at, source, statement, target_arch, falsification_rule, status FROM hypotheses ORDER BY created_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]

def propose_next_hypothesis() -> dict:
    """Аналізує попередні експерименти в SQLite і формулює наступну перевірювану гіпотезу."""
    init_v13_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        hyps = [dict(r) for r in conn.execute("SELECT * FROM hypotheses").fetchall()]
        runs = [dict(r) for r in conn.execute("SELECT * FROM causal_runs ORDER BY created_at DESC LIMIT 30").fetchall()]

    existing_ids = {h["hyp_id"] for h in hyps}
    smol_failed = any(
        r["model_arch"] == "HuggingFaceTB/SmolLM2-135M-Instruct" and r["control_type"] == "target" and r["val_acc_delta"] < 0
        for r in runs
    )

    if "HYP-V13-002" not in existing_ids and smol_failed:
        h = {
            "hyp_id": "HYP-V13-002",
            "source": "HypothesisAgent (Deterministic)",
            "statement": "Від'ємне ортогональне обертання працює лише як умовний коректор після LASER-стиснення або в середніх шарах (L=15/30 у SmolLM2), а не на каліброваному вихідному шарі перед lm_head.",
            "target_arch": "HuggingFaceTB/SmolLM2-135M-Instruct",
            "falsification_rule": "Якщо на середньому шарі (layer=15) або після LASER цільове обертання (-θ) не перевищує baseline та 5 випадкових обертань — гіпотеза спростовується.",
            "status": "Нова",
        }
    else:
        next_num = len(existing_ids) + 1
        h = {
            "hyp_id": f"HYP-V13-{next_num:03d}",
            "source": "HypothesisAgent (Deterministic)",
            "statement": "Пошаровий пошук мінімального втручання (Minimal Perturbation Search) виявляє рівно 1–2 критичні шари з максимальним GLS.",
            "target_arch": "GuppyLM/MorbLM",
            "falsification_rule": "Якщо GLS розподілений рівномірно по всіх шарах без вираженого піку — гіпотеза спростовується.",
            "status": "Нова",
        }

    upsert_hypothesis(h["hyp_id"], h["source"], h["statement"], h["target_arch"], h["falsification_rule"], h["status"])
    return h
