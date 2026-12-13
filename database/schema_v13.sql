PRAGMA journal_mode=WAL;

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
