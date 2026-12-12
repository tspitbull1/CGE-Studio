PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS phases (
    phase_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'Очікує',
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS experiments (
    exp_id TEXT PRIMARY KEY,
    phase_id INTEGER,
    model_name TEXT NOT NULL,
    hypothesis TEXT,
    intervention TEXT,
    status TEXT NOT NULL DEFAULT 'Очікує',
    metrics_json TEXT,
    evidence_status TEXT DEFAULT 'Спостереження',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS models (
    model_id TEXT PRIMARY KEY,
    role TEXT NOT NULL,
    path TEXT NOT NULL,
    sha256 TEXT,
    params_count INTEGER,
    manifest_path TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
