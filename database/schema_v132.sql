PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS error_fingerprints (
    fp_id TEXT PRIMARY KEY,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    model_arch TEXT,
    layer_idx INTEGER,
    task_id TEXT,
    error_category TEXT,
    div_pos INTEGER,
    logit_margin REAL,
    correct_token_rank INTEGER,
    correct_token_prob REAL,
    sequence_logprob REAL,
    activation_norm REAL,
    cosine_to_mean REAL,
    local_density REAL
);

CREATE TABLE IF NOT EXISTS activation_snapshots (
    snap_id TEXT PRIMARY KEY,
    model_arch TEXT,
    layer_idx INTEGER,
    task_id TEXT,
    is_correct INTEGER,
    div_pos INTEGER,
    norm_val REAL,
    cos_to_mean REAL
);

CREATE TABLE IF NOT EXISTS error_clusters (
    cluster_run_id TEXT PRIMARY KEY,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    model_arch TEXT,
    layer_idx INTEGER,
    n_errors INTEGER,
    k_clusters INTEGER,
    err_silhouette REAL,
    ctrl_silhouette REAL,
    stability_ari REAL,
    scenario TEXT
);

CREATE TABLE IF NOT EXISTS local_interventions (
    int_id TEXT PRIMARY KEY,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    model_arch TEXT,
    layer_idx INTEGER,
    cluster_id INTEGER,
    control_type TEXT,
    alpha REAL,
    kl_mean REAL,
    kl_p90 REAL,
    kl_max REAL,
    target_fixed INTEGER,
    other_err_fixed INTEGER,
    correct_degraded INTEGER,
    lcr_score REAL
);

CREATE TABLE IF NOT EXISTS causal_comparisons (
    comp_id TEXT PRIMARY KEY,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    model_arch TEXT,
    layer_idx INTEGER,
    local_lcr REAL,
    random_lcr REAL,
    verdict TEXT
);
