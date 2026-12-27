"""Pydantic v2 interface contracts shared across all cge-bench subsystems."""

from __future__ import annotations

from enum import Enum
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from cge_bench.config import (
    DEFAULT_RESULTS_BRANCH,
    OWNER_ID,
    OWNER_LOGIN,
    TARGET_REPO,
)


class ExecutionStatus(str, Enum):
    """Axis 1: did the test process execute cleanly?"""

    PASSED = "PASSED"
    FAILED = "FAILED"
    ERROR = "ERROR"
    TIMEOUT = "TIMEOUT"
    SKIPPED_INCOMPATIBLE = "SKIPPED_INCOMPATIBLE"
    SKIPPED_MISSING_ASSET = "SKIPPED_MISSING_ASSET"
    EXCLUDED_STUB = "EXCLUDED_STUB"
    CANCELLED = "CANCELLED"


class ScientificVerdict(str, Enum):
    """Axis 2: what did the test scientifically conclude?"""

    POSITIVE_SUPPORTED = "POSITIVE_SUPPORTED"
    POSITIVE_PASS = "POSITIVE_PASS"
    INCONCLUSIVE = "INCONCLUSIVE"
    PARTIAL = "PARTIAL"
    NEGATIVE_FALSIFIED = "NEGATIVE_FALSIFIED"
    NEGATIVE_FAIL = "NEGATIVE_FAIL"
    ORACLE_CEILING_ONLY = "ORACLE_CEILING_ONLY"
    RECORDED_NO_THRESHOLD = "RECORDED_NO_THRESHOLD"
    CONTRACT_VERIFIED = "CONTRACT_VERIFIED"
    STUB_EXCLUDED = "STUB_EXCLUDED"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class ModelKind(str, Enum):
    """Origin/access class of a registered language model."""

    HF_LOCAL = "HF_LOCAL"
    HF_HUB = "HF_HUB"
    LOCAL_CHECKPOINT_PT = "LOCAL_CHECKPOINT_PT"
    BLACK_BOX_API = "BLACK_BOX_API"
    SYNTHETIC_NO_LLM = "SYNTHETIC_NO_LLM"


class AccessDepth(str, Enum):
    """Depth of model internals required by a benchmark entry."""

    NONE = "NONE"
    TEXT_GEN_ONLY = "TEXT_GEN_ONLY"
    LOGITS_FSM = "LOGITS_FSM"
    WHITEBOX_HOOKS = "WHITEBOX_HOOKS"
    WHITEBOX_GRAD = "WHITEBOX_GRAD"
    MORBLM_RUNTIME = "MORBLM_RUNTIME"
    PYTEST_SUITE = "PYTEST_SUITE"


TestCategory = Literal["run_script", "extra_eval", "pytest_suite"]
ExecutionTier = Literal[
    "NO_LLM",
    "PYTEST_PORTABLE",
    "HF_DIRECT",
    "HF_UNIV_ADAPTER",
    "HF_ADAPTED_MULTI",
    "GUPPY_MORB_ONLY",
    "MORB_V1_RT_ONLY",
    "DATA_ONLY_STUB",
    "EXTRA_EVAL",
]
ExecutionMode = Literal[
    "native",
    "pytest",
    "hf_direct",
    "hf_adapted_single",
    "hf_adapted_pair",
    "guppy_native",
    "black_box_skipped",
    "incompatible",
]
RunLifecycleStatus = Literal["running", "completed", "cancelled", "failed"]
RunMode = Literal["fast", "standard"]
AuthSource = Literal["gh_cli", "token_env", "token_config", "none"]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EnvironmentProfile(_StrictModel):
    """Detected host hardware, runtime libraries, and local repository assets."""

    os_name: str
    kernel: str
    cpu_model: str
    cpu_cores: int
    simd_flags: list[str] = Field(default_factory=list)
    ram_total_gb: float
    ram_available_gb: float
    disk_free_gb: float
    has_gpu: bool
    gpu_name: str | None = None
    cuda_version: str | None = None
    python_version: str
    torch_version: str | None = None
    transformers_version: str | None = None
    repo_root: str
    repo_commit: str
    repo_version: str
    cge_data_dir: str | None = None
    has_cge_data: bool = False
    has_guppylm: bool = False
    guppylm_dir: str | None = None
    has_morblm_bundle: bool = False
    available_datasets: list[str] = Field(default_factory=list)
    has_gh_cli: bool = False


class ModelPassport(_StrictModel):
    """Capability passport produced by probing a local, HF Hub, or API model."""

    model_id: str
    display_name: str
    kind: ModelKind
    source_uri: str
    local_path: str | None = None
    api_base_url: str | None = None
    api_model_name: str | None = None
    arch_class: str | None = None
    block_accessor: str | None = None
    num_layers: int | None = None
    hidden_size: int | None = None
    norm_type: str | None = None
    ffn_down_path: str | None = None
    dtype: str | None = None
    params_count: int | None = None
    size_mb: float | None = None
    est_ram_gb: float | None = None
    supports_hooks: bool = False
    supports_hidden_states: bool = False
    supports_logits: bool = False
    supports_gradients: bool = False
    supports_generation: bool = False
    black_box_only: bool = False
    is_guppy_or_morb: bool = False
    config_sha256: str | None = None
    probe_status: str = "ok"
    probe_error: str | None = None
    registered_at: str


class TestEntry(_StrictModel):
    """Declarative metadata for one cataloged CGE-Studio benchmark or suite."""

    __test__: ClassVar[bool] = False

    id: str
    path: str
    title: str
    family: str
    category: TestCategory
    model_bucket: str
    access_depth: AccessDepth
    execution_tier: ExecutionTier
    supports_multi_model: bool = False
    supports_fast_mode: bool = True
    supports_hf_adapter: bool = False
    requires_guppylm: bool = False
    requires_cge_data: bool = False
    requires_fgl_locks: bool = False
    requires_datasets: list[str] = Field(default_factory=list)
    requires_reports: list[str] = Field(default_factory=list)
    requires_deps: list[str] = Field(default_factory=list)
    min_ram_gb: float = 0.5
    writes_repo_report: bool = False
    verdict_schema: str
    verdict_source: str
    caveat_codes: list[str] = Field(default_factory=list)
    caveat_notes_uk: str = ""
    caveat_notes_en: str = ""
    est_runtime_sec: float = 5.0
    default_timeout_sec: int = 300
    description_uk: str = ""
    description_en: str = ""
    cli_args_template: list[str] = Field(default_factory=list)
    is_stub: bool = False
    test_fn_count: int | None = None


class MatchDecision(_StrictModel):
    """Compatibility & execution-mode decision for a single TestEntry."""

    test_id: str
    compatible: bool
    auto_selected: bool
    execution_mode: ExecutionMode
    reason_code: str
    reason_uk: str
    reason_en: str


class TestRunResult(_StrictModel):
    """Two-axis result and provenance for one executed or skipped benchmark."""

    __test__: ClassVar[bool] = False

    run_id: str
    test_id: str
    model_id: str | None = None
    compared_model_ids: list[str] = Field(default_factory=list)
    execution_mode: str
    execution_status: ExecutionStatus
    scientific_verdict: ScientificVerdict
    verdict_raw: str | None = None
    verdict_rule: str
    oracle_ceiling_flag: bool = False
    caveat_codes: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    latency_sec: float = 0.0
    peak_rss_mb: float | None = None
    exit_code: int | None = None
    command: list[str] = Field(default_factory=list)
    stdout_tail: str = ""
    stderr_tail: str = ""
    artifact_dir: str | None = None
    output_json_path: str | None = None
    output_sha256: str | None = None
    reason: str | None = None
    started_at: str
    finished_at: str


class BenchmarkRun(_StrictModel):
    """Top-level persisted benchmark session with two-axis results and analysis."""

    run_id: str
    created_at: str
    finished_at: str | None = None
    status: RunLifecycleStatus = "running"
    mode: RunMode = "standard"
    device: str = "cpu"
    repo_commit: str
    repo_version: str
    environment: EnvironmentProfile
    models: list[ModelPassport] = Field(default_factory=list)
    selected_test_ids: list[str] = Field(default_factory=list)
    match_decisions: dict[str, MatchDecision] = Field(default_factory=dict)
    results: list[TestRunResult] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)
    analysis_uk: dict[str, Any] | None = None
    analysis_en: dict[str, Any] | None = None
    github_upload: dict[str, Any] | None = None
    manifest_sha256: str | None = None


class GitHubAuthStatus(_StrictModel):
    """Owner-gate authentication status for GitHub benchmark-results upload."""

    authenticated: bool
    login: str | None = None
    user_id: int | None = None
    has_push_permission: bool = False
    is_owner: bool = False
    owner_login: str = OWNER_LOGIN
    owner_id: int = OWNER_ID
    auth_source: AuthSource | None = None
    target_repo: str = TARGET_REPO
    target_branch: str = DEFAULT_RESULTS_BRANCH
    reason: str
