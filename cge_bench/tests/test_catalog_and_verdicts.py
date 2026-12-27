"""Unit and read-only fixture tests for cge-bench M1 (config, schemas, catalog, matcher, verdicts)."""

from __future__ import annotations

import ast
import json
import math
from collections import Counter
from pathlib import Path

import pytest

pytest.importorskip("pydantic")

from pydantic import ValidationError

from cge_bench import (
    APP_NAME,
    DEFAULT_RESULTS_BRANCH,
    OWNER_ID,
    OWNER_LOGIN,
    TARGET_REPO,
    __version__,
)
from cge_bench.catalog import (
    CAVEAT_DESCRIPTIONS,
    PAIRWISE_ONLY_IDS,
    extract_verdict,
    load_catalog,
    match_tests,
)
from cge_bench.config import (
    DEFAULT_GITHUB_API_URL,
    discover_cge_data_dir,
    discover_guppylm_dir,
    discover_repo_root,
    ensure_xdg_dirs,
    get_cache_dir,
    get_config_dir,
    get_data_dir,
    get_github_api_url,
    get_hf_home,
    get_models_download_dir,
    get_models_registry_path,
    get_runs_dir,
    get_token_config_path,
    is_valid_repo_root,
)
from cge_bench.schemas import (
    AccessDepth,
    BenchmarkRun,
    EnvironmentProfile,
    ExecutionStatus,
    GitHubAuthStatus,
    MatchDecision,
    ModelKind,
    ModelPassport,
    ScientificVerdict,
    TestEntry,
    TestRunResult,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _make_env(**overrides) -> EnvironmentProfile:
    defaults = {
        "os_name": "Linux",
        "kernel": "6.8.0",
        "cpu_model": "x86_64 test cpu",
        "cpu_cores": 8,
        "simd_flags": ["avx2"],
        "ram_total_gb": 32.0,
        "ram_available_gb": 24.0,
        "disk_free_gb": 100.0,
        "has_gpu": False,
        "gpu_name": None,
        "cuda_version": None,
        "python_version": "3.12.16",
        "torch_version": "2.6.0+cpu",
        "transformers_version": "4.48.0",
        "repo_root": str(REPO_ROOT),
        "repo_commit": "b815253",
        "repo_version": "v1.29.2",
        "cge_data_dir": None,
        "has_cge_data": False,
        "has_guppylm": False,
        "guppylm_dir": None,
        "has_morblm_bundle": False,
        "available_datasets": [],
        "has_gh_cli": False,
    }
    defaults.update(overrides)
    return EnvironmentProfile(**defaults)


def _make_hf_model(model_id: str = "hf:qwen-0.5b", est_ram_gb: float = 2.0, **overrides) -> ModelPassport:
    defaults = {
        "model_id": model_id,
        "display_name": model_id,
        "kind": ModelKind.HF_LOCAL,
        "source_uri": "Qwen/Qwen2.5-0.5B-Instruct",
        "local_path": "/tmp/fake-model",
        "arch_class": "Qwen2ForCausalLM",
        "block_accessor": "model.layers",
        "num_layers": 24,
        "hidden_size": 896,
        "norm_type": "RMSNorm",
        "ffn_down_path": "mlp.down_proj",
        "dtype": "float32",
        "params_count": 494_000_000,
        "size_mb": 990.0,
        "est_ram_gb": est_ram_gb,
        "supports_hooks": True,
        "supports_hidden_states": True,
        "supports_logits": True,
        "supports_gradients": True,
        "supports_generation": True,
        "black_box_only": False,
        "is_guppy_or_morb": False,
        "config_sha256": "abc123",
        "probe_status": "ok",
        "probe_error": None,
        "registered_at": "2026-12-27T00:00:00Z",
    }
    defaults.update(overrides)
    return ModelPassport(**defaults)


def _by_id(entries: list[TestEntry]) -> dict[str, TestEntry]:
    return {e.id: e for e in entries}


def _read_json(rel: str):
    return json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))


def _read_md(rel: str) -> str:
    return (REPO_ROOT / rel).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Config & constants
# ---------------------------------------------------------------------------


def test_config_constants_xdg_and_repo_root_discovery(monkeypatch, tmp_path: Path):
    assert __version__ == "0.1.0"
    assert APP_NAME == "cge-bench"
    assert OWNER_LOGIN == "tspitbull1"
    assert OWNER_ID == 353578039
    assert TARGET_REPO == "tspitbull1/CGE-Studio"
    assert DEFAULT_RESULTS_BRANCH == "benchmark-results"
    assert DEFAULT_GITHUB_API_URL == "https://api.github.com"

    # Relative XDG paths MUST be ignored per XDG Base Directory Specification
    monkeypatch.delenv("CGE_BENCH_HOME", raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", "relative/data")
    monkeypatch.setenv("XDG_CACHE_HOME", "relative/cache")
    monkeypatch.setenv("XDG_CONFIG_HOME", "relative/config")
    monkeypatch.delenv("HF_HOME", raising=False)
    assert get_data_dir() == Path.home() / ".local" / "share" / "cge-bench"
    assert get_cache_dir() == Path.home() / ".cache" / "cge-bench"
    assert get_config_dir() == Path.home() / ".config" / "cge-bench"
    assert get_hf_home() == get_cache_dir() / "hf"

    # Absolute XDG paths honored
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xd"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xc"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xg"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_custom"))
    assert get_data_dir() == tmp_path / "xd" / "cge-bench"
    assert get_cache_dir() == tmp_path / "xc" / "cge-bench"
    assert get_config_dir() == tmp_path / "xg" / "cge-bench"
    assert get_hf_home() == tmp_path / "hf_custom"

    # CGE_BENCH_HOME overrides XDG dirs
    monkeypatch.setenv("CGE_BENCH_HOME", str(tmp_path / "home"))
    assert get_data_dir() == tmp_path / "home" / "data"
    assert get_cache_dir() == tmp_path / "home" / "cache"
    assert get_config_dir() == tmp_path / "home" / "config"
    assert get_runs_dir() == tmp_path / "home" / "data" / "runs"
    assert get_models_registry_path() == tmp_path / "home" / "data" / "llm_registry.json"
    assert get_models_download_dir() == tmp_path / "home" / "data" / "hf_store"
    assert get_token_config_path() == tmp_path / "home" / "config" / "github_token.json"

    # Zero side effects until ensure_xdg_dirs()
    assert not (tmp_path / "home").exists()
    dirs = ensure_xdg_dirs()
    assert all(p.is_dir() for p in dirs.values())

    # GitHub API URL override
    monkeypatch.delenv("CGE_GITHUB_API_URL", raising=False)
    assert get_github_api_url() == "https://api.github.com"
    monkeypatch.setenv("CGE_GITHUB_API_URL", "http://127.0.0.1:9999/")
    assert get_github_api_url() == "http://127.0.0.1:9999"

    # Repo root discovery precedence & strict validation
    assert is_valid_repo_root(REPO_ROOT)
    assert not is_valid_repo_root(tmp_path)
    assert discover_repo_root(REPO_ROOT) == REPO_ROOT.resolve()
    with pytest.raises(FileNotFoundError):
        discover_repo_root(tmp_path / "missing")

    fake_repo = tmp_path / "fake_repo"
    (fake_repo / "scripts").mkdir(parents=True)
    (fake_repo / "reports").mkdir(parents=True)
    (fake_repo / "VERSION").write_text("v1.29.2\n", encoding="utf-8")
    monkeypatch.setenv("CGE_STUDIO_ROOT", str(fake_repo))
    assert discover_repo_root() == fake_repo.resolve()
    monkeypatch.setenv("CGE_STUDIO_ROOT", str(tmp_path / "bad_studio"))
    with pytest.raises(FileNotFoundError):
        discover_repo_root()

    monkeypatch.delenv("CGE_STUDIO_ROOT", raising=False)
    monkeypatch.setenv("CGE_REPO_ROOT", str(fake_repo))
    assert discover_repo_root() == fake_repo.resolve()
    monkeypatch.setenv("CGE_REPO_ROOT", str(tmp_path / "bad_repo"))
    with pytest.raises(FileNotFoundError):
        discover_repo_root()

    monkeypatch.delenv("CGE_REPO_ROOT", raising=False)
    assert discover_repo_root() == REPO_ROOT.resolve()

    # Optional asset discovery honors env vars cleanly
    cge_data = tmp_path / "cge_data"
    guppy_dir = tmp_path / "guppy"
    cge_data.mkdir()
    guppy_dir.mkdir()
    monkeypatch.setenv("CGE_DATA_DIR", str(cge_data))
    monkeypatch.setenv("GUPPYLM_DIR", str(guppy_dir))
    assert discover_cge_data_dir() == cge_data.resolve()
    assert discover_guppylm_dir() == guppy_dir.resolve()
    monkeypatch.setenv("CGE_DATA_DIR", str(tmp_path / "absent"))
    assert discover_cge_data_dir() is None


def test_no_hardcoded_personal_paths_in_m1_modules():
    for rel in (
        "cge_bench/__init__.py",
        "cge_bench/config.py",
        "cge_bench/schemas.py",
        "cge_bench/catalog/__init__.py",
        "cge_bench/catalog/matcher.py",
        "cge_bench/catalog/verdicts.py",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "/home/bromidze" not in text, f"Found /home/bromidze in {rel}"
        assert "~/CGE-Studio" not in text, f"Found ~/CGE-Studio in {rel}"


# ---------------------------------------------------------------------------
# 2. Schemas (Pydantic v2 roundtrip + extra="forbid")
# ---------------------------------------------------------------------------


def test_schemas_pydantic_v2_json_roundtrip():
    env = _make_env()
    model = _make_hf_model()
    entry = load_catalog()[0]
    decision = MatchDecision(
        test_id=entry.id,
        compatible=True,
        auto_selected=True,
        execution_mode="native",
        reason_code="OK_NO_LLM",
        reason_uk="Тест без LLM.",
        reason_en="Test requires no LLM.",
    )
    res = TestRunResult(
        run_id="run-001",
        test_id=entry.id,
        model_id=model.model_id,
        compared_model_ids=[model.model_id],
        execution_mode="native",
        execution_status=ExecutionStatus.PASSED,
        scientific_verdict=ScientificVerdict.POSITIVE_SUPPORTED,
        verdict_raw="SUPPORTED",
        verdict_rule="json_3state:supported",
        oracle_ceiling_flag=False,
        caveat_codes=[],
        metrics={"acc": 0.9},
        latency_sec=1.25,
        peak_rss_mb=512.0,
        exit_code=0,
        command=["python", entry.path],
        stdout_tail="ok",
        stderr_tail="",
        started_at="2026-12-27T00:00:00Z",
        finished_at="2026-12-27T00:00:01Z",
    )
    run = BenchmarkRun(
        run_id="run-001",
        created_at="2026-12-27T00:00:00Z",
        repo_commit="b815253",
        repo_version="v1.29.2",
        environment=env,
        models=[model],
        selected_test_ids=[entry.id],
        match_decisions={entry.id: decision},
        results=[res],
    )
    auth = GitHubAuthStatus(authenticated=False, reason="not logged in")

    for obj, cls in (
        (env, EnvironmentProfile),
        (model, ModelPassport),
        (entry, TestEntry),
        (decision, MatchDecision),
        (res, TestRunResult),
        (run, BenchmarkRun),
        (auth, GitHubAuthStatus),
    ):
        dumped = obj.model_dump(mode="json")
        assert isinstance(dumped, dict)
        reloaded = cls.model_validate_json(obj.model_dump_json())
        assert reloaded == obj

    assert isinstance(res.model_dump(mode="json")["execution_status"], str)
    assert isinstance(res.model_dump(mode="json")["scientific_verdict"], str)
    assert isinstance(model.model_dump(mode="json")["kind"], str)
    assert isinstance(entry.model_dump(mode="json")["access_depth"], str)

    with pytest.raises(ValidationError):
        MatchDecision(
            test_id="x",
            compatible=True,
            auto_selected=True,
            execution_mode="native",
            reason_code="OK",
            reason_uk="uk",
            reason_en="en",
            typo_field="nope",  # type: ignore[call-arg]
        )


# ---------------------------------------------------------------------------
# 3. 192-entry catalog disk parity & reconciled invariants
# ---------------------------------------------------------------------------


def test_catalog_completeness_192_entries_and_disk_parity():
    entries = load_catalog(REPO_ROOT)
    assert len(entries) == 192
    ids = [e.id for e in entries]
    assert ids == sorted(ids), "Catalog must be deterministically sorted by id"
    assert len(ids) == len(set(ids)), "Duplicate catalog IDs detected"

    # Mutating returned entries must not mutate global catalog state
    entries[0].caveat_codes.append("MUTATED")
    assert "MUTATED" not in load_catalog()[0].caveat_codes
    entries[0].caveat_codes.pop()

    run_entries = [e for e in entries if e.category == "run_script"]
    extra_entries = [e for e in entries if e.category == "extra_eval"]
    pytest_entries = [e for e in entries if e.category == "pytest_suite"]
    assert len(run_entries) == 135
    assert len(extra_entries) == 11
    assert len(pytest_entries) == 46

    # Disk parity for scripts/run_*.py and tests/test_*.py
    disk_runs = {f"scripts/{p.name}" for p in (REPO_ROOT / "scripts").glob("run_*.py")}
    cat_runs = {e.path for e in run_entries}
    assert cat_runs == disk_runs

    disk_tests = {f"tests/{p.name}" for p in (REPO_ROOT / "tests").glob("test_*.py")}
    cat_tests = {e.path for e in pytest_entries}
    assert cat_tests == disk_tests

    # Every catalog path exists on disk
    for e in entries:
        assert (REPO_ROOT / e.path).is_file(), f"Missing file for {e.id}: {e.path}"
        assert "guppylm" not in e.requires_deps, f"guppylm must not be listed in requires_deps for {e.id}"
        assert e.description_uk and e.description_en
        for c in e.caveat_codes:
            assert c in CAVEAT_DESCRIPTIONS, f"Missing caveat description for {c}"

    # Static fallback sums to 96; live AST refresh with REPO_ROOT sums to 97 (PR #139 added fgl11c test).
    static_pytest_total = sum(e.test_fn_count for e in load_catalog() if e.category == "pytest_suite")
    assert static_pytest_total == 96
    ast_total = 0
    for e in pytest_entries:
        tree = ast.parse((REPO_ROOT / e.path).read_text(encoding="utf-8"))
        fn_count = sum(
            1
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")
        )
        assert e.test_fn_count == fn_count, f"test_fn_count mismatch for {e.id}: {e.test_fn_count} != {fn_count}"
        ast_total += fn_count
    assert ast_total == 97

    # Reconciled run_* verdict schema totals
    vs_counts = Counter(e.verdict_schema for e in run_entries)
    assert dict(vs_counts) == {
        "JSON_3STATE": 31,
        "JSON_HARDCODED_3STATE": 1,
        "JSON_PASS_FAIL_PARTIAL": 19,
        "JSON_PASS_FAIL": 3,
        "JSON_SUB_VERDICT_3STATE": 3,
        "JSON_SUB_VERDICT": 2,
        "JSON_DICT_VERDICT": 1,
        "JSON_BOOL_GATE_PASS": 1,
        "JSON_STATUS_LOCK": 1,
        "MD_UA_HYPOTHESIS": 12,
        "MD_PASS_FAIL_TABLE": 5,
        "MD_PASS_FAIL_ASSERT": 1,
        "STUB_EXCLUDED": 1,
        "NO_EXPLICIT_VERDICT": 54,
    }

    by_id = _by_id(entries)
    assert by_id["run:fgl09_composition_circuits"].verdict_schema == "JSON_3STATE"
    assert by_id["run:fgl00_setup"].verdict_schema == "JSON_STATUS_LOCK"
    assert by_id["run:mem06_autonomous_loop"].verdict_schema == "NO_EXPLICIT_VERDICT"
    assert by_id["extra:build_research_evidence_graph"].verdict_schema == "JSON_AUDITOR_SUMMARY"
    assert sum(1 for e in extra_entries if e.verdict_schema == "NO_EXPLICIT_VERDICT") == 10
    assert sum(1 for e in run_entries if e.is_stub) == 1
    assert by_id["run:mem_reader_benchmark"].is_stub is True
    assert by_id["pytest:v180_atg"].writes_repo_report is True

    # Honest supports_hf_adapter total: 36 run_* + 1 extra = 37
    hf_adapt = [e.id for e in entries if e.supports_hf_adapter]
    assert len(hf_adapt) == 37
    assert "extra:eval_qwen_v140_corpus" in hf_adapt
    for coupled in (
        "run:stage14_3_cross_model_transfer",
        "run:stage16_3_multifunction_transfer",
        "run:stage18_2b_qwen_procrustes",
        "run:stage_b2_layer_scan",
        "run:stage_b3_contrastive",
        "run:stage_b4_v132",
        "extra:eval_all_models_v140",
    ):
        assert by_id[coupled].supports_hf_adapter is False

    # 5 CI-ignored FGL pytest suites require CGE_DATA; portable CI suites do not
    fgl_cge = [e.id for e in pytest_entries if e.requires_cge_data]
    assert len(fgl_cge) == 5
    assert by_id["pytest:evidence_graph_auditor"].requires_fgl_locks is False
    assert by_id["pytest:stage28_prereg_invariants"].requires_fgl_locks is False

    # Mandatory caveats present
    assert "MEM06_OUTPUT_COLLISION" in by_id["run:mem06_split_benchmark"].caveat_codes
    assert "ECE_FORMULA_BUG" in by_id["run:stage20_portable_organ_transfer2"].caveat_codes
    assert "UNARY_PLUS_MISSING" in by_id["run:stage22_iwsp_generalization"].caveat_codes
    assert "SYNTHETIC_STATES" in by_id["run:stage24_organ_comm_protocol"].caveat_codes
    assert "HARDCODED_STAGE_MATRIX" in by_id["run:fgl10_blind_vault_validation"].caveat_codes
    assert "VAULT_SINGLE_OPEN" in by_id["run:fgl10_blind_vault_validation"].caveat_codes
    assert "HARDCODED_BASELINES" in by_id["run:iws05_hybrid_morblm"].caveat_codes
    assert "HARDCODED_BASELINES" in by_id["run:iws08_mem10_hybrid"].caveat_codes
    assert "HARDCODED_RETENTION" in by_id["run:cge_umb01_universal_benchmark"].caveat_codes
    assert "ORGAN_ONLY_ROME" in by_id["run:cge_umb02_hard_ood_rome_ttt"].caveat_codes
    assert "TRANSDUCTIVE_TTT" in by_id["run:cge_umb02_hard_ood_rome_ttt"].caveat_codes
    assert "EVAL_THETA_CALIB" in by_id["run:fgl11c_sparsity_matched_sae"].caveat_codes
    assert "MISSING_FROM_EG" in by_id["run:fgl11c_sparsity_matched_sae"].caveat_codes
    assert "LEXICAL_MARKERS" in by_id["run:stage21c_naturalistic_negation"].caveat_codes
    assert "MISSING_FROM_EG" in by_id["run:stage21c_naturalistic_negation"].caveat_codes
    assert "FAKE_QUANT_HIDDEN_ONLY" in by_id["run:stage34_geo12_quantization_transfer"].caveat_codes
    assert "HARDCODED_INCONCLUSIVE" in by_id["run:mem13_selective_reader"].caveat_codes
    assert "ORACLE_CEILING_AUDIT" in by_id["run:stage29_mem_gold_leakage_audit"].caveat_codes
    assert "ZLIB_KV_NOT_LLM" in by_id["run:mem14_memkernel_benchmark"].caveat_codes
    assert "TRANSITIVE_IMPORT_TRAP" in by_id["run:mem14_memkernel_benchmark"].caveat_codes
    assert "TRANSITIVE_IMPORT_TRAP" in by_id["run:stage21c_naturalistic_negation"].caveat_codes
    assert "TRANSITIVE_IMPORT_TRAP" in by_id["run:stage21b_structured_semantic_verifier"].caveat_codes
    assert sum(1 for e in pytest_entries if "TRANSITIVE_IMPORT_TRAP" in e.caveat_codes) == 11


# ---------------------------------------------------------------------------
# 4. Verdict extraction across ALL real read-only JSON & MD fixtures
# ---------------------------------------------------------------------------


def test_verdicts_all_real_json_reports():
    by_id = _by_id(load_catalog())

    def run_json(tid: str, rel: str):
        return extract_verdict(by_id[tid], 0, "", "", _read_json(rel), None)

    assert run_json("run:cge_umb01_universal_benchmark", "reports/benchmark/CGE_UMB01_Universal_Benchmark.json")[:2] == (
        ExecutionStatus.PASSED,
        ScientificVerdict.POSITIVE_SUPPORTED,
    )
    assert run_json("run:cge_umb02_hard_ood_rome_ttt", "reports/benchmark/CGE_UMB02_Hard_OOD_ROME_TTT.json")[:2] == (
        ExecutionStatus.PASSED,
        ScientificVerdict.NEGATIVE_FALSIFIED,
    )
    assert run_json("run:cge_jepa01_predictive_latent", "reports/jepa/CGE_JEPA01_Predictive_Latent_Geometry.json")[:2] == (
        ExecutionStatus.PASSED,
        ScientificVerdict.INCONCLUSIVE,
    )

    st, sv, raw, rule, oc = run_json("run:stage29_mem_gold_leakage_audit", "reports/mem/Stage29_MEM_Gold_Leakage_Audit.json")
    assert (st, sv, oc) == (ExecutionStatus.PASSED, ScientificVerdict.NEGATIVE_FALSIFIED, True)

    st, sv, raw, rule, oc = run_json("run:mem13_selective_reader", "reports/mem/MEM13_Selective_Reader_Coverage_Risk.json")
    assert (st, sv, raw) == (ExecutionStatus.PASSED, ScientificVerdict.INCONCLUSIVE, "INCONCLUSIVE")
    assert rule == "json_hardcoded_3state:caveat_hardcoded"

    # FGL-07 shadowing trap: top-level INCONCLUSIVE must NOT be shadowed by nested psr_b_cross_model_verdict="FALSIFIED"
    st, sv, raw, rule, oc = run_json("run:fgl07_cross_model_alignment", "reports/fgl/FGL07_CrossModel_Alignment.json")
    assert (st, sv, raw) == (ExecutionStatus.PASSED, ScientificVerdict.INCONCLUSIVE, "INCONCLUSIVE")

    # FGL-10 v2 (INCONCLUSIVE) vs v1 (FAIL)
    assert run_json("run:fgl10_blind_vault_validation", "reports/fgl/FGL10_Blind_Vault_Validation.json")[:2] == (
        ExecutionStatus.PASSED,
        ScientificVerdict.INCONCLUSIVE,
    )
    assert run_json("run:fgl10_blind_causal_validation", "reports/fgl10_blind_causal_validation.json")[:2] == (
        ExecutionStatus.PASSED,
        ScientificVerdict.NEGATIVE_FAIL,
    )

    # Stage 16.5 exact failure string preserved
    st, sv, raw, _, _ = run_json("run:stage16_5_adversarial_semantics", "reports/stage16_5_adversarial_semantics.json")
    assert (st, sv, raw) == (ExecutionStatus.PASSED, ScientificVerdict.NEGATIVE_FAIL, "FAIL (Template Overfit Detected)")

    assert run_json("run:stage16_5b_adversarial_fix", "reports/stage16_5b_adversarial_fix.json")[:2] == (
        ExecutionStatus.PASSED,
        ScientificVerdict.PARTIAL,
    )
    assert run_json("run:stage18_1_shared_latent_space", "reports/stage18_1_shared_latent_space.json")[:2] == (
        ExecutionStatus.PASSED,
        ScientificVerdict.PARTIAL,
    )
    assert run_json("run:v180_atg_reproduction", "reports/atg/Stage18_ATG180_Reproduction.json")[:2] == (
        ExecutionStatus.PASSED,
        ScientificVerdict.POSITIVE_PASS,
    )
    assert run_json("run:gor04_socket_control", "reports/stage12_gor04_socket_control.json")[:2] == (
        ExecutionStatus.PASSED,
        ScientificVerdict.POSITIVE_SUPPORTED,
    )
    assert run_json("run:fgl00_setup", "reports/fgl/FGL00_Prereg_Audit.json")[:2] == (
        ExecutionStatus.PASSED,
        ScientificVerdict.CONTRACT_VERIFIED,
    )
    assert run_json("extra:build_research_evidence_graph", "reports/audit/Research_Evidence_Graph.json")[:2] == (
        ExecutionStatus.PASSED,
        ScientificVerdict.CONTRACT_VERIFIED,
    )

    # Nested sub-verdict schemas
    assert run_json("run:stage26_asg05_geo11", "reports/asg/Stage26_ASG05_GEO11_UniversalInvariants.json")[:2] == (
        ExecutionStatus.PASSED,
        ScientificVerdict.PARTIAL,
    )
    assert run_json("run:stage27a_bidirectional_geo11", "reports/geo/Stage27A_GEO11b_BidirectionalTransfer.json")[:2] == (
        ExecutionStatus.PASSED,
        ScientificVerdict.PARTIAL,
    )
    assert run_json("run:stage28a_geo11c_specificity", "reports/geo/Stage28A_GEO11c_Specificity.json")[:2] == (
        ExecutionStatus.PASSED,
        ScientificVerdict.PARTIAL,
    )
    st28b, sv28b, raw28b, _, _ = run_json("run:stage28b_mem11c_slot_locked", "reports/mem/Stage28B_MEM11c_SlotLocked.json")
    assert (st28b, sv28b) == (ExecutionStatus.PASSED, ScientificVerdict.PARTIAL)
    assert "FALSIFIED" in (raw28b or "")
    assert run_json("run:stage28c_psr01_self_refinement", "reports/geo/Stage28C_PSR01_SelfRefinement.json")[:2] == (
        ExecutionStatus.PASSED,
        ScientificVerdict.NEGATIVE_FALSIFIED,
    )

    # List payload under NO_EXPLICIT_VERDICT vs JSON_3STATE
    mem10_list = _read_json("reports/mem/mem10_cache/mem10_blind_suite_360.json")
    assert isinstance(mem10_list, list)
    assert extract_verdict(by_id["run:mem07_eval_v2"], 0, "", "", mem10_list, None)[:2] == (
        ExecutionStatus.PASSED,
        ScientificVerdict.RECORDED_NO_THRESHOLD,
    )
    assert extract_verdict(by_id["run:cge_umb01_universal_benchmark"], 0, "", "", mem10_list, None)[:2] == (
        ExecutionStatus.ERROR,
        ScientificVerdict.NOT_APPLICABLE,
    )

    # Subtle descriptive booleans MUST NOT fabricate PASS/SUPPORTED thresholds
    assert run_json("extra:export_morblm_l5_onnx_int8", "reports/morblm_l5_onnx_int8_benchmark.json")[:2] == (
        ExecutionStatus.PASSED,
        ScientificVerdict.RECORDED_NO_THRESHOLD,
    )
    assert run_json("run:iws07_text_bottleneck", "reports/stage13_iws07_text_bottleneck.json")[:2] == (
        ExecutionStatus.PASSED,
        ScientificVerdict.RECORDED_NO_THRESHOLD,
    )


def test_verdicts_real_markdown_and_synthetic_templates():
    by_id = _by_id(load_catalog())

    for tid, rel in (
        ("run:mem_integrity_regression", "reports/mem/Stage0_MEM_Integrity_Regression.md"),
        ("run:mem01_atomic_audit", "reports/mem/Stage1_MEM01_AtomicAudit_Report.md"),
        ("run:mem02_temporal_audit", "reports/mem/Stage2_MEM02_TemporalAudit_Report.md"),
        ("run:mem03_observer_audit", "reports/mem/Stage3_MEM03_ObserverAudit_Report.md"),
        ("run:mem08_guard_stress", "reports/mem/Stage8a_MEM08_GuardStress_Report.md"),
        ("run:mem09_audit_ui_test", "reports/mem/Stage9_MEM09_AuditUI_Report.md"),
    ):
        assert extract_verdict(by_id[tid], 0, "", "", None, _read_md(rel))[:2] == (
            ExecutionStatus.PASSED,
            ScientificVerdict.POSITIVE_PASS,
        )

    assert extract_verdict(
        by_id["run:stage_b4_2a_nearmiss"], 0, "", "", None, _read_md("reports/stage_b4/StageB4_2A_NearMiss_Report.md")
    )[:2] == (ExecutionStatus.PASSED, ScientificVerdict.POSITIVE_SUPPORTED)
    assert extract_verdict(
        by_id["run:stage_b4_2b"], 0, "", "", None, _read_md("reports/stage_b4/StageB4_2B_CrossTask_Report.md")
    )[:2] == (ExecutionStatus.PASSED, ScientificVerdict.INCONCLUSIVE)
    assert extract_verdict(
        by_id["run:stage_b4_3_geometry_map"], 0, "", "", None, _read_md("reports/stage_b4/StageB4_3_GeometryMap_Report.md")
    )[:2] == (ExecutionStatus.PASSED, ScientificVerdict.INCONCLUSIVE)
    assert extract_verdict(
        by_id["run:stage_b4_4_smollm_geometry_map"], 0, "", "", None, _read_md("reports/stage_b4/StageB4_4_SmolLM2_GeometryMap_Report.md")
    )[:2] == (ExecutionStatus.PASSED, ScientificVerdict.INCONCLUSIVE)
    st, sv, raw, rule, _ = extract_verdict(
        by_id["run:stage_b4_5_smollm_divpos"], 0, "", "", None, _read_md("reports/stage_b4/StageB4_5_SmolLM2_DivPos_Report.md")
    )
    assert (st, sv, rule) == (ExecutionStatus.PASSED, ScientificVerdict.POSITIVE_SUPPORTED, "md_ua_hypothesis:candidate_universal")
    assert "Кандидат на універсальність" in (raw or "")
    assert extract_verdict(
        by_id["run:stage_c1_gated_steering"], 0, "", "", None, _read_md("reports/stage_c/StageC1_GatedSteering_Report.md")
    )[:2] == (ExecutionStatus.PASSED, ScientificVerdict.POSITIVE_SUPPORTED)
    assert extract_verdict(
        by_id["run:stage_c2_qwen_geometry"], 0, "", "", None, _read_md("reports/stage_c/StageC2_Qwen25_Geometry_Report.md")
    )[:2] == (ExecutionStatus.PASSED, ScientificVerdict.POSITIVE_SUPPORTED)
    assert extract_verdict(
        by_id["run:stage_c3_qwen_gated_steering"], 0, "", "", None, _read_md("reports/stage_c/StageC3_Qwen25_GatedSteering_Report.md")
    )[:2] == (ExecutionStatus.PASSED, ScientificVerdict.INCONCLUSIVE)

    # Synthetic StageB1 multi-hypothesis (Спростована + Невизначена -> NEGATIVE_FALSIFIED)
    b1_md = (
        "- **`HYP-V13-001A`** (переносимість θ=-0.04/-0.08): **`Спростована`**\n"
        "- **`HYP-V13-001B`** (локальна оптимізація MorbLM): **`Невизначена`** (потребує вибірки)\n"
    )
    assert extract_verdict(by_id["run:stage_b1_forensic_audit"], 0, b1_md, "", None, None)[:2] == (
        ExecutionStatus.PASSED,
        ScientificVerdict.NEGATIVE_FALSIFIED,
    )

    # Synthetic StageB3 heading template with stdout fallback when md_text is None
    b3_md = "## Підсумковий статус гіпотези `HYP-V13-004`: **`Кандидат на універсальність`**\n"
    assert extract_verdict(by_id["run:stage_b3_contrastive"], 0, b3_md, "", None, None)[:2] == (
        ExecutionStatus.PASSED,
        ScientificVerdict.POSITIVE_SUPPORTED,
    )

    # Synthetic MD_PASS_FAIL_TABLE with 1 fail at exit_code == 0 -> (PASSED, NEGATIVE_FAIL)
    tbl = "| check A | ✅ PASS | ok |\n| check B | ❌ FAIL | boom |\n"
    assert extract_verdict(by_id["run:mem01_atomic_audit"], 0, "", "", None, tbl)[:2] == (
        ExecutionStatus.PASSED,
        ScientificVerdict.NEGATIVE_FAIL,
    )


def test_verdicts_failure_modes_and_calibration_failed():
    by_id = _by_id(load_catalog())
    e3 = by_id["run:cge_umb01_universal_benchmark"]

    # Stub excluded even at exit_code == 0 with valid JSON
    assert extract_verdict(by_id["run:mem_reader_benchmark"], 0, "", "", {"overall_verdict": "SUPPORTED"}, None)[:2] == (
        ExecutionStatus.EXCLUDED_STUB,
        ScientificVerdict.STUB_EXCLUDED,
    )

    # Cancel, timeout, OOM
    for code in (-15, 143, -2, 130):
        assert extract_verdict(e3, code, "", "", None, None)[:2] == (
            ExecutionStatus.CANCELLED,
            ScientificVerdict.NOT_APPLICABLE,
        )
    assert extract_verdict(e3, 1, "", "CGE_BENCH_CANCELLED", None, None)[:2] == (
        ExecutionStatus.CANCELLED,
        ScientificVerdict.NOT_APPLICABLE,
    )
    assert extract_verdict(e3, 124, "", "", None, None)[:2] == (
        ExecutionStatus.TIMEOUT,
        ScientificVerdict.NOT_APPLICABLE,
    )
    assert extract_verdict(e3, 1, "", "TimeoutExpired after 30s", None, None)[:2] == (
        ExecutionStatus.TIMEOUT,
        ScientificVerdict.NOT_APPLICABLE,
    )
    for code in (-9, 137):
        assert extract_verdict(e3, code, "", "", None, None)[:2] == (
            ExecutionStatus.ERROR,
            ScientificVerdict.NOT_APPLICABLE,
        )
    assert extract_verdict(e3, 1, "", "RuntimeError: CUDA out of memory", None, None)[:2] == (
        ExecutionStatus.ERROR,
        ScientificVerdict.NOT_APPLICABLE,
    )

    # Pytest exit codes & oracle ceiling flag
    st, sv, _, _, oc = extract_verdict(by_id["pytest:stage29_gold_leakage_invariants"], 0, "2 passed in 0.2s", "", None, None)
    assert (st, sv, oc) == (ExecutionStatus.PASSED, ScientificVerdict.CONTRACT_VERIFIED, True)
    assert extract_verdict(by_id["pytest:fgl05_ablation_invariants"], 1, "1 failed", "", None, None)[:2] == (
        ExecutionStatus.FAILED,
        ScientificVerdict.NEGATIVE_FAIL,
    )
    assert extract_verdict(by_id["pytest:fgl05_ablation_invariants"], 2, "", "collection error", None, None)[:2] == (
        ExecutionStatus.ERROR,
        ScientificVerdict.NOT_APPLICABLE,
    )

    # MD_PASS_FAIL_ASSERT non-zero exit
    assert extract_verdict(
        by_id["run:mem09_audit_ui_test"],
        1,
        "- **Підсумок:** **`9/10 FAIL`**\n| check | ❌ FAIL | bad |\n",
        "AssertionError",
        None,
        None,
    )[:2] == (ExecutionStatus.FAILED, ScientificVerdict.NEGATIVE_FAIL)

    # Malformed / missing / non-dict / unknown JSON values & bool-vs-int guard
    assert extract_verdict(e3, 0, "", "", "{bad json", None)[:2] == (ExecutionStatus.ERROR, ScientificVerdict.NOT_APPLICABLE)
    assert extract_verdict(e3, 0, "", "", None, None)[:2] == (ExecutionStatus.ERROR, ScientificVerdict.NOT_APPLICABLE)
    assert extract_verdict(e3, 0, "", "", 42, None)[:2] == (ExecutionStatus.ERROR, ScientificVerdict.NOT_APPLICABLE)
    assert extract_verdict(e3, 0, "", "", {"overall_verdict": "MAYBE_GOOD"}, None)[:2] == (
        ExecutionStatus.ERROR,
        ScientificVerdict.NOT_APPLICABLE,
    )
    assert extract_verdict(by_id["run:v180_atg_reproduction"], 0, "", "", {"overall_gate_pass": 1}, None)[:2] == (
        ExecutionStatus.ERROR,
        ScientificVerdict.NOT_APPLICABLE,
    )

    # Stage28A & FGL08 CALIBRATION_FAILED blocks POSITIVE_SUPPORTED
    s28a_bad = {
        "pairs": {
            "A->B": {
                "verdict": "SUPPORTED",
                "calibration_failed_count": 2,
                "telemetry_draws": [{"calibration_status": "CALIBRATION_FAILED"}],
            }
        }
    }
    st, sv, raw, rule, _ = extract_verdict(by_id["run:stage28a_geo11c_specificity"], 0, "", "", s28a_bad, None)
    assert (st, sv) == (ExecutionStatus.PASSED, ScientificVerdict.INCONCLUSIVE)
    assert "CALIBRATION_FAILED" in (raw or "")
    assert "calibration_failed" in rule

    fgl08_bad = {
        "overall_verdict": "SUPPORTED",
        "modes": {"+f": {"calibration_failed_count": 1, "calibration_status": "CALIBRATION_FAILED"}},
    }
    st8, sv8, raw8, rule8, _ = extract_verdict(by_id["run:fgl08_matched_kl_steering"], 0, "", "", fgl08_bad, None)
    assert (st8, sv8) == (ExecutionStatus.PASSED, ScientificVerdict.INCONCLUSIVE)
    assert "CALIBRATION_FAILED" in (raw8 or "")
    assert "calibration_failed" in rule8


# ---------------------------------------------------------------------------
# 5. Matcher decision matrix
# ---------------------------------------------------------------------------


def test_matcher_decision_matrix():
    entries = load_catalog(REPO_ROOT)
    all_deps = {"torch", "transformers", "numpy", "scipy", "tokenizers", "pytest", "onnxruntime"}

    def check_all_invariants(decisions: dict[str, MatchDecision]):
        assert len(decisions) == 192
        assert list(decisions.keys()) == [e.id for e in entries]
        for d in decisions.values():
            assert d.reason_code and d.reason_uk and d.reason_en
        assert decisions["run:mem_reader_benchmark"].compatible is False
        assert decisions["run:mem_reader_benchmark"].reason_code == "STUB_EXCLUDED"

    # A. 0 models, no local assets
    env_bare = _make_env()
    d0 = match_tests(entries, [], env_bare, installed_deps=all_deps)
    check_all_invariants(d0)
    assert d0["run:iws01_pilot"].compatible is True
    assert d0["run:iws01_pilot"].execution_mode == "native"
    assert d0["extra:build_experiment_registry"].compatible is True
    assert d0["extra:build_research_evidence_graph"].compatible is True
    assert d0["extra:morb_audit"].compatible is False
    assert d0["extra:morb_audit"].reason_code == "NO_MODEL_SELECTED"
    assert d0["pytest:evidence_graph_auditor"].compatible is True
    assert d0["pytest:stage28_prereg_invariants"].compatible is True
    assert d0["pytest:v180_atg"].compatible is True
    assert "backup/restore" in d0["pytest:v180_atg"].reason_en
    # Exactly 41 portable pytest suites compatible without CGE_DATA
    assert sum(1 for e in entries if e.category == "pytest_suite" and d0[e.id].compatible) == 41
    assert d0["pytest:fgl00_prereg_invariants"].reason_code == "MISSING_CGE_DATA"
    assert d0["run:v190_reader_audit"].reason_code == "MISSING_DATASET"
    assert d0["run:mem08_observer_v2_eval"].reason_code == "NO_MODEL_SELECTED"

    # B. 1 HF white-box model (no guppylm/CGE_DATA, dataset present for v190)
    hf_a = _make_hf_model("hf:model-a", est_ram_gb=2.0)
    env_ds = _make_env(available_datasets=["data/mem_corpus_v1_14_0/"])
    d1 = match_tests(entries, [hf_a], env_ds, installed_deps=all_deps)
    check_all_invariants(d1)
    assert d1["run:v190_reader_audit"].compatible is True
    assert d1["run:v190_reader_audit"].execution_mode == "hf_direct"
    assert d1["extra:eval_qwen_v140_corpus"].compatible is True
    assert d1["extra:eval_qwen_v140_corpus"].execution_mode == "hf_direct"
    assert d1["run:stage_b_cross_arch"].compatible is True
    assert d1["run:stage_b_cross_arch"].execution_mode == "hf_adapted_single"
    # HF-adaptable multi-model script NOT blocked on guppylm/CGE_DATA when HF model present
    assert d1["run:stage20_portable_organ_transfer2"].compatible is True
    assert d1["run:stage20_portable_organ_transfer2"].execution_mode == "hf_adapted_single"
    # Pairwise-only requires 2 models
    for pid in PAIRWISE_ONLY_IDS:
        assert d1[pid].compatible is False, f"{pid} should require 2 models"
        assert d1[pid].reason_code == "NEEDS_TWO_MODELS"
    # Tightly coupled non-HF script blocked honestly
    assert d1["run:stage14_3_cross_model_transfer"].compatible is False
    assert d1["run:stage14_3_cross_model_transfer"].reason_code == "MISSING_GUPPYLM"
    assert d1["run:fgl01_sae_guppylm"].reason_code == "MISSING_GUPPYLM"
    assert d1["run:stage16_4_compositional_reasoning"].reason_code == "MISSING_GUPPYLM"

    # C. 2 HF white-box models unlock pairwise execution
    hf_b = _make_hf_model("hf:model-b", est_ram_gb=2.0)
    d2 = match_tests(entries, [hf_a, hf_b], env_ds, installed_deps=all_deps)
    check_all_invariants(d2)
    for pid in PAIRWISE_ONLY_IDS:
        assert d2[pid].compatible is True, f"{pid} should unlock with 2 HF models"
        assert d2[pid].execution_mode == "hf_adapted_pair"

    # D. Low RAM blocks pairwise while allowing smaller single model (and NaN RAM fails closed)
    env_tight = _make_env(ram_available_gb=7.0, available_datasets=["data/mem_corpus_v1_14_0"])
    d_tight = match_tests(entries, [hf_a, hf_b], env_tight, installed_deps=all_deps)
    assert d_tight["run:stage20_portable_organ_transfer2"].compatible is True
    assert d_tight["run:stage20_portable_organ_transfer2"].execution_mode == "hf_adapted_single"
    assert d_tight["run:stage26_asg05_geo11"].compatible is False
    assert d_tight["run:stage26_asg05_geo11"].reason_code == "INSUFFICIENT_RAM"

    env_nan = _make_env(ram_available_gb=math.nan)
    d_nan = match_tests(entries, [hf_a], env_nan, installed_deps=all_deps)
    assert d_nan["run:iws01_pilot"].reason_code == "INSUFFICIENT_RAM"

    # E. Black-box API model: allows TEXT_GEN_ONLY, skips white-box & logits
    api_m = _make_hf_model(
        "api:gpt",
        kind=ModelKind.BLACK_BOX_API,
        block_accessor=None,
        supports_hooks=False,
        supports_hidden_states=False,
        supports_logits=False,
        supports_gradients=False,
        supports_generation=True,
        black_box_only=True,
    )
    d_api = match_tests(entries, [api_m], env_ds, installed_deps=all_deps)
    check_all_invariants(d_api)
    assert d_api["run:mem08_observer_v2_eval"].compatible is True
    assert d_api["run:mem08_observer_v2_eval"].reason_code == "OK_TEXT_GEN_API"
    assert d_api["run:v190_reader_audit"].execution_mode == "black_box_skipped"
    assert d_api["run:v190_reader_audit"].reason_code == "BLACK_BOX_NO_LOGITS"
    assert d_api["run:stage_b_cross_arch"].execution_mode == "black_box_skipped"
    assert d_api["run:stage_b_cross_arch"].reason_code == "BLACK_BOX_NO_WHITEBOX"

    # F. Missing deps, missing prereq report, probe error
    d_nodeps = match_tests(entries, [hf_a], env_ds, installed_deps=set())
    assert d_nodeps["run:mem14_memkernel_benchmark"].reason_code == "MISSING_DEPS"
    assert d_nodeps["extra:export_morblm_l5_onnx_int8"].reason_code == "MISSING_DEPS"

    env_bad_repo = _make_env(repo_root=str(REPO_ROOT / "nonexistent_dir"))
    d_no_rep = match_tests(entries, [], env_bad_repo, installed_deps=all_deps)
    assert d_no_rep["pytest:fgl05_ablation_invariants"].compatible is False
    assert d_no_rep["pytest:fgl05_ablation_invariants"].reason_code == "MISSING_PREREQ_REPORT"

    env_empty_repo = _make_env()
    # Create an isolated empty temp dir to trigger MISSING_PREREQ_REPORT
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        d_miss_rep = match_tests(entries, [], _make_env(repo_root=td), installed_deps=all_deps)
        assert d_miss_rep["pytest:fgl05_ablation_invariants"].reason_code == "MISSING_PREREQ_REPORT"
        assert d_miss_rep["extra:build_research_evidence_graph"].reason_code == "MISSING_PREREQ_REPORT"

    err_m = _make_hf_model("hf:broken", probe_status="error", probe_error="boom")
    d_err = match_tests(entries, [err_m], env_ds, installed_deps=all_deps)
    assert d_err["run:mem08_observer_v2_eval"].reason_code == "PROBE_FAILED"

    # G. Guppy/Morb native assets present unlocks GUPPY_MORB_ONLY, MORB_V1_RT_ONLY, and FGL pytest
    guppy_m = _make_hf_model("local:guppy", kind=ModelKind.LOCAL_CHECKPOINT_PT, is_guppy_or_morb=True, est_ram_gb=1.0)
    env_full = _make_env(has_cge_data=True, has_guppylm=True, has_morblm_bundle=True)
    d_full = match_tests(entries, [guppy_m], env_full, installed_deps=all_deps)
    check_all_invariants(d_full)
    assert sum(1 for e in entries if e.category == "pytest_suite" and d_full[e.id].compatible) == 46
    assert d_full["run:fgl01_sae_guppylm"].compatible is True
    assert d_full["run:fgl01_sae_guppylm"].execution_mode == "guppy_native"
    assert d_full["run:stage16_4_compositional_reasoning"].compatible is True
    assert d_full["run:stage16_4_compositional_reasoning"].execution_mode == "guppy_native"
    assert d_full["extra:morb_audit"].compatible is True
    assert d_full["extra:morb_audit"].execution_mode == "guppy_native"
    assert d_full["run:stage14_3_cross_model_transfer"].compatible is True
    assert d_full["run:stage14_3_cross_model_transfer"].execution_mode == "guppy_native"
