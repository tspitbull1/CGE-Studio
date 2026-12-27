"""Capability- and environment-based test compatibility matcher.

Produces an explicit ``MatchDecision`` (with ``reason_code``, ``reason_uk``,
and ``reason_en``) for every single ``TestEntry`` — zero silent skips.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path, PurePosixPath

from cge_bench.schemas import (
    AccessDepth,
    EnvironmentProfile,
    ExecutionMode,
    MatchDecision,
    ModelKind,
    ModelPassport,
    TestEntry,
)

# Strictly cross-model / pairwise scripts that cannot run meaningfully on 1 model alone.
PAIRWISE_ONLY_IDS: frozenset[str] = frozenset(
    {
        "run:fgl07_cross_model_alignment",
        "run:geo09_cross_model_invariance",
        "run:geo10_quantization_geometry",
        "run:stage26_asg05_geo11",
        "run:stage27a_bidirectional_geo11",
        "run:stage28a_geo11c_specificity",
        "run:stage30_bidirectional_causal_portability",
        "run:stage34_geo12_quantization_transfer",
    }
)


def _decision(
    test_id: str,
    *,
    compatible: bool,
    auto_selected: bool,
    execution_mode: ExecutionMode,
    reason_code: str,
    reason_uk: str,
    reason_en: str,
) -> MatchDecision:
    return MatchDecision(
        test_id=test_id,
        compatible=compatible,
        auto_selected=auto_selected,
        execution_mode=execution_mode,
        reason_code=reason_code,
        reason_uk=reason_uk,
        reason_en=reason_en,
    )


def _normalize_dataset_path(value: str) -> str:
    cleaned = value.strip().replace("\\", "/")
    if not cleaned:
        return ""
    norm = PurePosixPath(cleaned)
    if norm == PurePosixPath("."):
        return ""
    text = norm.as_posix()
    return text if text == "/" else text.rstrip("/")


def _missing_deps(
    entry: TestEntry,
    env: EnvironmentProfile,
    installed_deps: set[str] | None,
) -> list[str]:
    missing: list[str] = []
    for dep in entry.requires_deps:
        if dep == "guppylm":
            # guppylm is a sibling repository checked via requires_guppylm / env.has_guppylm.
            continue
        if installed_deps is not None:
            if dep not in installed_deps:
                missing.append(dep)
            continue
        if dep == "torch":
            if not env.torch_version:
                missing.append(dep)
        elif dep == "transformers":
            if not env.transformers_version:
                missing.append(dep)
        else:
            if importlib.util.find_spec(dep) is None:
                missing.append(dep)
    return missing


def _missing_datasets(entry: TestEntry, env: EnvironmentProfile) -> list[str]:
    if not entry.requires_datasets:
        return []
    available = {_normalize_dataset_path(ds) for ds in env.available_datasets}
    return [ds for ds in entry.requires_datasets if _normalize_dataset_path(ds) not in available]


def _missing_reports(entry: TestEntry, env: EnvironmentProfile) -> list[str]:
    if not entry.requires_reports:
        return []
    if not env.repo_root or not env.repo_root.strip():
        return list(entry.requires_reports)
    repo_root = Path(env.repo_root)
    if not repo_root.is_dir():
        return list(entry.requires_reports)
    missing: list[str] = []
    for rel in entry.requires_reports:
        if not (repo_root / rel).is_file():
            missing.append(rel)
    return missing


def _available_ram(env: EnvironmentProfile) -> float:
    ram = env.ram_available_gb
    if not math.isfinite(ram) or ram <= 0.0:
        return 0.0
    return ram


def _model_ram(model: ModelPassport) -> float:
    val = model.est_ram_gb
    if val is None:
        return 0.0
    if not math.isfinite(val) or val < 0.0:
        return math.inf
    return val


def _unique_by_id(models: list[ModelPassport]) -> list[ModelPassport]:
    seen: set[str] = set()
    unique: list[ModelPassport] = []
    for m in models:
        if m.model_id not in seen:
            seen.add(m.model_id)
            unique.append(m)
    return unique


_BAD_PROBE_STATUSES: frozenset[str] = frozenset({"error", "unreachable"})


def _check_capability(entry: TestEntry, model: ModelPassport) -> tuple[bool, str]:
    depth = entry.access_depth
    if model.probe_status in _BAD_PROBE_STATUSES:
        return (False, "PROBE_FAILED")
    if depth == AccessDepth.TEXT_GEN_ONLY:
        return (model.supports_generation, "MODEL_NO_GENERATION")
    if depth == AccessDepth.LOGITS_FSM:
        if model.black_box_only:
            return (False, "BLACK_BOX_NO_LOGITS")
        return (model.supports_logits, "MODEL_NO_LOGITS")
    if depth == AccessDepth.WHITEBOX_HOOKS:
        if model.black_box_only:
            return (False, "BLACK_BOX_NO_WHITEBOX")
        if model.block_accessor is None:
            return (False, "UNSUPPORTED_ARCH_NO_BLOCK_ACCESSOR")
        if not (model.supports_hooks and model.supports_hidden_states):
            return (False, "MODEL_NO_HOOKS")
        return (True, "OK")
    if depth == AccessDepth.WHITEBOX_GRAD:
        if model.black_box_only:
            return (False, "BLACK_BOX_NO_WHITEBOX")
        if model.block_accessor is None:
            return (False, "UNSUPPORTED_ARCH_NO_BLOCK_ACCESSOR")
        if not (model.supports_hooks and model.supports_hidden_states):
            return (False, "MODEL_NO_HOOKS")
        if not model.supports_gradients:
            return (False, "MODEL_NO_GRAD")
        return (True, "OK")
    return (True, "OK")


def _capability_error_messages(code: str, depth: AccessDepth) -> tuple[str, str]:
    messages = {
        "PROBE_FAILED": (
            "Помилка пробінгу вибраної моделі — перевірте локальний шлях або API.",
            "Selected model probe failed — verify the local path or API endpoint.",
        ),
        "UNSUPPORTED_ARCH_NO_BLOCK_ACCESSOR": (
            "Архітектура моделі не має підтримуваного block_accessor для хуків.",
            "Model architecture lacks a supported block_accessor for layer hooks.",
        ),
        "MODEL_NO_GRAD": (
            "Тест вимагає градієнтів (WHITEBOX_GRAD), але вибрана модель їх не підтримує.",
            "Test requires gradients (WHITEBOX_GRAD), which the selected model does not support.",
        ),
        "MODEL_NO_LOGITS": (
            "Тест вимагає доступу до логітів/FSM (LOGITS_FSM), недоступного для вибраної моделі.",
            "Test requires logits/FSM access (LOGITS_FSM), unavailable on the selected model.",
        ),
        "MODEL_NO_HOOKS": (
            "Тест вимагає forward-хуків та hidden states (WHITEBOX_HOOKS).",
            "Test requires forward hooks and hidden states (WHITEBOX_HOOKS).",
        ),
        "MODEL_NO_GENERATION": (
            "Вибрана модель не підтримує генерацію тексту (TEXT_GEN_ONLY).",
            "Selected model does not support text generation (TEXT_GEN_ONLY).",
        ),
        "BLACK_BOX_NO_WHITEBOX": (
            "Пропущено для black-box API: тест потребує white-box доступу до шарів/хуків/градієнтів.",
            "Skipped for black-box API: test requires white-box layer/hook/gradient access.",
        ),
        "BLACK_BOX_NO_LOGITS": (
            "Пропущено для black-box API: тест потребує доступу до логітів/FSM.",
            "Skipped for black-box API: test requires logits/FSM access.",
        ),
    }
    return messages.get(
        code,
        (
            f"Модель не задовольняє вимогу доступу {depth.value}.",
            f"Model does not satisfy required access depth {depth.value}.",
        ),
    )


def _match_entry(
    entry: TestEntry,
    models: list[ModelPassport],
    env: EnvironmentProfile,
    installed_deps: set[str] | None,
) -> MatchDecision:
    tid = entry.id
    avail_ram = _available_ram(env)

    # 1. Stub check comes FIRST (before models/deps/assets).
    if entry.is_stub or entry.execution_tier == "DATA_ONLY_STUB" or tid == "run:mem_reader_benchmark":
        return _decision(
            tid,
            compatible=False,
            auto_selected=False,
            execution_mode="incompatible",
            reason_code="STUB_EXCLUDED",
            reason_uk="Заглушка (stub): ігнорує --models і перевіряє лише мітки JSONL. Виключено.",
            reason_en="Stub script: ignores --models and checks JSONL labels only. Excluded.",
        )

    # 2. Python dependency check (guppylm is checked separately via env.has_guppylm).
    missing_deps = _missing_deps(entry, env, installed_deps)
    if missing_deps:
        joined = ", ".join(missing_deps)
        return _decision(
            tid,
            compatible=False,
            auto_selected=False,
            execution_mode="incompatible",
            reason_code="MISSING_DEPS",
            reason_uk=f"Відсутні Python-залежності: {joined}.",
            reason_en=f"Missing Python dependencies: {joined}.",
        )

    # 3. Required datasets & prerequisite repo reports.
    missing_ds = _missing_datasets(entry, env)
    if missing_ds:
        joined = ", ".join(missing_ds)
        return _decision(
            tid,
            compatible=False,
            auto_selected=False,
            execution_mode="incompatible",
            reason_code="MISSING_DATASET",
            reason_uk=f"Відсутній обов'язковий датасет: {joined}.",
            reason_en=f"Missing required dataset(s): {joined}.",
        )

    missing_rep = _missing_reports(entry, env)
    if missing_rep:
        joined = ", ".join(missing_rep)
        return _decision(
            tid,
            compatible=False,
            auto_selected=False,
            execution_mode="incompatible",
            reason_code="MISSING_PREREQ_REPORT",
            reason_uk=f"Відсутній базовий звіт-передумова: {joined}.",
            reason_en=f"Missing prerequisite report(s): {joined}.",
        )

    # 4. Pure non-LLM entries (NO_LLM, PYTEST_PORTABLE, and NO_LLM EXTRA_EVAL).
    if entry.execution_tier in ("NO_LLM", "PYTEST_PORTABLE") or (
        entry.execution_tier == "EXTRA_EVAL" and entry.model_bucket == "NO_LLM"
    ):
        if entry.requires_guppylm and not env.has_guppylm:
            return _decision(
                tid,
                compatible=False,
                auto_selected=False,
                execution_mode="incompatible",
                reason_code="MISSING_GUPPYLM",
                reason_uk="Потрібен локальний репозиторій guppylm (GUPPYLM_DIR або ~/guppylm).",
                reason_en="Requires local guppylm repository (GUPPYLM_DIR or ~/guppylm).",
            )
        if entry.requires_cge_data and not env.has_cge_data:
            return _decision(
                tid,
                compatible=False,
                auto_selected=False,
                execution_mode="incompatible",
                reason_code="MISSING_CGE_DATA",
                reason_uk="Потрібен локальний каталог CGE_DATA з чекпоїнтами/артефактами.",
                reason_en="Requires local CGE_DATA directory with checkpoints/artifacts.",
            )
        if entry.requires_fgl_locks and not env.has_cge_data:
            return _decision(
                tid,
                compatible=False,
                auto_selected=False,
                execution_mode="incompatible",
                reason_code="MISSING_FGL_LOCKS",
                reason_uk="Потрібні локальні FGL-локи та кеш активацій із CGE_DATA.",
                reason_en="Requires local FGL locks and activation cache from CGE_DATA.",
            )
        if entry.min_ram_gb > avail_ram:
            return _decision(
                tid,
                compatible=False,
                auto_selected=False,
                execution_mode="incompatible",
                reason_code="INSUFFICIENT_RAM",
                reason_uk=f"Недостатньо RAM: потрібно {entry.min_ram_gb:.1f} ГБ, доступно {avail_ram:.1f} ГБ.",
                reason_en=f"Insufficient RAM: requires {entry.min_ram_gb:.1f} GB, {avail_ram:.1f} GB available.",
            )
        if entry.category == "pytest_suite":
            if entry.writes_repo_report:
                return _decision(
                    tid,
                    compatible=True,
                    auto_selected=True,
                    execution_mode="pytest",
                    reason_code="OK_PYTEST",
                    reason_uk="Портативний pytest-набір (запускається з backup/restore захистом reports/).",
                    reason_en="Portable pytest suite (runs with temporary backup/restore guard for reports/).",
                )
            return _decision(
                tid,
                compatible=True,
                auto_selected=True,
                execution_mode="pytest",
                reason_code="OK_PYTEST",
                reason_uk="Портативний pytest-набір, LLM не потрібна.",
                reason_en="Portable pytest suite; no LLM required.",
            )
        return _decision(
            tid,
            compatible=True,
            auto_selected=True,
            execution_mode="native",
            reason_code="OK_NO_LLM",
            reason_uk="Детермінований або алгоритмічний тест без LLM.",
            reason_en="Deterministic or algorithmic test requiring no LLM.",
        )

    # Exclude SYNTHETIC_NO_LLM consistently across both Guppy/Morb and HF tiers.
    real_models = [m for m in models if m.kind != ModelKind.SYNTHETIC_NO_LLM]

    # 5. Local-asset-only model tiers (GUPPY_MORB_ONLY, MORB_V1_RT_ONLY, and matching EXTRA_EVAL).
    if entry.execution_tier in ("GUPPY_MORB_ONLY", "MORB_V1_RT_ONLY") or (
        entry.execution_tier == "EXTRA_EVAL"
        and entry.model_bucket in ("GUPPY_OR_MORBLM_ONLY", "MORBLM_V1_RT_ONLY")
    ):
        is_morb_rt = entry.execution_tier == "MORB_V1_RT_ONLY" or entry.model_bucket == "MORBLM_V1_RT_ONLY"
        if entry.requires_guppylm and not env.has_guppylm:
            return _decision(
                tid,
                compatible=False,
                auto_selected=False,
                execution_mode="incompatible",
                reason_code="MISSING_GUPPYLM",
                reason_uk="Потрібен локальний репозиторій guppylm для чекпоїнтів GuppyLM/MorbLM.",
                reason_en="Requires local guppylm repository for GuppyLM/MorbLM checkpoints.",
            )
        if entry.requires_cge_data and not env.has_cge_data:
            return _decision(
                tid,
                compatible=False,
                auto_selected=False,
                execution_mode="incompatible",
                reason_code="MISSING_CGE_DATA",
                reason_uk="Потрібен каталог CGE_DATA з вагами GuppyLM/MorbLM.",
                reason_en="Requires local CGE_DATA directory containing GuppyLM/MorbLM weights.",
            )
        if entry.requires_fgl_locks and not env.has_cge_data:
            return _decision(
                tid,
                compatible=False,
                auto_selected=False,
                execution_mode="incompatible",
                reason_code="MISSING_FGL_LOCKS",
                reason_uk="Потрібні FGL-локи та Sealed HeldOutVault із CGE_DATA.",
                reason_en="Requires FGL locks and sealed HeldOutVault from CGE_DATA.",
            )
        if is_morb_rt and not env.has_morblm_bundle:
            return _decision(
                tid,
                compatible=False,
                auto_selected=False,
                execution_mode="incompatible",
                reason_code="MISSING_MORBLM_BUNDLE",
                reason_uk="Потрібен бандл MorbLM Runtime v1.0 (has_morblm_bundle=False).",
                reason_en="Requires local MorbLM Runtime v1.0 bundle (has_morblm_bundle=False).",
            )
        if not real_models:
            return _decision(
                tid,
                compatible=False,
                auto_selected=False,
                execution_mode="incompatible",
                reason_code="NO_MODEL_SELECTED",
                reason_uk="Не вибрано жодної моделі GuppyLM/MorbLM.",
                reason_en="No GuppyLM/MorbLM model selected.",
            )
        guppy_models = [m for m in real_models if m.is_guppy_or_morb and m.probe_status not in _BAD_PROBE_STATUSES]
        if not guppy_models:
            return _decision(
                tid,
                compatible=False,
                auto_selected=False,
                execution_mode="incompatible",
                reason_code="REQUIRES_GUPPY_MORB_MODEL",
                reason_uk="Тест прив'язаний до нативних ваг GuppyLM/MorbLM; вибрані HF/API моделі не замінюють їх нативно.",
                reason_en="Test requires native GuppyLM/MorbLM weights; selected HF/API models cannot substitute natively.",
            )
        min_needed = min(_model_ram(m) for m in guppy_models) + entry.min_ram_gb
        if min_needed > avail_ram:
            return _decision(
                tid,
                compatible=False,
                auto_selected=False,
                execution_mode="incompatible",
                reason_code="INSUFFICIENT_RAM",
                reason_uk=f"Недостатньо RAM: потрібно ~{min_needed:.1f} ГБ, доступно {avail_ram:.1f} ГБ.",
                reason_en=f"Insufficient RAM: requires ~{min_needed:.1f} GB, {avail_ram:.1f} GB available.",
            )
        return _decision(
            tid,
            compatible=True,
            auto_selected=True,
            execution_mode="guppy_native",
            reason_code="OK_GUPPY_NATIVE",
            reason_uk="Локальні активи та модель GuppyLM/MorbLM наявні для нативного запуску.",
            reason_en="Local assets and GuppyLM/MorbLM model available for native execution.",
        )

    # 6. HF-capable tiers (HF_DIRECT, HF_UNIV_ADAPTER, HF_ADAPTED_MULTI, and remaining EXTRA_EVAL).
    if not real_models:
        return _decision(
            tid,
            compatible=False,
            auto_selected=False,
            execution_mode="incompatible",
            reason_code="NO_MODEL_SELECTED",
            reason_uk="Оберіть принаймні одну LLM у Вікні 1 для запуску цього тесту.",
            reason_en="Select at least one LLM in Window 1 to run this test.",
        )

    # Tightly coupled multi-model scripts without HF adapter support require native Guppy/Morb assets.
    if not entry.supports_hf_adapter:
        if entry.requires_guppylm and not env.has_guppylm:
            return _decision(
                tid,
                compatible=False,
                auto_selected=False,
                execution_mode="incompatible",
                reason_code="MISSING_GUPPYLM",
                reason_uk="Скрипт жорстко прив'язаний до GuppyLM/MorbLM; потрібен локальний guppylm.",
                reason_en="Script is tightly coupled to GuppyLM/MorbLM baselines; requires local guppylm.",
            )
        if entry.requires_cge_data and not env.has_cge_data:
            return _decision(
                tid,
                compatible=False,
                auto_selected=False,
                execution_mode="incompatible",
                reason_code="MISSING_CGE_DATA",
                reason_uk="Скрипт потребує локальних чекпоїнтів із CGE_DATA (без HF-адаптера).",
                reason_en="Script requires local checkpoints from CGE_DATA (no HF adapter support).",
            )
        if entry.requires_fgl_locks and not env.has_cge_data:
            return _decision(
                tid,
                compatible=False,
                auto_selected=False,
                execution_mode="incompatible",
                reason_code="MISSING_FGL_LOCKS",
                reason_uk="Скрипт потребує FGL-локів із CGE_DATA (без HF-адаптера).",
                reason_en="Script requires FGL locks from CGE_DATA (no HF adapter support).",
            )
        guppy_models = [m for m in real_models if m.is_guppy_or_morb and m.probe_status not in _BAD_PROBE_STATUSES]
        if not guppy_models:
            return _decision(
                tid,
                compatible=False,
                auto_selected=False,
                execution_mode="incompatible",
                reason_code="REQUIRES_GUPPY_MORB_MODEL",
                reason_uk="Скрипт не має універсального HF-адаптера і потребує нативних моделей GuppyLM/MorbLM.",
                reason_en="Script lacks a universal HF adapter and requires native GuppyLM/MorbLM baselines.",
            )
        needed = min(_model_ram(m) for m in guppy_models) + entry.min_ram_gb
        if needed > avail_ram:
            return _decision(
                tid,
                compatible=False,
                auto_selected=False,
                execution_mode="incompatible",
                reason_code="INSUFFICIENT_RAM",
                reason_uk=f"Недостатньо RAM: потрібно ~{needed:.1f} ГБ, доступно {avail_ram:.1f} ГБ.",
                reason_en=f"Insufficient RAM: requires ~{needed:.1f} GB, {avail_ram:.1f} GB available.",
            )
        return _decision(
            tid,
            compatible=True,
            auto_selected=True,
            execution_mode="guppy_native",
            reason_code="OK_GUPPY_NATIVE",
            reason_uk="Запуск у нативному режимі GuppyLM/MorbLM.",
            reason_en="Compatible for native GuppyLM/MorbLM execution.",
        )

    # Black-box API check: allow TEXT_GEN_ONLY when generation is supported; skip white-box/logits.
    if all(m.black_box_only for m in real_models):
        if entry.access_depth == AccessDepth.TEXT_GEN_ONLY:
            non_errored = [m for m in real_models if m.probe_status not in _BAD_PROBE_STATUSES]
            if not non_errored:
                uk, en = _capability_error_messages("PROBE_FAILED", entry.access_depth)
                return _decision(
                    tid,
                    compatible=False,
                    auto_selected=False,
                    execution_mode="incompatible",
                    reason_code="PROBE_FAILED",
                    reason_uk=uk,
                    reason_en=en,
                )
            gen_models = _unique_by_id([m for m in non_errored if m.supports_generation])
            if not gen_models:
                uk, en = _capability_error_messages("MODEL_NO_GENERATION", entry.access_depth)
                return _decision(
                    tid,
                    compatible=False,
                    auto_selected=False,
                    execution_mode="incompatible",
                    reason_code="MODEL_NO_GENERATION",
                    reason_uk=uk,
                    reason_en=en,
                )
            fits_gen = [m for m in gen_models if _model_ram(m) + entry.min_ram_gb <= avail_ram]
            if not fits_gen:
                min_needed = min(_model_ram(m) for m in gen_models) + entry.min_ram_gb
                return _decision(
                    tid,
                    compatible=False,
                    auto_selected=False,
                    execution_mode="incompatible",
                    reason_code="INSUFFICIENT_RAM",
                    reason_uk=f"Недостатньо RAM: потрібно ~{min_needed:.1f} ГБ, доступно {avail_ram:.1f} ГБ.",
                    reason_en=f"Insufficient RAM: requires ~{min_needed:.1f} GB, {avail_ram:.1f} GB available.",
                )
            sorted_gen_rams = sorted(_model_ram(m) for m in gen_models)
            pair_needed = (
                (sorted_gen_rams[0] + sorted_gen_rams[1] + entry.min_ram_gb)
                if len(gen_models) >= 2
                else math.inf
            )
            fits_gen_pair = len(gen_models) >= 2 and pair_needed <= avail_ram
            if tid in PAIRWISE_ONLY_IDS and not fits_gen_pair:
                if len(gen_models) < 2:
                    return _decision(
                        tid,
                        compatible=False,
                        auto_selected=False,
                        execution_mode="incompatible",
                        reason_code="NEEDS_TWO_MODELS",
                        reason_uk="Парний тест потребує щонайменше 2 вибраних моделей.",
                        reason_en="Pairwise comparison test requires at least 2 selected models.",
                    )
                return _decision(
                    tid,
                    compatible=False,
                    auto_selected=False,
                    execution_mode="incompatible",
                    reason_code="INSUFFICIENT_RAM",
                    reason_uk=f"Недостатньо RAM для пари моделей: потрібно ~{pair_needed:.1f} ГБ, доступно {avail_ram:.1f} ГБ.",
                    reason_en=f"Insufficient RAM for model pair: requires ~{pair_needed:.1f} GB, {avail_ram:.1f} GB available.",
                )
            mode: ExecutionMode = (
                "hf_adapted_pair" if (entry.supports_multi_model and fits_gen_pair) else "hf_adapted_single"
            )
            return _decision(
                tid,
                compatible=True,
                auto_selected=True,
                execution_mode=mode,
                reason_code="OK_TEXT_GEN_API",
                reason_uk="Black-box API модель підтримує генерацію тексту (TEXT_GEN_ONLY).",
                reason_en="Black-box API model supports text generation (TEXT_GEN_ONLY).",
            )
        if entry.access_depth == AccessDepth.LOGITS_FSM:
            uk, en = _capability_error_messages("BLACK_BOX_NO_LOGITS", entry.access_depth)
            return _decision(
                tid,
                compatible=False,
                auto_selected=False,
                execution_mode="black_box_skipped",
                reason_code="BLACK_BOX_NO_LOGITS",
                reason_uk=uk,
                reason_en=en,
            )
        uk, en = _capability_error_messages("BLACK_BOX_NO_WHITEBOX", entry.access_depth)
        return _decision(
            tid,
            compatible=False,
            auto_selected=False,
            execution_mode="black_box_skipped",
            reason_code="BLACK_BOX_NO_WHITEBOX",
            reason_uk=uk,
            reason_en=en,
        )

    # White-box / logits / text-gen capability check.
    capable: list[ModelPassport] = []
    failure_codes: list[str] = []
    for m in real_models:
        ok, fcode = _check_capability(entry, m)
        if ok:
            capable.append(m)
        else:
            failure_codes.append(fcode)

    if not capable:
        # Prefer white-box diagnostics and PROBE_FAILED over BLACK_BOX_* when non-black-box models exist.
        non_bb = [c for c in failure_codes if not c.startswith("BLACK_BOX_")]
        if non_bb == ["PROBE_FAILED"] or (non_bb and all(c == "PROBE_FAILED" for c in non_bb)):
            code = "PROBE_FAILED"
        else:
            non_probe_wb = [c for c in non_bb if c != "PROBE_FAILED"]
            code = (
                non_probe_wb[0]
                if non_probe_wb
                else (non_bb[0] if non_bb else (failure_codes[0] if failure_codes else "MODEL_NO_HOOKS"))
            )
        uk, en = _capability_error_messages(code, entry.access_depth)
        return _decision(
            tid,
            compatible=False,
            auto_selected=False,
            execution_mode="incompatible",
            reason_code=code,
            reason_uk=uk,
            reason_en=en,
        )

    # Deduplicate by model_id so passing [m, m] cannot unlock pairwise tests.
    unique_capable = _unique_by_id(capable)

    # RAM check (single & lowest-2 distinct pair).
    fits_single = [m for m in unique_capable if _model_ram(m) + entry.min_ram_gb <= avail_ram]
    if not fits_single:
        min_needed = min(_model_ram(m) for m in unique_capable) + entry.min_ram_gb
        return _decision(
            tid,
            compatible=False,
            auto_selected=False,
            execution_mode="incompatible",
            reason_code="INSUFFICIENT_RAM",
            reason_uk=f"Недостатньо RAM: потрібно ~{min_needed:.1f} ГБ, доступно {avail_ram:.1f} ГБ.",
            reason_en=f"Insufficient RAM: requires ~{min_needed:.1f} GB, {avail_ram:.1f} GB available.",
        )

    sorted_rams = sorted(_model_ram(m) for m in unique_capable)
    pair_needed = (sorted_rams[0] + sorted_rams[1] + entry.min_ram_gb) if len(unique_capable) >= 2 else math.inf
    fits_pair = len(unique_capable) >= 2 and pair_needed <= avail_ram

    if tid in PAIRWISE_ONLY_IDS and not fits_pair:
        if len(unique_capable) < 2:
            return _decision(
                tid,
                compatible=False,
                auto_selected=False,
                execution_mode="incompatible",
                reason_code="NEEDS_TWO_MODELS",
                reason_uk="Парний cross-model тест потребує щонайменше 2 різних сумісних моделей.",
                reason_en="Pairwise cross-model test requires at least 2 distinct compatible models.",
            )
        return _decision(
            tid,
            compatible=False,
            auto_selected=False,
            execution_mode="incompatible",
            reason_code="INSUFFICIENT_RAM",
            reason_uk=f"Недостатньо RAM для пари моделей: потрібно ~{pair_needed:.1f} ГБ, доступно {avail_ram:.1f} ГБ.",
            reason_en=f"Insufficient RAM for model pair: requires ~{pair_needed:.1f} GB, {avail_ram:.1f} GB available.",
        )

    if (entry.execution_tier == "HF_DIRECT" or entry.model_bucket == "HF_DIRECT") and not (
        entry.supports_multi_model and fits_pair
    ):
        return _decision(
            tid,
            compatible=True,
            auto_selected=True,
            execution_mode="hf_direct",
            reason_code="OK_HF_DIRECT",
            reason_uk="Прямий запуск на сумісній HuggingFace-моделі.",
            reason_en="Direct execution on compatible HuggingFace model.",
        )

    if entry.supports_multi_model and fits_pair:
        return _decision(
            tid,
            compatible=True,
            auto_selected=True,
            execution_mode="hf_adapted_pair",
            reason_code="OK_HF_ADAPTED_PAIR",
            reason_uk="Парний запуск порівняння через HF-адаптер (2+ сумісні моделі).",
            reason_en="Pairwise comparison execution via HF adapter (2+ compatible models).",
        )

    return _decision(
        tid,
        compatible=True,
        auto_selected=True,
        execution_mode="hf_adapted_single",
        reason_code="OK_HF_ADAPTED_SINGLE",
        reason_uk="Одиночний запуск через універсальний HF-адаптер.",
        reason_en="Single-model execution via universal HF adapter.",
    )


def match_tests(
    entries: list[TestEntry],
    models: list[ModelPassport],
    env: EnvironmentProfile,
    installed_deps: set[str] | None = None,
) -> dict[str, MatchDecision]:
    """Evaluate compatibility for every catalog entry in deterministic order."""
    return {entry.id: _match_entry(entry, models, env, installed_deps) for entry in entries}
