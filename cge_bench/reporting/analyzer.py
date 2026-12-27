"""Bilingual (uk/en) automated comparative analysis and conclusion generator."""

from __future__ import annotations

from typing import Any

from cge_bench.catalog.registry_data import CAVEAT_DESCRIPTIONS
from cge_bench.schemas import BenchmarkRun, ExecutionStatus, ScientificVerdict

_POSITIVE = frozenset({ScientificVerdict.POSITIVE_SUPPORTED, ScientificVerdict.POSITIVE_PASS})
_NEGATIVE = frozenset({ScientificVerdict.NEGATIVE_FALSIFIED, ScientificVerdict.NEGATIVE_FAIL})


def _model_rows(run: BenchmarkRun) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for m in run.models:
        m_res = [r for r in run.results if r.model_id == m.model_id or m.model_id in r.compared_model_ids]
        passed = sum(1 for r in m_res if r.execution_status == ExecutionStatus.PASSED)
        positive = sum(1 for r in m_res if r.scientific_verdict in _POSITIVE)
        negative = sum(1 for r in m_res if r.scientific_verdict in _NEGATIVE)
        tps_vals = [float(r.metrics["throughput_tok_s"]) for r in m_res if isinstance(r.metrics.get("throughput_tok_s"), (int, float))]
        lat_vals = [float(r.latency_sec) for r in m_res if r.latency_sec >= 0]
        rows.append(
            {
                "model_id": m.model_id,
                "display_name": m.display_name,
                "arch_class": m.arch_class or "unknown",
                "block_accessor": m.block_accessor or "n/a",
                "black_box_only": m.black_box_only,
                "tests_count": len(m_res),
                "passed": passed,
                "positive": positive,
                "negative": negative,
                "avg_latency_sec": round(sum(lat_vals) / len(lat_vals), 3) if lat_vals else 0.0,
                "avg_throughput_tok_s": round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else None,
            }
        )
    return rows


def generate_analysis(run: BenchmarkRun, lang: str = "uk") -> dict[str, Any]:
    """Produce a structured, honest two-axis analytical conclusion in ``uk`` or ``en``."""
    is_uk = lang.lower().startswith("uk")
    s = run.summary or {}
    total = int(s.get("total_tests", len(run.results)))
    passed = int(s.get("execution_passed", sum(1 for r in run.results if r.execution_status == ExecutionStatus.PASSED)))
    failed = int(s.get("execution_failed", 0))
    errors = int(s.get("execution_error", 0))
    timeouts = int(s.get("execution_timeout", 0))
    skipped = int(s.get("execution_skipped", 0))
    positive = int(s.get("scientific_positive", sum(1 for r in run.results if r.scientific_verdict in _POSITIVE)))
    inconclusive = int(s.get("scientific_inconclusive", 0))
    negative = int(s.get("scientific_negative", sum(1 for r in run.results if r.scientific_verdict in _NEGATIVE)))
    recorded = int(s.get("scientific_recorded", 0))
    contract_ok = int(s.get("scientific_contract_verified", 0))
    stub_cnt = int(s.get("scientific_stub_excluded", 0))
    oracle_cnt = int(s.get("scientific_oracle_ceiling", 0))
    pass_pct = float(s.get("pass_rate_pct", round((passed / total) * 100.0, 1) if total else 0.0))
    pos_pct = float(s.get("positive_rate_pct", round((positive / total) * 100.0, 1) if total else 0.0))

    model_names = [m.display_name for m in run.models]
    model_str = ", ".join(model_names) if model_names else ("NO_LLM / інфраструктурні тести" if is_uk else "NO_LLM / infrastructure suites")

    if is_uk:
        exec_summary = (
            f"Запуск {run.run_id} ({run.mode}, {run.device}) для [{model_str}] завершено зі статусом «{run.status}». "
            f"Виконано успішно (вісь запуску PASSED): {passed}/{total} ({pass_pct}%), "
            f"науково позитивних вердиктів (POSITIVE): {positive}/{total} ({pos_pct}%), "
            f"перевірено контрактів (CONTRACT_VERIFIED): {contract_ok}, "
            f"записано без порогу (RECORDED_NO_THRESHOLD): {recorded}, "
            f"невизначених (INCONCLUSIVE): {inconclusive}, "
            f"негативних/спростованих (NEGATIVE): {negative}, "
            f"виключено заглушок (STUB_EXCLUDED): {stub_cnt}. "
            f"Збоїв/помилок/таймаутів: {failed + errors + timeouts}, пропусків: {skipped}."
        )
    else:
        exec_summary = (
            f"Run {run.run_id} ({run.mode}, {run.device}) for [{model_str}] finished with status '{run.status}'. "
            f"Execution axis PASSED: {passed}/{total} ({pass_pct}%), "
            f"scientific POSITIVE verdicts: {positive}/{total} ({pos_pct}%), "
            f"CONTRACT_VERIFIED: {contract_ok}, "
            f"RECORDED_NO_THRESHOLD: {recorded}, "
            f"INCONCLUSIVE: {inconclusive}, "
            f"NEGATIVE/FALSIFIED: {negative}, "
            f"STUB_EXCLUDED: {stub_cnt}. "
            f"Failures/errors/timeouts: {failed + errors + timeouts}, skipped: {skipped}."
        )

    # Collect caveats honestly
    seen_caveats: dict[str, str] = {}
    for r in run.results:
        for code in r.caveat_codes:
            if code in seen_caveats:
                continue
            desc = CAVEAT_DESCRIPTIONS.get(code)
            if isinstance(desc, dict):
                seen_caveats[code] = str(desc.get("uk" if is_uk else "en") or code)
            elif code == "HF_ADAPTED_NON_CANONICAL":
                seen_caveats[code] = (
                    "HF-адаптований геометричний зонд (UniversalModelAdapter) — не підміняє канонічні результати GuppyLM/MorbLM."
                    if is_uk
                    else "HF-adapted geometric probe (UniversalModelAdapter) — does not replace canonical GuppyLM/MorbLM results."
                )
            else:
                seen_caveats[code] = code

    caveats = [{"code": c, "note": n} for c, n in sorted(seen_caveats.items())]

    negative_findings = [
        {
            "test_id": r.test_id,
            "execution_status": r.execution_status.value,
            "scientific_verdict": r.scientific_verdict.value,
            "verdict_raw": r.verdict_raw,
            "reason": r.reason or "",
        }
        for r in run.results
        if r.scientific_verdict in _NEGATIVE
        or r.scientific_verdict in (ScientificVerdict.INCONCLUSIVE, ScientificVerdict.ORACLE_CEILING_ONLY)
        or r.execution_status in (ExecutionStatus.FAILED, ExecutionStatus.ERROR, ExecutionStatus.TIMEOUT)
    ]

    recommendations: list[str] = []
    if failed + errors + timeouts > 0:
        recommendations.append(
            "Перевірте stderr/логи тестів зі статусом FAILED, ERROR або TIMEOUT у таблиці результатів."
            if is_uk
            else "Inspect stderr/logs for tests marked FAILED, ERROR, or TIMEOUT in the results table."
        )
    if skipped > 0:
        recommendations.append(
            "Для запуску пропущених white-box/GuppyLM тестів підключіть локальні чекпойнти або встановіть CGE_DATA_DIR."
            if is_uk
            else "To unlock skipped white-box/GuppyLM suites, attach local checkpoints or configure CGE_DATA_DIR."
        )
    if stub_cnt > 0:
        recommendations.append(
            "Тести-заглушки (STUB_EXCLUDED) чесно виключено з позитивної статистики — не враховуйте їх у порівняльному рейтингу."
            if is_uk
            else "Stub entries (STUB_EXCLUDED) are honestly excluded from positive metrics — keep them out of model rankings."
        )
    if oracle_cnt > 0:
        recommendations.append(
            "Результати ORACLE_CEILING_ONLY показують верхню межу з еталонними даними і не є автономним підтвердженням."
            if is_uk
            else "ORACLE_CEILING_ONLY results reflect upper-bound gold access and must not be read as standalone confirmation."
        )
    if len(run.models) >= 2:
        recommendations.append(
            "Порівняйте метрики пропускної здатності, анізотропії прихованих станів та стабільності INT8 у графіку порівняння."
            if is_uk
            else "Compare throughput, hidden-state anisotropy, and INT8 rounding stability side-by-side in the comparison chart."
        )
    elif not run.models:
        recommendations.append(
            "Оберіть одну або кілька локальних чи HuggingFace LLM у Вікні 1 (#models), щоб запустити адаптовані геометричні тести."
            if is_uk
            else "Select one or more local/HuggingFace LLMs in Window 1 (#models) to run adapted geometric probes."
        )
    if negative > 0:
        recommendations.append(
            "Зафіксовано спростовані/негативні результати — збережіть їх у публічному звіті для наукової відтворюваності."
            if is_uk
            else "Falsified/negative outcomes were observed — preserve them in the report for scientific reproducibility."
        )
    if not recommendations:
        recommendations.append(
            "Результати відтворювані й закріплені SHA-256 маніфестом. Експортуйте JSON/MD/HTML або завантажте на benchmark-results (тільки власник)."
            if is_uk
            else "Results are reproducible and anchored by SHA-256 manifest. Export JSON/MD/HTML or upload to benchmark-results (owner only)."
        )

    return {
        "lang": "uk" if is_uk else "en",
        "run_id": run.run_id,
        "executive_summary": exec_summary,
        "headline_metrics": {
            "total": total,
            "passed": passed,
            "positive": positive,
            "contract_verified": contract_ok,
            "recorded_no_threshold": recorded,
            "inconclusive": inconclusive,
            "negative": negative,
            "oracle_ceiling_only": oracle_cnt,
            "stub_excluded": stub_cnt,
            "failed_or_error": failed + errors + timeouts,
            "skipped": skipped,
            "pass_rate_pct": pass_pct,
            "positive_rate_pct": pos_pct,
        },
        "model_comparison": _model_rows(run),
        "family_breakdown": s.get("by_family", {}),
        "caveats": caveats,
        "negative_findings": negative_findings,
        "recommendations": recommendations,
        "provenance": {
            "repo_version": run.repo_version,
            "repo_commit": run.repo_commit,
            "manifest_sha256": run.manifest_sha256,
            "cpu_model": run.environment.cpu_model,
            "cpu_cores": run.environment.cpu_cores,
            "ram_total_gb": run.environment.ram_total_gb,
            "has_gpu": run.environment.has_gpu,
        },
    }
