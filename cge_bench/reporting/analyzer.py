"""Bilingual (uk/en) automated comparative analysis and conclusion generator."""

from __future__ import annotations

from typing import Any

from cge_bench.catalog.registry_data import CAVEAT_DESCRIPTIONS
from cge_bench.schemas import BenchmarkRun, ExecutionStatus, ScientificVerdict

_POSITIVE = frozenset({ScientificVerdict.POSITIVE_SUPPORTED, ScientificVerdict.POSITIVE_PASS})
_NEGATIVE = frozenset({ScientificVerdict.NEGATIVE_FALSIFIED, ScientificVerdict.NEGATIVE_FAIL})


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _model_rows(run: BenchmarkRun) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for m in run.models:
        m_res = [r for r in run.results if r.model_id == m.model_id or m.model_id in r.compared_model_ids]
        passed = sum(1 for r in m_res if r.execution_status == ExecutionStatus.PASSED)
        positive = sum(1 for r in m_res if r.scientific_verdict in _POSITIVE)
        negative = sum(1 for r in m_res if r.scientific_verdict in _NEGATIVE)
        tps_vals: list[float] = []
        lat_vals: list[float] = []
        ent_vals: list[float] = []
        aniso_vals: list[float] = []
        int8_vals: list[float] = []
        for r in m_res:
            metrics = r.metrics if isinstance(r.metrics, dict) else {}
            per_model = metrics.get("per_model")
            pm = (
                per_model.get(m.model_id)
                if isinstance(per_model, dict) and isinstance(per_model.get(m.model_id), dict)
                else None
            )
            solo_legacy = pm is None and r.model_id == m.model_id and not r.compared_model_ids

            if pm is not None:
                if _is_num(pm.get("throughput_tok_s")):
                    tps_vals.append(float(pm["throughput_tok_s"]))
                if _is_num(pm.get("mean_entropy")):
                    ent_vals.append(float(pm["mean_entropy"]))
                if _is_num(pm.get("hidden_anisotropy")):
                    aniso_vals.append(float(pm["hidden_anisotropy"]))
                if _is_num(pm.get("int8_logit_cosine")):
                    int8_vals.append(float(pm["int8_logit_cosine"]))
                if _is_num(pm.get("latency_sec")):
                    lat_vals.append(float(pm["latency_sec"]))
                elif _is_num(pm.get("load_sec")) or _is_num(pm.get("forward_sec")):
                    pm_lat = (
                        (float(pm["load_sec"]) if _is_num(pm.get("load_sec")) else 0.0)
                        + (float(pm["forward_sec"]) if _is_num(pm.get("forward_sec")) else 0.0)
                    )
                    lat_vals.append(pm_lat)
                elif r.latency_sec >= 0:
                    lat_vals.append(float(r.latency_sec))
            else:
                if solo_legacy:
                    if _is_num(metrics.get("throughput_tok_s")):
                        tps_vals.append(float(metrics["throughput_tok_s"]))
                    if _is_num(metrics.get("mean_entropy")):
                        ent_vals.append(float(metrics["mean_entropy"]))
                    if _is_num(metrics.get("hidden_anisotropy")):
                        aniso_vals.append(float(metrics["hidden_anisotropy"]))
                    if _is_num(metrics.get("int8_logit_cosine")):
                        int8_vals.append(float(metrics["int8_logit_cosine"]))
                if r.latency_sec >= 0:
                    lat_vals.append(float(r.latency_sec))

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
                "mean_entropy": round(sum(ent_vals) / len(ent_vals), 5) if ent_vals else None,
                "hidden_anisotropy": round(sum(aniso_vals) / len(aniso_vals), 5) if aniso_vals else None,
                "int8_logit_cosine": round(sum(int8_vals) / len(int8_vals), 6) if int8_vals else None,
            }
        )
    return rows


def _build_head_to_head(model_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if len(model_rows) < 2:
        return None
    a, b = model_rows[0], model_rows[1]
    tps_a, tps_b = a.get("avg_throughput_tok_s"), b.get("avg_throughput_tok_s")
    ent_a, ent_b = a.get("mean_entropy"), b.get("mean_entropy")
    aniso_a, aniso_b = a.get("hidden_anisotropy"), b.get("hidden_anisotropy")
    int8_a, int8_b = a.get("int8_logit_cosine"), b.get("int8_logit_cosine")
    return {
        "model_a_id": a["model_id"],
        "model_a_name": a["display_name"],
        "model_b_id": b["model_id"],
        "model_b_name": b["display_name"],
        "passed_delta": int(b["passed"]) - int(a["passed"]),
        "positive_delta": int(b["positive"]) - int(a["positive"]),
        "negative_delta": int(b["negative"]) - int(a["negative"]),
        "latency_delta_sec": round(float(b["avg_latency_sec"]) - float(a["avg_latency_sec"]), 3),
        "throughput_ratio_b_over_a": (
            round(float(tps_b) / float(tps_a), 4)
            if _is_num(tps_a) and _is_num(tps_b) and float(tps_a) > 0
            else None
        ),
        "mean_entropy_delta": (
            round(float(ent_b) - float(ent_a), 5)
            if _is_num(ent_a) and _is_num(ent_b)
            else None
        ),
        "anisotropy_delta": (
            round(float(aniso_b) - float(aniso_a), 5)
            if _is_num(aniso_a) and _is_num(aniso_b)
            else None
        ),
        "int8_cosine_delta": (
            round(float(int8_b) - float(int8_a), 6)
            if _is_num(int8_a) and _is_num(int8_b)
            else None
        ),
    }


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

    # Collect caveats honestly (CAVEAT_DESCRIPTIONS stores (uk, en) tuples, with dict fallback)
    seen_caveats: dict[str, str] = {}
    for r in run.results:
        for code in r.caveat_codes:
            if code in seen_caveats:
                continue
            desc = CAVEAT_DESCRIPTIONS.get(code)
            if isinstance(desc, (tuple, list)) and len(desc) >= 2:
                seen_caveats[code] = str(desc[0] if is_uk else desc[1])
            elif isinstance(desc, dict):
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

    model_rows = _model_rows(run)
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
        "model_comparison": model_rows,
        "head_to_head": _build_head_to_head(model_rows),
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
