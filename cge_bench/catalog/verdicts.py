"""Two-axis verdict extractor for all CGE-Studio benchmark & suite schemas.

Separates Axis 1 (``ExecutionStatus``: did the process run cleanly?) from
Axis 2 (``ScientificVerdict``: what did the test scientifically conclude?).
Never fabricates thresholds for ``NO_EXPLICIT_VERDICT`` scripts and never
shadows top-level verdicts with nested diagnostic fields.
"""

from __future__ import annotations

import json
import re
from typing import Any

from cge_bench.schemas import ExecutionStatus, ScientificVerdict, TestEntry

_OOM_MARKERS = ("MemoryError", "CUDA out of memory", "OutOfMemoryError")
_ERROR_MARKERS = ("Traceback (most recent call last):", "ImportError", "ModuleNotFoundError", "FileNotFoundError")

_UA_STATUS_MAP: dict[str, tuple[ScientificVerdict, str]] = {
    "Універсально підтверджена": (ScientificVerdict.POSITIVE_SUPPORTED, "universal_supported"),
    "Підтверджена локально": (ScientificVerdict.POSITIVE_SUPPORTED, "local_supported"),
    "Кандидат на універсальність": (ScientificVerdict.POSITIVE_SUPPORTED, "candidate_universal"),
    "Спростована": (ScientificVerdict.NEGATIVE_FALSIFIED, "falsified"),
    "Невизначена": (ScientificVerdict.INCONCLUSIVE, "inconclusive"),
    "В роботі": (ScientificVerdict.INCONCLUSIVE, "in_progress"),
    "Нова": (ScientificVerdict.INCONCLUSIVE, "new"),
}

# Pattern A: **Статус ...:** **`<verdict>`** (handles a_verify, b_cross_arch, b4_2a, b4_2b, b4_4, b4_5, c1, c2, c3)
_UA_PAT_A = re.compile(r"\*\*(?:Підсумковий\s+)?[Сс]татус[^*\n]{0,140}:?\*\*:?\s*\*\*`([^`]+)`\*\*")
# Pattern A2: ## Підсумковий статус гіпотези `HYP-V13-004`: **`<verdict>`** (stage_b3)
_UA_PAT_A2 = re.compile(r"##\s*Підсумковий статус гіпотези\s+`([^`]+)`:\s*\*\*`([^`]+)`\*\*")
# Pattern B: - **`HYP-V13-001A`** (...): **`<verdict>`** (stage_b1; allows colons inside parenthetical descriptions)
_UA_PAT_B = re.compile(r"-\s*\*\*`(HYP-[A-Z0-9-]+)`\*\*[^\n]*?:\s*\*\*`([^`]+)`\*\*")
# Pattern C: `HYP-V13-007` = `<verdict>` (stage_b4_3)
_UA_PAT_C = re.compile(r"`(HYP-[A-Z0-9-]+)`(?:\s*\([^)]*\))?\s*=\s*`([^`]+)`")

_MD_TABLE_PASS_RE = re.compile(r"\|\s*`?\s*✅\s*PASS\s*`?\s*\|")
_MD_TABLE_FAIL_RE = re.compile(r"\|\s*`?\s*❌\s*FAIL\s*`?\s*\|")
_MD_SUMMARY_RE = re.compile(r"\*\*Підсумок:\*\*\s*\*\*`(\d+/\d+\s+(?:PASS|FAIL))`\*\*")
_PYTEST_SUMMARY_RE = re.compile(r"\b\d+\s+(?:passed|failed|skipped|error|errors|deselected|xfailed|xpassed)\b")

_ORACLE_CAVEATS = frozenset({"ORACLE_CEILING", "STAGE29_ORACLE_CEILING", "ORACLE_CEILING_AUDIT"})


def _has_oracle_caveat(entry: TestEntry) -> bool:
    return bool(_ORACLE_CAVEATS.intersection(entry.caveat_codes))


def _has_oracle_ceiling_payload(payload: dict[str, Any]) -> bool:
    if payload.get("oracle_ceiling") is True:
        return True
    if str(payload.get("regime", "")).strip().lower() == "oracle_ceiling":
        return True
    top_oc = payload.get("oracle_ceiling")
    if isinstance(top_oc, dict) and top_oc.get("verdict") == "ORACLE_CEILING_ONLY":
        return True
    models = payload.get("models")
    if isinstance(models, dict):
        for model_data in models.values():
            if not isinstance(model_data, dict):
                continue
            oc = model_data.get("oracle_ceiling")
            if isinstance(oc, dict) and oc.get("verdict") == "ORACLE_CEILING_ONLY":
                return True
    elif isinstance(models, list):
        for model_data in models:
            if not isinstance(model_data, dict):
                continue
            oc = model_data.get("oracle_ceiling")
            if isinstance(oc, dict) and oc.get("verdict") == "ORACLE_CEILING_ONLY":
                return True
    return False


def _calibration_failed_count(obj: dict[str, Any]) -> int:
    """Count calibration failures on a dict (guards bool-as-int; handles Stage28A & FGL08)."""
    total = 0
    raw_cnt = obj.get("calibration_failed_count")
    if isinstance(raw_cnt, int) and not isinstance(raw_cnt, bool) and raw_cnt > 0:
        total = max(total, raw_cnt)
    if obj.get("calibration_status") == "CALIBRATION_FAILED":
        total = max(total, 1)
    draws = obj.get("telemetry_draws")
    if isinstance(draws, list):
        draw_fails = sum(
            1
            for d in draws
            if isinstance(d, dict) and d.get("calibration_status") == "CALIBRATION_FAILED"
        )
        if draw_fails > 0:
            total = max(total, draw_fails)
    return total


def _mode_calibration_failures(mode_data: dict[str, Any]) -> int:
    """Count calibration failures inside one FGL-08 mode without double-counting."""
    direct = _calibration_failed_count(mode_data)
    summary_mean = mode_data.get("summary_mean")
    summary_fails = _calibration_failed_count(summary_mean) if isinstance(summary_mean, dict) else 0

    seed_fails = 0
    per_seed = mode_data.get("per_seed")
    seed_iter = (
        per_seed.values()
        if isinstance(per_seed, dict)
        else (per_seed if isinstance(per_seed, list) else ())
    )
    for seed_data in seed_iter:
        if not isinstance(seed_data, dict):
            continue
        seed_direct = _calibration_failed_count(seed_data)
        pos_neg = sum(
            _calibration_failed_count(seed_data[arm])
            for arm in ("pos", "neg")
            if isinstance(seed_data.get(arm), dict)
        )
        seed_fails += max(seed_direct, pos_neg)

    return max(direct, summary_fails, seed_fails)


def _top_level_calibration_failures(payload: dict[str, Any]) -> int:
    top_total = _calibration_failed_count(payload)
    mode_total = 0
    modes = payload.get("modes")
    mode_iter = (
        modes.values()
        if isinstance(modes, dict)
        else (modes if isinstance(modes, list) else ())
    )
    for mode_data in mode_iter:
        if isinstance(mode_data, dict):
            mode_total += _mode_calibration_failures(mode_data)
    return max(top_total, mode_total)


def _pick_md_text(md_text: str | None, stdout: str) -> str:
    return md_text if (md_text and md_text.strip()) else stdout


def _extract_pytest_summary(stdout: str, default: str = "PASSED") -> str:
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if _PYTEST_SUMMARY_RE.search(ln):
            return ln.strip("= ")[:200]
    return default


def _parse_md_pass_fail(
    text: str,
    schema_prefix: str,
    exit_status: ExecutionStatus,
) -> tuple[ExecutionStatus, ScientificVerdict, str | None, str, bool]:
    pass_count = len(_MD_TABLE_PASS_RE.findall(text))
    fail_count = len(_MD_TABLE_FAIL_RE.findall(text))
    if pass_count == 0 and fail_count == 0:
        pass_count = len(re.findall(r"\|\s*`?\s*PASS\s*`?\s*\|", text))
        fail_count = len(re.findall(r"\|\s*`?\s*FAIL\s*`?\s*\|", text))
    summary_m = _MD_SUMMARY_RE.search(text)
    summary_str = summary_m.group(1) if summary_m else None

    total = pass_count + fail_count
    if fail_count > 0:
        raw = f"{pass_count}/{total} PASS ({fail_count} FAIL)"
        if summary_str:
            raw = f"{summary_str} [{raw}]"
        return (exit_status, ScientificVerdict.NEGATIVE_FAIL, raw, f"{schema_prefix}:table_fail", False)
    if pass_count > 0:
        raw = summary_str or f"{pass_count}/{pass_count} PASS"
        return (exit_status, ScientificVerdict.POSITIVE_PASS, raw, f"{schema_prefix}:table_all_pass", False)
    if summary_str:
        if "FAIL" in summary_str:
            return (exit_status, ScientificVerdict.NEGATIVE_FAIL, summary_str, f"{schema_prefix}:summary_fail", False)
        return (exit_status, ScientificVerdict.POSITIVE_PASS, summary_str, f"{schema_prefix}:summary_pass", False)
    return (ExecutionStatus.ERROR, ScientificVerdict.NOT_APPLICABLE, "NO_TABLE_ROWS", f"{schema_prefix}:unparsed", False)


def _extract_md_ua_hypothesis(
    text: str,
) -> tuple[ExecutionStatus, ScientificVerdict, str | None, str, bool]:
    found: list[tuple[str | None, str, ScientificVerdict, str]] = []
    for line in text.splitlines():
        matched_line = False
        m_a2 = _UA_PAT_A2.search(line)
        if m_a2:
            hyp_id, val = m_a2.group(1).strip(), m_a2.group(2).strip()
            if val in _UA_STATUS_MAP:
                sv, slug = _UA_STATUS_MAP[val]
                found.append((hyp_id, val, sv, slug))
                matched_line = True
        if not matched_line:
            m_b = _UA_PAT_B.search(line)
            if m_b:
                hyp_id, val = m_b.group(1).strip(), m_b.group(2).strip()
                if val in _UA_STATUS_MAP:
                    sv, slug = _UA_STATUS_MAP[val]
                    found.append((hyp_id, val, sv, slug))
                    matched_line = True
        if not matched_line:
            for m_a in _UA_PAT_A.finditer(line):
                val = m_a.group(1).strip()
                if val in _UA_STATUS_MAP:
                    sv, slug = _UA_STATUS_MAP[val]
                    hyp_m = re.search(r"`(HYP-[A-Z0-9-]+)`", m_a.group(0))
                    found.append((hyp_m.group(1) if hyp_m else None, val, sv, slug))
                    matched_line = True
        if not matched_line:
            for m_c in _UA_PAT_C.finditer(line):
                hyp_id, val = m_c.group(1).strip(), m_c.group(2).strip()
                if val in _UA_STATUS_MAP:
                    sv, slug = _UA_STATUS_MAP[val]
                    found.append((hyp_id, val, sv, slug))

    if not found:
        plain_re = re.compile(r"(?:Підсумковий\s+)?[Сс]татус[^:\n]{0,100}:\s*([^\n]+)")
        for line in text.splitlines():
            m_plain = plain_re.search(line)
            if m_plain:
                val = m_plain.group(1).strip().strip("*` ")
                if val in _UA_STATUS_MAP:
                    sv, slug = _UA_STATUS_MAP[val]
                    found.append((None, val, sv, slug))

    if not found:
        return (ExecutionStatus.ERROR, ScientificVerdict.NOT_APPLICABLE, "UNPARSED_MD_HYPOTHESIS", "md_ua_hypothesis:unparsed", False)

    verdict_raw = "; ".join(f"{h}={v}" if h else v for h, v, _, _ in found)
    if len(found) == 1:
        _, _, sv, slug = found[0]
        return (ExecutionStatus.PASSED, sv, verdict_raw, f"md_ua_hypothesis:{slug}", False)

    verdicts = {item[2] for item in found}
    if verdicts == {ScientificVerdict.POSITIVE_SUPPORTED}:
        return (ExecutionStatus.PASSED, ScientificVerdict.POSITIVE_SUPPORTED, verdict_raw, "md_ua_hypothesis:multi_all_supported", False)
    if verdicts == {ScientificVerdict.NEGATIVE_FALSIFIED}:
        return (ExecutionStatus.PASSED, ScientificVerdict.NEGATIVE_FALSIFIED, verdict_raw, "md_ua_hypothesis:multi_all_falsified", False)
    if verdicts == {ScientificVerdict.INCONCLUSIVE}:
        return (ExecutionStatus.PASSED, ScientificVerdict.INCONCLUSIVE, verdict_raw, "md_ua_hypothesis:multi_all_inconclusive", False)
    if ScientificVerdict.POSITIVE_SUPPORTED in verdicts:
        return (ExecutionStatus.PASSED, ScientificVerdict.PARTIAL, verdict_raw, "md_ua_hypothesis:multi_partial", False)
    # Mix of NEGATIVE_FALSIFIED and INCONCLUSIVE (0 supported): surface falsified claim conservatively
    return (ExecutionStatus.PASSED, ScientificVerdict.NEGATIVE_FALSIFIED, verdict_raw, "md_ua_hypothesis:multi_falsified_and_inconclusive", False)


def _extract_json_3state(
    entry: TestEntry,
    payload: dict[str, Any],
    *,
    hardcoded: bool = False,
) -> tuple[ExecutionStatus, ScientificVerdict, str | None, str, bool]:
    raw_v = payload.get("overall_verdict")
    oracle_flag = _has_oracle_caveat(entry) or _has_oracle_ceiling_payload(payload)
    rule_base = "json_hardcoded_3state:caveat_hardcoded" if hardcoded else "json_3state"

    if not isinstance(raw_v, str) or not raw_v.strip():
        return (ExecutionStatus.ERROR, ScientificVerdict.NOT_APPLICABLE, "MISSING_OVERALL_VERDICT", f"{rule_base}:missing", oracle_flag)

    norm = raw_v.strip().upper()
    mapping = {
        "SUPPORTED": ScientificVerdict.POSITIVE_SUPPORTED,
        "INCONCLUSIVE": ScientificVerdict.INCONCLUSIVE,
        "FALSIFIED": ScientificVerdict.NEGATIVE_FALSIFIED,
    }
    if norm not in mapping:
        return (ExecutionStatus.ERROR, ScientificVerdict.NOT_APPLICABLE, raw_v.strip(), f"{rule_base}:unknown_value", oracle_flag)

    sv = mapping[norm]
    verdict_raw = raw_v.strip()
    rule = rule_base if hardcoded else f"{rule_base}:{norm.lower()}"

    cal_fails = _top_level_calibration_failures(payload)
    if cal_fails > 0:
        verdict_raw = f"{verdict_raw} [CALIBRATION_FAILED(n={cal_fails})]"
        if sv == ScientificVerdict.POSITIVE_SUPPORTED:
            sv = ScientificVerdict.INCONCLUSIVE
            rule = f"{rule_base}:calibration_failed"

    if _has_oracle_ceiling_payload(payload) and sv == ScientificVerdict.POSITIVE_SUPPORTED:
        sv = ScientificVerdict.ORACLE_CEILING_ONLY
        rule = f"{rule_base}:oracle_ceiling_only"

    return (ExecutionStatus.PASSED, sv, verdict_raw, rule, oracle_flag)


def _extract_json_pass_fail_partial(
    payload: dict[str, Any],
) -> tuple[ExecutionStatus, ScientificVerdict, str | None, str, bool]:
    raw_v = payload.get("overall_verdict")
    if not isinstance(raw_v, str) or not raw_v.strip():
        return (ExecutionStatus.ERROR, ScientificVerdict.NOT_APPLICABLE, "MISSING_OVERALL_VERDICT", "json_pass_fail_partial:missing", False)
    text = raw_v.strip()
    norm = text.upper()
    if norm == "PASS":
        return (ExecutionStatus.PASSED, ScientificVerdict.POSITIVE_PASS, text, "json_pass_fail_partial:pass", False)
    if norm == "PARTIAL":
        return (ExecutionStatus.PASSED, ScientificVerdict.PARTIAL, text, "json_pass_fail_partial:partial", False)
    if norm == "FAIL" or norm.startswith("FAIL ") or norm.startswith("FAIL("):
        return (ExecutionStatus.PASSED, ScientificVerdict.NEGATIVE_FAIL, text, "json_pass_fail_partial:fail", False)
    return (ExecutionStatus.ERROR, ScientificVerdict.NOT_APPLICABLE, text, "json_pass_fail_partial:unknown_value", False)


def _extract_json_pass_fail(
    payload: dict[str, Any],
) -> tuple[ExecutionStatus, ScientificVerdict, str | None, str, bool]:
    raw_v = payload.get("overall_verdict")
    if not isinstance(raw_v, str) or not raw_v.strip():
        return (ExecutionStatus.ERROR, ScientificVerdict.NOT_APPLICABLE, "MISSING_OVERALL_VERDICT", "json_pass_fail:missing", False)
    text = raw_v.strip()
    norm = text.upper()
    if norm == "PASS":
        return (ExecutionStatus.PASSED, ScientificVerdict.POSITIVE_PASS, text, "json_pass_fail:pass", False)
    if norm == "FAIL" or norm.startswith("FAIL ") or norm.startswith("FAIL("):
        return (ExecutionStatus.PASSED, ScientificVerdict.NEGATIVE_FAIL, text, "json_pass_fail:fail", False)
    return (ExecutionStatus.ERROR, ScientificVerdict.NOT_APPLICABLE, text, "json_pass_fail:unknown_value", False)


def _extract_json_sub_verdict(
    payload: dict[str, Any],
) -> tuple[ExecutionStatus, ScientificVerdict, str | None, str, bool]:
    items: list[tuple[str, str]] = []

    for section in ("asg05_local_to_global", "geo11_matched_kl_causal_transfer", "exp_ab_bidirectional_transfer"):
        sec_obj = payload.get(section)
        if not isinstance(sec_obj, dict):
            continue
        for key, val in sec_obj.items():
            if isinstance(val, dict) and isinstance(val.get("verdict"), str):
                items.append((f"{section}.{key}", val["verdict"].strip()))

    if not items:
        return (ExecutionStatus.ERROR, ScientificVerdict.NOT_APPLICABLE, "MISSING_SUB_VERDICTS", "json_sub_verdict:missing", False)

    pos = 0
    inc = 0
    fals = 0
    for _, v in items:
        vu = v.upper()
        if vu in ("SUPPORTED", "BIDIRECTIONAL_SUPPORTED"):
            pos += 1
        elif vu in ("FALSIFIED_OR_INCONCLUSIVE", "INCONCLUSIVE"):
            inc += 1
        elif vu == "FALSIFIED":
            fals += 1
        else:
            raw = "; ".join(f"{k}={vv}" for k, vv in items)
            return (ExecutionStatus.ERROR, ScientificVerdict.NOT_APPLICABLE, raw, "json_sub_verdict:unknown_value", False)

    verdict_raw = "; ".join(f"{k}={v}" for k, v in items)
    total = len(items)
    if pos == total:
        return (ExecutionStatus.PASSED, ScientificVerdict.POSITIVE_SUPPORTED, verdict_raw, "json_sub_verdict:all_supported", False)
    if inc == total:
        return (ExecutionStatus.PASSED, ScientificVerdict.INCONCLUSIVE, verdict_raw, "json_sub_verdict:all_inconclusive", False)
    if fals == total:
        return (ExecutionStatus.PASSED, ScientificVerdict.NEGATIVE_FALSIFIED, verdict_raw, "json_sub_verdict:all_falsified", False)
    if pos > 0:
        return (ExecutionStatus.PASSED, ScientificVerdict.PARTIAL, verdict_raw, "json_sub_verdict:partial", False)
    # Mix of NEGATIVE_FALSIFIED and INCONCLUSIVE (0 supported): surface falsified claim conservatively.
    return (ExecutionStatus.PASSED, ScientificVerdict.NEGATIVE_FALSIFIED, verdict_raw, "json_sub_verdict:mixed_falsified_and_inconclusive", False)


def _extract_json_sub_verdict_3state(
    payload: dict[str, Any],
) -> tuple[ExecutionStatus, ScientificVerdict, str | None, str, bool]:
    items: list[tuple[str, str]] = []
    top_cal_fail = _calibration_failed_count(payload)
    pair_cal_fail = 0

    # Stage 28A
    pairs = payload.get("pairs")
    if isinstance(pairs, dict):
        for pair_name, pdata in pairs.items():
            if not isinstance(pdata, dict):
                continue
            v = pdata.get("verdict")
            if not isinstance(v, str) and isinstance(pdata.get("verdict_details"), dict):
                v = pdata["verdict_details"].get("verdict")
            if isinstance(v, str):
                cf = _calibration_failed_count(pdata)
                if cf > 0:
                    pair_cal_fail += cf
                    eff = "INCONCLUSIVE" if v.strip().upper() == "SUPPORTED" else v.strip().upper()
                    items.append((f"pairs.{pair_name}", f"{eff}[CALIBRATION_FAILED(n={cf})]"))
                else:
                    items.append((f"pairs.{pair_name}", v.strip().upper()))

    # Stage 28B
    h1 = payload.get("architecture_h1_nl_240")
    if isinstance(h1, dict) and isinstance(h1.get("verdict"), str):
        items.append(("h1_nl_240", h1["verdict"].strip().upper()))
    h2 = payload.get("verbalizer_h2_stratified_random_96")
    if isinstance(h2, dict) and isinstance(h2.get("models"), dict):
        for mname, mdata in h2["models"].items():
            if isinstance(mdata, dict) and isinstance(mdata.get("model_verbalizer_verdict"), str):
                items.append((f"h2_verbalizer.{mname}", mdata["model_verbalizer_verdict"].strip().upper()))

    # Stage 28C
    for section in ("psr_a_intra_model", "psr_b_cross_model_calibration_aligned"):
        sec_obj = payload.get(section)
        if isinstance(sec_obj, dict):
            for key, val in sec_obj.items():
                if isinstance(val, dict) and isinstance(val.get("verdict"), str):
                    items.append((f"{section}.{key}", val["verdict"].strip().upper()))

    if not items:
        return (ExecutionStatus.ERROR, ScientificVerdict.NOT_APPLICABLE, "MISSING_SUB_VERDICTS", "json_sub_verdict_3state:missing", False)

    cal_fail_total = max(top_cal_fail, pair_cal_fail)
    if top_cal_fail > 0:
        items = [
            (
                k,
                f"INCONCLUSIVE[CALIBRATION_FAILED(n={top_cal_fail})]"
                if v.split("[", 1)[0].strip().upper() == "SUPPORTED"
                else (v if "[" in v else f"{v}[CALIBRATION_FAILED(n={top_cal_fail})]"),
            )
            for k, v in items
        ]

    pos = 0
    inc = 0
    fals = 0
    for _, v in items:
        base = v.split("[", 1)[0].strip().upper()
        if base == "SUPPORTED":
            pos += 1
        elif base == "INCONCLUSIVE":
            inc += 1
        elif base == "FALSIFIED":
            fals += 1
        else:
            raw = "; ".join(f"{k}={vv}" for k, vv in items)
            return (ExecutionStatus.ERROR, ScientificVerdict.NOT_APPLICABLE, raw, "json_sub_verdict_3state:unknown_value", False)

    verdict_raw = "; ".join(f"{k}={v}" for k, v in items)
    suffix = ":calibration_failed" if cal_fail_total > 0 else ""
    total = len(items)
    if pos == total:
        return (ExecutionStatus.PASSED, ScientificVerdict.POSITIVE_SUPPORTED, verdict_raw, f"json_sub_verdict_3state:all_supported{suffix}", False)
    if fals == total:
        return (ExecutionStatus.PASSED, ScientificVerdict.NEGATIVE_FALSIFIED, verdict_raw, f"json_sub_verdict_3state:all_falsified{suffix}", False)
    if inc == total:
        return (ExecutionStatus.PASSED, ScientificVerdict.INCONCLUSIVE, verdict_raw, f"json_sub_verdict_3state:all_inconclusive{suffix}", False)
    if pos > 0:
        return (ExecutionStatus.PASSED, ScientificVerdict.PARTIAL, verdict_raw, f"json_sub_verdict_3state:partial{suffix}", False)
    # Mix of NEGATIVE_FALSIFIED and INCONCLUSIVE (0 supported): surface falsified claim conservatively.
    return (ExecutionStatus.PASSED, ScientificVerdict.NEGATIVE_FALSIFIED, verdict_raw, f"json_sub_verdict_3state:mixed_falsified_and_inconclusive{suffix}", False)


def extract_verdict(
    entry: TestEntry,
    exit_code: int | None,
    stdout: str,
    stderr: str,
    json_payload: dict[str, Any] | list[Any] | str | None,
    md_text: str | None,
) -> tuple[ExecutionStatus, ScientificVerdict, str | None, str, bool]:
    """Extract ``(execution_status, scientific_verdict, verdict_raw, verdict_rule, oracle_ceiling_flag)``."""
    stdout = stdout or ""
    stderr = stderr or ""

    # 1. Stub always excluded even when exit_code == 0 and valid JSON is supplied.
    if entry.is_stub or entry.verdict_schema == "STUB_EXCLUDED":
        return (ExecutionStatus.EXCLUDED_STUB, ScientificVerdict.STUB_EXCLUDED, "STUB_EXCLUDED", "stub:excluded", False)

    if exit_code is None or isinstance(exit_code, bool) or not isinstance(exit_code, int):
        return (ExecutionStatus.ERROR, ScientificVerdict.NOT_APPLICABLE, "INVALID_EXIT_CODE", "exit:invalid", False)

    # 2. Signal-based cancellation, timeout, OOM (explicit non-zero signal codes)
    if exit_code in (-15, 143, -2, 130):
        return (ExecutionStatus.CANCELLED, ScientificVerdict.NOT_APPLICABLE, f"CANCELLED (exit={exit_code})", "exit:cancelled", False)
    if exit_code == 124:
        return (ExecutionStatus.TIMEOUT, ScientificVerdict.NOT_APPLICABLE, f"TIMEOUT (exit={exit_code})", "exit:timeout", False)
    if exit_code in (-9, 137):
        return (ExecutionStatus.ERROR, ScientificVerdict.NOT_APPLICABLE, f"OOM (exit={exit_code})", "exit:oom", False)

    # 3. Other non-zero exits (stderr markers/sentinels only trigger when exit_code != 0)
    if exit_code != 0:
        if "CGE_BENCH_CANCELLED" in stderr:
            return (ExecutionStatus.CANCELLED, ScientificVerdict.NOT_APPLICABLE, f"CANCELLED (exit={exit_code})", "exit:cancelled", False)
        if "CGE_BENCH_TIMEOUT" in stderr or "TimeoutExpired" in stderr:
            return (ExecutionStatus.TIMEOUT, ScientificVerdict.NOT_APPLICABLE, f"TIMEOUT (exit={exit_code})", "exit:timeout", False)
        if any(m in stderr for m in _OOM_MARKERS):
            return (ExecutionStatus.ERROR, ScientificVerdict.NOT_APPLICABLE, f"OOM (exit={exit_code})", "exit:oom", False)
        if entry.verdict_schema == "PYTEST_SUITE":
            if exit_code == 1:
                summary = _extract_pytest_summary(stdout, default="PYTEST_FAILED")
                return (ExecutionStatus.FAILED, ScientificVerdict.NEGATIVE_FAIL, summary, "pytest:exit_1", False)
            if exit_code in (2, 3, 4, 5):
                return (ExecutionStatus.ERROR, ScientificVerdict.NOT_APPLICABLE, f"PYTEST_EXIT_{exit_code}", f"pytest:exit_{exit_code}", False)
        if entry.verdict_schema == "MD_PASS_FAIL_ASSERT":
            text = _pick_md_text(md_text, stdout)
            st, sv, raw, rule, oc = _parse_md_pass_fail(text, "md_pass_fail_assert", ExecutionStatus.FAILED)
            if sv == ScientificVerdict.NEGATIVE_FAIL:
                return (ExecutionStatus.FAILED, ScientificVerdict.NEGATIVE_FAIL, raw, "md_pass_fail_assert:assert_fail", oc)
        if any(m in stderr for m in _ERROR_MARKERS):
            return (ExecutionStatus.ERROR, ScientificVerdict.NOT_APPLICABLE, f"EXIT_{exit_code}", "exit:error", False)
        return (ExecutionStatus.FAILED, ScientificVerdict.NOT_APPLICABLE, f"EXIT_{exit_code}", "exit:nonzero", False)

    schema = entry.verdict_schema

    # 6. Pytest contract suite (exit_code == 0)
    if schema == "PYTEST_SUITE":
        summary = _extract_pytest_summary(stdout)
        return (
            ExecutionStatus.PASSED,
            ScientificVerdict.CONTRACT_VERIFIED,
            summary,
            "pytest:contract_verified",
            _has_oracle_caveat(entry),
        )

    # 7. Descriptive scripts without preregistered threshold
    if schema == "NO_EXPLICIT_VERDICT":
        if isinstance(json_payload, list):
            return (
                ExecutionStatus.PASSED,
                ScientificVerdict.RECORDED_NO_THRESHOLD,
                f"LIST_PAYLOAD(len={len(json_payload)})",
                "json:non_dict_list",
                False,
            )
        return (ExecutionStatus.PASSED, ScientificVerdict.RECORDED_NO_THRESHOLD, "RECORDED", "no_explicit_verdict", False)

    # 8. Markdown schemas (empty/whitespace md_text falls back to stdout)
    if schema == "MD_UA_HYPOTHESIS":
        return _extract_md_ua_hypothesis(_pick_md_text(md_text, stdout))
    if schema == "MD_PASS_FAIL_TABLE":
        return _parse_md_pass_fail(_pick_md_text(md_text, stdout), "md_pass_fail_table", ExecutionStatus.PASSED)
    if schema == "MD_PASS_FAIL_ASSERT":
        return _parse_md_pass_fail(_pick_md_text(md_text, stdout), "md_pass_fail_assert", ExecutionStatus.PASSED)

    # 9. JSON schema guard
    if schema.startswith("JSON_"):
        parsed: Any = json_payload
        if isinstance(parsed, str):
            try:
                parsed = json.loads(parsed)
            except (json.JSONDecodeError, ValueError):
                return (ExecutionStatus.ERROR, ScientificVerdict.NOT_APPLICABLE, "MALFORMED_JSON", "json:malformed", False)
        if parsed is None:
            return (ExecutionStatus.ERROR, ScientificVerdict.NOT_APPLICABLE, "MISSING_OUTPUT_JSON", "json:missing_output", False)
        if not isinstance(parsed, dict):
            return (
                ExecutionStatus.ERROR,
                ScientificVerdict.NOT_APPLICABLE,
                f"NON_DICT_JSON({type(parsed).__name__})",
                "json:non_dict",
                False,
            )

        if schema == "JSON_3STATE":
            return _extract_json_3state(entry, parsed, hardcoded=False)
        if schema == "JSON_HARDCODED_3STATE":
            return _extract_json_3state(entry, parsed, hardcoded=True)
        if schema == "JSON_PASS_FAIL_PARTIAL":
            return _extract_json_pass_fail_partial(parsed)
        if schema == "JSON_PASS_FAIL":
            return _extract_json_pass_fail(parsed)
        if schema == "JSON_BOOL_GATE_PASS":
            gate = parsed.get("overall_gate_pass")
            if not isinstance(gate, bool):
                return (ExecutionStatus.ERROR, ScientificVerdict.NOT_APPLICABLE, "MISSING_GATE_PASS", "json_bool_gate_pass:missing", False)
            if gate:
                return (ExecutionStatus.PASSED, ScientificVerdict.POSITIVE_PASS, "true", "json_bool_gate_pass:true", False)
            return (ExecutionStatus.PASSED, ScientificVerdict.NEGATIVE_FAIL, "false", "json_bool_gate_pass:false", False)
        if schema == "JSON_DICT_VERDICT":
            vd = parsed.get("verdict")
            if not isinstance(vd, dict) or not isinstance(vd.get("donor_geometry_advantage"), bool):
                return (ExecutionStatus.ERROR, ScientificVerdict.NOT_APPLICABLE, "MISSING_DICT_VERDICT", "json_dict_verdict:missing", False)
            raw = json.dumps(vd, sort_keys=True)
            if vd["donor_geometry_advantage"]:
                return (ExecutionStatus.PASSED, ScientificVerdict.POSITIVE_SUPPORTED, raw, "json_dict_verdict:advantage_true", False)
            return (ExecutionStatus.PASSED, ScientificVerdict.NEGATIVE_FALSIFIED, raw, "json_dict_verdict:advantage_false", False)
        if schema == "JSON_SUB_VERDICT":
            return _extract_json_sub_verdict(parsed)
        if schema == "JSON_SUB_VERDICT_3STATE":
            return _extract_json_sub_verdict_3state(parsed)
        if schema == "JSON_STATUS_LOCK":
            status = parsed.get("status")
            if not isinstance(status, str) or not status.strip():
                return (ExecutionStatus.ERROR, ScientificVerdict.NOT_APPLICABLE, "MISSING_STATUS", "json_status_lock:missing", False)
            text = status.strip()
            if text == "LOCKED_AND_VERIFIED":
                return (ExecutionStatus.PASSED, ScientificVerdict.CONTRACT_VERIFIED, text, "json_status_lock:locked", False)
            return (ExecutionStatus.PASSED, ScientificVerdict.NEGATIVE_FAIL, text, "json_status_lock:not_locked", False)
        if schema == "JSON_AUDITOR_SUMMARY":
            aud = parsed.get("auditor_summary")
            if not isinstance(aud, dict):
                return (ExecutionStatus.ERROR, ScientificVerdict.NOT_APPLICABLE, "MISSING_AUDITOR_SUMMARY", "json_auditor_summary:missing", False)
            status = aud.get("status")
            errors = aud.get("errors")
            if not isinstance(status, str) or not status.strip():
                return (ExecutionStatus.ERROR, ScientificVerdict.NOT_APPLICABLE, "MISSING_AUDITOR_STATUS", "json_auditor_summary:missing_status", False)
            text = status.strip()
            if not isinstance(errors, list):
                return (
                    ExecutionStatus.ERROR,
                    ScientificVerdict.NOT_APPLICABLE,
                    f"INVALID_AUDITOR_ERRORS({type(errors).__name__})",
                    "json_auditor_summary:invalid_errors",
                    False,
                )
            if text.upper() == "PASS" and len(errors) == 0:
                return (ExecutionStatus.PASSED, ScientificVerdict.CONTRACT_VERIFIED, text, "json_auditor_summary:pass", False)
            raw = f"{text} (errors={len(errors)})" if errors else text
            return (ExecutionStatus.PASSED, ScientificVerdict.NEGATIVE_FAIL, raw, "json_auditor_summary:fail", False)

    # 10. Unknown schema: fail closed
    return (ExecutionStatus.ERROR, ScientificVerdict.NOT_APPLICABLE, "UNPARSEABLE_VERDICT", f"{schema}:unparsed", False)
