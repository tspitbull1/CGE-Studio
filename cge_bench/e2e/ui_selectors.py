"""Canonical language-independent UI selector contracts for cge-bench (M5/E2E).

Matches ``TEST_INFRA.md`` Section 6 verbatim so Playwright E2E tests stay stable
across Ukrainian (default ``uk``) and English (``en``) UI locales.

Normalization rule for dynamic IDs:
- Keep characters in ``[a-zA-Z0-9_.-]`` verbatim.
- Replace ``/`` and ``:`` with ``__`` (e.g., HuggingFace repo slugs).
- Replace any other character with ``-``.
"""

from __future__ import annotations

import re
from typing import Any

_SAFE_UNSAFE_RE = re.compile(r"[^a-zA-Z0-9_.-]")


def sanitize_testid(raw: str) -> str:
    """Normalize a dynamic identifier for use inside ``data-testid`` values."""
    normalized = str(raw).replace("/", "__").replace(":", "__")
    return _SAFE_UNSAFE_RE.sub("-", normalized)


def testid_css(name: str) -> str:
    """Return a CSS attribute selector for an exact ``data-testid`` value."""
    escaped = name.replace("\\", "\\\\").replace('"', '\\"')
    return f'[data-testid="{escaped}"]'


def by_testid(page_or_locator: Any, name: str) -> Any:
    """Locate an element using Playwright's ``get_by_test_id`` helper."""
    return page_or_locator.get_by_test_id(name)


# ---------------------------------------------------------------------------
# Global Shell & Auth Gate
# ---------------------------------------------------------------------------
APP_HEADER = "app-header"
NAV_WINDOW_MODELS = "nav-window-models"
NAV_WINDOW_ARENA = "nav-window-arena"
LANG_TOGGLE_UK = "lang-toggle-uk"
LANG_TOGGLE_EN = "lang-toggle-en"

GITHUB_AUTH_BADGE = "github-auth-badge"
GITHUB_TOKEN_BTN = "github-token-btn"
GITHUB_TOKEN_MODAL = "github-token-modal"
GITHUB_TOKEN_INPUT = "github-token-input"
GITHUB_TOKEN_SAVE = "github-token-save"
GITHUB_TOKEN_CLEAR = "github-token-clear"
GITHUB_TOKEN_CLOSE = "github-token-close"

# ---------------------------------------------------------------------------
# Window 1 (#models)
# ---------------------------------------------------------------------------
WINDOW_MODELS = "window-models"

HARDWARE_PANEL = "hardware-panel"
HW_CPU = "hw-cpu"
HW_RAM = "hw-ram"
HW_DISK = "hw-disk"
HW_GPU = "hw-gpu"
HW_ASSETS = "hw-assets"

PRESET_LIST = "preset-list"


def preset_card(slug: str) -> str:
    return f"preset-card-{sanitize_testid(slug)}"


def preset_download(slug: str) -> str:
    return f"preset-download-{sanitize_testid(slug)}"


HF_SEARCH_FORM = "hf-search-form"
HF_SEARCH_INPUT = "hf-search-input"
HF_SEARCH_SUBMIT = "hf-search-submit"
HF_SEARCH_RESULTS = "hf-search-results"


def hf_result(slug: str) -> str:
    return f"hf-result-{sanitize_testid(slug)}"


def hf_download_btn(slug: str) -> str:
    return f"hf-download-btn-{sanitize_testid(slug)}"


def download_progress(job_id: str) -> str:
    return f"download-progress-{sanitize_testid(job_id)}"


def download_cancel(job_id: str) -> str:
    return f"download-cancel-{sanitize_testid(job_id)}"


REGISTER_LOCAL_FORM = "register-local-form"
LOCAL_PATH_INPUT = "local-path-input"
LOCAL_NAME_INPUT = "local-name-input"
LOCAL_REGISTER_SUBMIT = "local-register-submit"

REGISTER_API_FORM = "register-api-form"
API_URL_INPUT = "api-url-input"
API_MODEL_INPUT = "api-model-input"
API_KEY_INPUT = "api-key-input"
API_REGISTER_SUBMIT = "api-register-submit"

MODEL_LIBRARY = "model-library"


def model_card(model_id: str) -> str:
    return f"model-card-{sanitize_testid(model_id)}"


def model_select(model_id: str) -> str:
    return f"model-select-{sanitize_testid(model_id)}"


def model_delete(model_id: str) -> str:
    return f"model-delete-{sanitize_testid(model_id)}"


def model_caps(model_id: str) -> str:
    return f"model-caps-{sanitize_testid(model_id)}"


COMPARE_SUMMARY_BAR = "compare-summary-bar"
COMPARE_SELECTED_COUNT = "compare-selected-count"
COMPARE_COMPATIBLE_COUNT = "compare-compatible-count"
GOTO_ARENA_BTN = "goto-arena-btn"

# ---------------------------------------------------------------------------
# Window 2 (#arena)
# ---------------------------------------------------------------------------
WINDOW_ARENA = "window-arena"

RUN_CONTROLS = "run-controls"
RUN_MODE_SELECT = "run-mode-select"
RUN_DEVICE_SELECT = "run-device-select"
RUN_TIMEOUT_INPUT = "run-timeout-input"
AUTO_UPLOAD_TOGGLE = "auto-upload-toggle"
START_RUN_BTN = "start-run-btn"
CANCEL_RUN_BTN = "cancel-run-btn"
RUN_STATUS_BADGE = "run-status-badge"
RUN_PROGRESS_BAR = "run-progress-bar"

MATCH_SUMMARY_COUNTS = "match-summary-counts"
MATCH_FILTER_INPUT = "match-filter-input"
MATCH_FILTER_STATUS = "match-filter-status"
MATCH_TABLE = "match-table"


def match_row(test_id: str) -> str:
    return f"match-row-{sanitize_testid(test_id)}"


def match_toggle(test_id: str) -> str:
    return f"match-toggle-{sanitize_testid(test_id)}"


def match_reason(test_id: str) -> str:
    return f"match-reason-{sanitize_testid(test_id)}"


SSE_LOG_PANEL = "sse-log-panel"
SSE_LOG_LINE = "sse-log-line"

RESULTS_SUMMARY_CARDS = "results-summary-cards"
RESULTS_PASS_COUNT = "results-pass-count"
RESULTS_POSITIVE_COUNT = "results-positive-count"
RESULTS_INCONCLUSIVE_COUNT = "results-inconclusive-count"
RESULTS_NEGATIVE_COUNT = "results-negative-count"
RESULTS_RECORDED_COUNT = "results-recorded-count"
RESULTS_STUB_COUNT = "results-stub-count"

CHART_VERDICT_STACKED = "chart-verdict-stacked"
CHART_COMPARISON_BARS = "chart-comparison-bars"
CHART_FAMILY_HEATMAP = "chart-family-heatmap"

RESULTS_TABLE = "results-table"


def result_row(test_id: str) -> str:
    return f"result-row-{sanitize_testid(test_id)}"


def result_exec_badge(test_id: str) -> str:
    return f"result-exec-badge-{sanitize_testid(test_id)}"


def result_verdict_badge(test_id: str) -> str:
    return f"result-verdict-badge-{sanitize_testid(test_id)}"


def result_caveat_badge(test_id: str) -> str:
    return f"result-caveat-badge-{sanitize_testid(test_id)}"


def result_drawer_toggle(test_id: str) -> str:
    return f"result-drawer-toggle-{sanitize_testid(test_id)}"


def result_drawer(test_id: str) -> str:
    return f"result-drawer-{sanitize_testid(test_id)}"


ANALYSIS_PANEL = "analysis-panel"
ANALYSIS_EXECUTIVE_SUMMARY = "analysis-executive-summary"
ANALYSIS_CAVEATS_LIST = "analysis-caveats-list"
ANALYSIS_NEGATIVE_LIST = "analysis-negative-list"
ANALYSIS_RECOMMENDATIONS = "analysis-recommendations"
EXPORT_JSON_BTN = "export-json-btn"
EXPORT_MD_BTN = "export-md-btn"
EXPORT_HTML_BTN = "export-html-btn"

GITHUB_UPLOAD_SECTION = "github-upload-section"
GITHUB_UPLOAD_LOCKED_BANNER = "github-upload-locked-banner"
GITHUB_BRANCH_INPUT = "github-branch-input"
GITHUB_DRY_RUN_BTN = "github-dry-run-btn"
GITHUB_UPLOAD_BTN = "github-upload-btn"
GITHUB_UPLOAD_RESULT = "github-upload-result"

RUN_HISTORY_LIST = "run-history-list"


def run_history_item(run_id: str) -> str:
    return f"run-history-item-{sanitize_testid(run_id)}"


# Accessible role contract hints matching TEST_INFRA.md Section 6.
ARIA_ROLES: dict[str, str] = {
    APP_HEADER: "banner",
    GITHUB_TOKEN_MODAL: "dialog",
    LANG_TOGGLE_UK: "button",
    LANG_TOGGLE_EN: "button",
}

STATIC_TESTIDS: tuple[str, ...] = (
    APP_HEADER,
    NAV_WINDOW_MODELS,
    NAV_WINDOW_ARENA,
    LANG_TOGGLE_UK,
    LANG_TOGGLE_EN,
    GITHUB_AUTH_BADGE,
    GITHUB_TOKEN_BTN,
    GITHUB_TOKEN_MODAL,
    GITHUB_TOKEN_INPUT,
    GITHUB_TOKEN_SAVE,
    GITHUB_TOKEN_CLEAR,
    GITHUB_TOKEN_CLOSE,
    WINDOW_MODELS,
    HARDWARE_PANEL,
    HW_CPU,
    HW_RAM,
    HW_DISK,
    HW_GPU,
    HW_ASSETS,
    PRESET_LIST,
    HF_SEARCH_FORM,
    HF_SEARCH_INPUT,
    HF_SEARCH_SUBMIT,
    HF_SEARCH_RESULTS,
    REGISTER_LOCAL_FORM,
    LOCAL_PATH_INPUT,
    LOCAL_NAME_INPUT,
    LOCAL_REGISTER_SUBMIT,
    REGISTER_API_FORM,
    API_URL_INPUT,
    API_MODEL_INPUT,
    API_KEY_INPUT,
    API_REGISTER_SUBMIT,
    MODEL_LIBRARY,
    COMPARE_SUMMARY_BAR,
    COMPARE_SELECTED_COUNT,
    COMPARE_COMPATIBLE_COUNT,
    GOTO_ARENA_BTN,
    WINDOW_ARENA,
    RUN_CONTROLS,
    RUN_MODE_SELECT,
    RUN_DEVICE_SELECT,
    RUN_TIMEOUT_INPUT,
    AUTO_UPLOAD_TOGGLE,
    START_RUN_BTN,
    CANCEL_RUN_BTN,
    RUN_STATUS_BADGE,
    RUN_PROGRESS_BAR,
    MATCH_SUMMARY_COUNTS,
    MATCH_FILTER_INPUT,
    MATCH_FILTER_STATUS,
    MATCH_TABLE,
    SSE_LOG_PANEL,
    SSE_LOG_LINE,
    RESULTS_SUMMARY_CARDS,
    RESULTS_PASS_COUNT,
    RESULTS_POSITIVE_COUNT,
    RESULTS_INCONCLUSIVE_COUNT,
    RESULTS_NEGATIVE_COUNT,
    RESULTS_RECORDED_COUNT,
    RESULTS_STUB_COUNT,
    CHART_VERDICT_STACKED,
    CHART_COMPARISON_BARS,
    CHART_FAMILY_HEATMAP,
    RESULTS_TABLE,
    ANALYSIS_PANEL,
    ANALYSIS_EXECUTIVE_SUMMARY,
    ANALYSIS_CAVEATS_LIST,
    ANALYSIS_NEGATIVE_LIST,
    ANALYSIS_RECOMMENDATIONS,
    EXPORT_JSON_BTN,
    EXPORT_MD_BTN,
    EXPORT_HTML_BTN,
    GITHUB_UPLOAD_SECTION,
    GITHUB_UPLOAD_LOCKED_BANNER,
    GITHUB_BRANCH_INPUT,
    GITHUB_DRY_RUN_BTN,
    GITHUB_UPLOAD_BTN,
    GITHUB_UPLOAD_RESULT,
    RUN_HISTORY_LIST,
)
