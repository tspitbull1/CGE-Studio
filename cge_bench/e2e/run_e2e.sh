#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEFAULT_VENV_PY="${HOME}/.local/share/cge-bench/venv/bin/python"

if [[ -x "${DEFAULT_VENV_PY}" ]]; then
  PYTHON_BIN="${DEFAULT_VENV_PY}"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python)"
else
  echo "Error: no Python interpreter found." >&2
  exit 1
fi

usage() {
  cat <<'EOF'
Usage: run_e2e.sh [OPTIONS]

Run cge-bench opaque-box E2E tests under cge_bench/e2e/.

Options:
  --tier <1|2|3|4|all>   Select E2E tier marker to execute (default: all)
  --include-live         Enable @pytest.mark.live_model tests (--run-live)
  --include-installer    Enable @pytest.mark.installer tests (--run-installer)
  --collect-only         Only collect tests without executing them
  --self-check           Run only test_e2e_harness_self_check.py
  --junit <path>         Write JUnit XML report to <path>
  --timeout <sec>        Override --e2e-timeout (positive integer seconds)
  -h, --help             Show this help message and exit
EOF
}

TIER="all"
INCLUDE_LIVE=0
INCLUDE_INSTALLER=0
COLLECT_ONLY=0
SELF_CHECK=0
JUNIT_PATH=""
TIMEOUT_SEC=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tier)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "Error: --tier requires a value (1, 2, 3, 4, or all)." >&2
        exit 2
      fi
      case "$2" in
        1|tier1) TIER="tier1" ;;
        2|tier2) TIER="tier2" ;;
        3|tier3) TIER="tier3" ;;
        4|tier4) TIER="tier4" ;;
        all) TIER="all" ;;
        *)
          echo "Error: invalid --tier value '$2' (expected 1, 2, 3, 4, or all)." >&2
          exit 2
          ;;
      esac
      shift 2
      ;;
    --include-live)
      INCLUDE_LIVE=1
      shift
      ;;
    --include-installer)
      INCLUDE_INSTALLER=1
      shift
      ;;
    --collect-only)
      COLLECT_ONLY=1
      shift
      ;;
    --self-check)
      SELF_CHECK=1
      shift
      ;;
    --junit)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "Error: --junit requires a file path." >&2
        exit 2
      fi
      JUNIT_PATH="$2"
      shift 2
      ;;
    --timeout)
      if [[ $# -lt 2 || -z "$2" || ! "$2" =~ ^[0-9]+$ || "$2" -le 0 ]]; then
        echo "Error: --timeout requires a positive integer." >&2
        exit 2
      fi
      TIMEOUT_SEC="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: unknown option '$1'." >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "${PLAYWRIGHT_BROWSERS_PATH:-}" && -d "/opt/ms-playwright" ]]; then
  export PLAYWRIGHT_BROWSERS_PATH="/opt/ms-playwright"
fi

if [[ -n "${PYTHONPATH:-}" ]]; then
  export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH}"
else
  export PYTHONPATH="${REPO_ROOT}"
fi

PYTEST_ARGS=(-m pytest -v --strict-markers)

if [[ "${SELF_CHECK}" -eq 1 ]]; then
  TARGET_PATHS=("${SCRIPT_DIR}/test_e2e_harness_self_check.py")
else
  TARGET_PATHS=("${SCRIPT_DIR}")
  if [[ "${TIER}" != "all" ]]; then
    PYTEST_ARGS+=(-m "${TIER}")
  fi
fi

if [[ "${INCLUDE_LIVE}" -eq 1 ]]; then
  PYTEST_ARGS+=(--run-live)
fi

if [[ "${INCLUDE_INSTALLER}" -eq 1 ]]; then
  PYTEST_ARGS+=(--run-installer)
fi

if [[ "${COLLECT_ONLY}" -eq 1 ]]; then
  PYTEST_ARGS+=(--collect-only)
fi

if [[ -n "${JUNIT_PATH}" ]]; then
  PYTEST_ARGS+=(--junitxml="${JUNIT_PATH}")
fi

if [[ -n "${TIMEOUT_SEC}" ]]; then
  PYTEST_ARGS+=(--e2e-timeout "${TIMEOUT_SEC}")
fi

exec "${PYTHON_BIN}" "${PYTEST_ARGS[@]}" "${TARGET_PATHS[@]}"
