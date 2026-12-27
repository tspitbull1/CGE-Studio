#!/usr/bin/env bash
set -euo pipefail

# One-command Linux installer for cge-bench (CGE-Studio standalone benchmark app).
# Respects XDG directories, auto-detects CUDA vs CPU PyTorch, prefers `uv` with
# `python3 -m venv` fallback, and supports --dry-run and --uninstall.

APP_NAME="cge-bench"
DEFAULT_REPO_URL="https://github.com/tspitbull1/CGE-Studio.git"
XDG_DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
XDG_CACHE_HOME="${XDG_CACHE_HOME:-$HOME/.cache}"
XDG_CONFIG_HOME="${XDG_CONFIG_HOME:-$HOME/.config}"
LOCAL_BIN="${LOCAL_BIN:-$HOME/.local/bin}"

INSTALL_ROOT="$XDG_DATA_HOME/$APP_NAME"
VENV_DIR="$INSTALL_ROOT/venv"
LAUNCHER="$LOCAL_BIN/$APP_NAME"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

DRY_RUN=0
UNINSTALL=0
PURGE=0
FORCE_DEVICE=""
REPO_OVERRIDE=""
BRANCH=""

usage() {
  cat <<EOF
Usage: bash cge_bench/install.sh [options]

Options:
  --dry-run        Show installation plan without modifying filesystem
  --uninstall      Remove venv and ~/.local/bin/cge-bench launcher
  --purge          With --uninstall, also remove saved runs/models/config
  --cpu            Force CPU-only PyTorch wheel
  --cuda           Force CUDA PyTorch wheel (cu124)
  --repo <path>    Use explicit CGE-Studio checkout path
  --branch <ref>   Git branch/tag to clone when outside a checkout
  -h, --help       Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --uninstall) UNINSTALL=1; shift ;;
    --purge) PURGE=1; shift ;;
    --cpu) FORCE_DEVICE="cpu"; shift ;;
    --cuda) FORCE_DEVICE="cuda"; shift ;;
    --repo)
      shift
      [[ $# -gt 0 ]] || { echo "Error: --repo requires a path" >&2; exit 2; }
      REPO_OVERRIDE="$1"
      shift
      ;;
    --branch)
      shift
      [[ $# -gt 0 ]] || { echo "Error: --branch requires a ref" >&2; exit 2; }
      BRANCH="$1"
      shift
      ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "$UNINSTALL" -eq 1 ]]; then
  echo "Uninstalling $APP_NAME..."
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] rm -f $LAUNCHER"
    echo "[dry-run] rm -rf $VENV_DIR"
    if [[ "$PURGE" -eq 1 ]]; then
      echo "[dry-run] rm -rf $INSTALL_ROOT $XDG_CACHE_HOME/$APP_NAME $XDG_CONFIG_HOME/$APP_NAME"
    fi
    exit 0
  fi
  rm -f "$LAUNCHER"
  rm -rf "$VENV_DIR"
  if [[ "$PURGE" -eq 1 ]]; then
    rm -rf "$INSTALL_ROOT" "$XDG_CACHE_HOME/$APP_NAME" "$XDG_CONFIG_HOME/$APP_NAME"
  fi
  echo "Removed $LAUNCHER and $VENV_DIR."
  exit 0
fi

# Resolve repo checkout path
if [[ -n "$REPO_OVERRIDE" ]]; then
  REPO_ROOT="$(cd "$REPO_OVERRIDE" && pwd)"
elif [[ ! -f "$REPO_ROOT/VERSION" || ! -d "$REPO_ROOT/scripts" ]]; then
  REPO_ROOT="$INSTALL_ROOT/repo"
fi

# Auto-detect CUDA vs CPU
DEVICE="cpu"
if [[ -n "$FORCE_DEVICE" ]]; then
  DEVICE="$FORCE_DEVICE"
elif command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  DEVICE="cuda"
elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
  DEVICE="cuda"
fi

if [[ "$DEVICE" == "cuda" ]]; then
  TORCH_INDEX_URL="https://download.pytorch.org/whl/cu124"
else
  TORCH_INDEX_URL="https://download.pytorch.org/whl/cpu"
fi

# Select uv vs python3 -m venv
INSTALLER="venv"
if command -v uv >/dev/null 2>&1; then
  INSTALLER="uv"
fi

echo "cge-bench install plan:"
echo "  repo_root:  $REPO_ROOT"
if [[ -n "$BRANCH" ]]; then
  echo "  branch:     $BRANCH"
fi
echo "  xdg_data:   $INSTALL_ROOT"
echo "  venv_dir:   $VENV_DIR"
echo "  launcher:   $LAUNCHER"
echo "  torch_mode: $DEVICE ($TORCH_INDEX_URL)"
echo "  installer:  $INSTALLER (uv with python3 -m venv fallback)"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[dry-run] No files created or modified."
  exit 0
fi

mkdir -p "$INSTALL_ROOT" "$XDG_CACHE_HOME/$APP_NAME" "$XDG_CONFIG_HOME/$APP_NAME" "$LOCAL_BIN"

if [[ ! -f "$REPO_ROOT/VERSION" || ! -d "$REPO_ROOT/scripts" ]]; then
  echo "Cloning CGE-Studio into $REPO_ROOT..."
  CLONE_ARGS=(--depth 1)
  if [[ -n "$BRANCH" ]]; then
    CLONE_ARGS+=(--branch "$BRANCH")
  fi
  git clone "${CLONE_ARGS[@]}" "$DEFAULT_REPO_URL" "$REPO_ROOT"
fi

if [[ "$INSTALLER" == "uv" ]]; then
  uv venv --python 3.12 "$VENV_DIR" 2>/dev/null || uv venv "$VENV_DIR"
else
  python3 -m venv "$VENV_DIR"
fi

VENV_PY="$VENV_DIR/bin/python"
CORE_PKGS=(fastapi uvicorn pydantic psutil httpx numpy transformers huggingface_hub pytest cryptography tokenizers)

if [[ "$INSTALLER" == "uv" ]]; then
  uv pip install --python "$VENV_PY" --index-url "$TORCH_INDEX_URL" --extra-index-url https://pypi.org/simple torch "${CORE_PKGS[@]}"
else
  "$VENV_PY" -m pip install --upgrade pip
  "$VENV_PY" -m pip install --index-url "$TORCH_INDEX_URL" --extra-index-url https://pypi.org/simple torch "${CORE_PKGS[@]}"
fi

cat > "$LAUNCHER" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export CGE_STUDIO_ROOT="\${CGE_STUDIO_ROOT:-$REPO_ROOT}"
export PYTHONPATH="\${CGE_STUDIO_ROOT}\${PYTHONPATH:+:\$PYTHONPATH}"
exec "$VENV_PY" -m cge_bench.cli "\$@"
EOF
chmod +x "$LAUNCHER"

echo ""
echo "Installed cge-bench successfully!"
echo "  Run diagnostics: $LAUNCHER doctor"
echo "  List catalog:    $LAUNCHER catalog"
echo "  Start Web UI:    $LAUNCHER serve"
if [[ ":$PATH:" != *":$LOCAL_BIN:"* ]]; then
  echo "Note: add $LOCAL_BIN to your PATH (e.g. export PATH=\"\$HOME/.local/bin:\$PATH\")."
fi
