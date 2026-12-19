#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/CGE-Studio"
source .venv/bin/activate
python3 morblm_unified_cli.py --info
pytest -q
PYTHONPATH="$HOME/CGE-Studio" python3 integrations/morblm_companion_adapter.py
