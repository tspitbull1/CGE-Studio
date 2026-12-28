# CGE Dual-Window Arena v2.4.1 (isolated rollout)

This version is added alongside the legacy `app/dual_arena.py`. It does **not** overwrite the existing Arena, `app/arena_models.json`, or the repository-wide dependency file.

## Ubuntu installation

From the repository root:

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip
python3 -m venv .venv-arena
source .venv-arena/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-arena.txt
```

A dedicated environment is recommended for the first test so the existing CGE environment remains unchanged.

## Configure local inference servers

Edit `app/arena_models_v2.json`. The checked-in model values are placeholders; replace them with exact IDs reported by your local servers.

### Ollama

```bash
ollama list
# Default API: http://127.0.0.1:11434
```

Set `backend` to `ollama`, `base_url` to `http://127.0.0.1:11434`, and `model` to the exact tag shown by `ollama list`.

### llama.cpp server

Start your existing llama.cpp server separately with its OpenAI-compatible API. Check the model ID:

```bash
curl -s http://127.0.0.1:8081/v1/models
```

Set `backend` to `openai`, `base_url` to `http://127.0.0.1:8081/v1`, and `model` to the returned `data[].id`. Change the port if your server uses another one.

Do not commit API keys to the tracked JSON file.

## Run

```bash
source .venv-arena/bin/activate
python app/dual_arena_v2.py
```

Open `http://127.0.0.1:8091` on the same computer. The UI binds to `127.0.0.1`, not the LAN.

## Tests

```bash
source .venv-arena/bin/activate
PYTHONPATH=. python -m pytest -q tests/test_arena_v2_backends.py
python -m py_compile app/arena_backends.py app/dual_arena_v2.py
```

Automated backend tests use a local mock HTTP server. They do not prove that actual model files or inference servers work. Run a health check and a real prompt on the target machine before relying on comparisons.

## Safety and interpretation

- Legacy `app/dual_arena.py` and `app/arena_models.json` remain unchanged.
- Arena v2 does not load model weights into its own Python process; inference stays in the configured backend.
- Sequential execution is the default to reduce CPU/RAM contention; parallel mode is opt-in.
- Failed generations have explicit failure statuses and must not be interpreted as model wins.
- Token/s is shown only when the backend reports completion-token usage; otherwise it is `null`.
- Seed is a request parameter, not a guarantee of bitwise reproducibility across all backends.
- Reports are written to `reports/arena/` with unique run IDs. No automatic Git push occurs.
- This is a pairwise qualitative comparison UI, not a calibrated benchmark or leaderboard.
