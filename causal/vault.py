import json
import os
import stat
from pathlib import Path
from core.model_registry import sha256_file

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"
VAULT_DIR = DATA_DIR / "vault"
VAULT_FILE = VAULT_DIR / "held_out_locked.jsonl"
VAULT_META = VAULT_DIR / "vault_manifest.json"

def seal_heldout_vault() -> dict:
    VAULT_DIR.mkdir(parents=True, exist_ok=True)
    if VAULT_FILE.exists():
        os.chmod(VAULT_FILE, stat.S_IRUSR | stat.S_IWUSR)
    items = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    held = [it for it in items if it.get("split") == "held_out"]
    VAULT_FILE.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in held) + "\n", encoding="utf-8")
    digest = sha256_file(VAULT_FILE)
    os.chmod(VAULT_FILE, stat.S_IRUSR)
    meta = {"file": str(VAULT_FILE), "count": len(held), "sha256": digest, "mode": "0400_readonly"}
    VAULT_META.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta
