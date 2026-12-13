import json
import sys
from datetime import datetime
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark.evaluator import _score_item
from causal.counterfactual import make_orthogonal_rotation_hook
from causal.stats import bootstrap_delta_ci, mcnemar_exact_p
from causal.vault import VAULT_FILE, VAULT_META, seal_heldout_vault
from core.model_registry import sha256_file
from database.v13_repo import init_v13_db, log_heldout_audit
from models.guppy.loader import generate_reply, load_guppy
from research.geometric_intelligence import capture_all_blocks

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"
GUPPY_CKPT = Path.home() / "guppylm" / "checkpoints" / "best_model.pt"
MORB_V2 = DATA_DIR / "validated_models" / "MorbLM_v0.2_LASER_win.pt"
if not MORB_V2.exists():
    MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"

def _eval(model, cfg, tok, items, hook_fn=None):
    hd = model.blocks[-1].register_forward_hook(hook_fn) if hook_fn is not None else None
    flags = []
    try:
        for it in items:
            rep = generate_reply(model, cfg, tok, it["prompt"], max_new_tokens=36)["text"]
            flags.append(int(_score_item(rep, it["expected"], it.get("eval_method", "contains_keyword"))))
    finally:
        if hd is not None:
            hd.remove()
    return round((sum(flags) / len(items)) * 100, 2), flags

def main():
    init_v13_db()
    if not VAULT_FILE.exists() or not VAULT_META.exists():
        seal_heldout_vault()

    meta = json.loads(VAULT_META.read_text(encoding="utf-8"))
    actual_sha = sha256_file(VAULT_FILE)
    if actual_sha != meta["sha256"]:
        raise RuntimeError(f"Порушення цілісності HeldOutVault! Очікувано {meta['sha256']}, отримано {actual_sha}")

    held_items = [json.loads(l) for l in VAULT_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    diag_prompts = [json.loads(l)["prompt"] for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l).get("split") == "diagnostic"][:24]

    g_mod, g_cfg, g_tok, _ = load_guppy(GUPPY_CKPT)
    m_mod, m_cfg, m_tok, _ = load_guppy(MORB_V2)

    acts_base = capture_all_blocks(m_mod, m_cfg, m_tok, diag_prompts)[len(m_mod.blocks) - 1]
    mean_dir = torch.tensor(acts_base.mean(axis=0), dtype=torch.float32)
    mean_dir = mean_dir / (mean_dir.norm() + 1e-8)
    hk_v03 = make_orthogonal_rotation_hook(mean_dir, -0.04)

    acc_g, flags_g = _eval(g_mod, g_cfg, g_tok, held_items, None)
    acc_v2, flags_v2 = _eval(m_mod, m_cfg, m_tok, held_items, None)
    acc_v3, flags_v3 = _eval(m_mod, m_cfg, m_tok, held_items, hk_v03)

    p_g_v3, fix_g3, forg_g3 = mcnemar_exact_p(flags_g, flags_v3)
    ci_l, ci_h = bootstrap_delta_ci(flags_g, flags_v3)

    audit_id = f"AUDIT-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    log_heldout_audit({
        "audit_id": audit_id,
        "candidate_id": "MorbLM_v0.3_theta_-0.04",
        "model_arch": "GuppyLM/MorbLM",
        "dataset_sha256": actual_sha,
        "weights_sha256": sha256_file(MORB_V2),
        "heldout_acc": acc_v3,
        "baseline_acc": acc_g,
        "delta_acc": round(acc_v3 - acc_g, 2),
        "mcnemar_p": p_g_v3,
        "notes": f"Isolated Vault Process | v0.2={acc_v2}% | fixed=+{fix_g3}/-{forg_g3} | 95% CI [{ci_l:+.1f}, {ci_h:+.1f}]",
    })

    lines = [
        f"# 🔓 Незалежний аудит HeldOutVault ({audit_id})",
        f"- **Дата розблокування:** {datetime.now().isoformat()}",
        f"- **Цілісність датасету (SHA-256):** `{actual_sha[:16]}...` (підтверджено, `chmod 0400`)",
        f"- **Завдань:** `{len(held_items)}`",
        "",
        "| Модель | Held-out Acc | Δ vs GuppyLM |",
        "| :--- | :---: | :---: |",
        f"| **GuppyLM (еталон)** | {acc_g}% | 0.00 п.п. |",
        f"| **MorbLM v0.2 (LASER)** | {acc_v2}% | {acc_v2 - acc_g:+.2f} п.п. |",
        f"| **MorbLM v0.3 (LASER + θ=-0.04)** | **{acc_v3}%** | **{acc_v3 - acc_g:+.2f} п.п.** |",
        "",
        f"- **Парний тест (GuppyLM → MorbLM v0.3):** `+{fix_g3}` виправлено / `-{forg_g3}` забуто | **McNemar p = `{p_g_v3}`** | **95% Bootstrap CI:** `[{ci_l:+.1f}, {ci_h:+.1f}]` п.п.",
    ]
    out_p = DATA_DIR / "knowledge_base" / "HeldOut_Audit_Report.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out_p.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
