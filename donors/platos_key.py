import json
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from scipy.linalg import orthogonal_procrustes

from donors.alignment import _get_guppy_vectors, _linear_cka
from models.guppy.loader import load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"
MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"

def run_platos_key_pytorch(hf_model_id: str = "") -> dict:
    items = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    prompts = [it["prompt"] for it in items if it.get("split") == "diagnostic"][:20]

    g_model, g_cfg, g_tok, _ = load_guppy()
    G_mat = _get_guppy_vectors(g_model, g_cfg, g_tok, prompts)

    target_name = "MorbLM_v0.2 (внутрішній PyTorch-контроль)"
    D_mat = None

    # Якщо користувач вказав локальну/HF PyTorch-модель (наприклад luka0x12/Lyra-326M-base або Qwen/Qwen3-0.6B-Base)
    if hf_model_id.strip():
        try:
            from transformers import AutoModel, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(hf_model_id.strip())
            mod = AutoModel.from_pretrained(hf_model_id.strip(), torch_dtype=torch.float32)
            mod.eval()
            vecs = []
            with torch.no_grad():
                for p in prompts:
                    inp = tok(p, return_tensors="pt", truncation=True, max_length=128)
                    out = mod(**inp)
                    vecs.append(out.last_hidden_state[0, -1, :].cpu().float().numpy())
            D_mat = np.stack(vecs, axis=0)
            target_name = f"PyTorch Donor: {hf_model_id.strip()}"
        except Exception as e:
            target_name = f"MorbLM_v0.2 (fallback, бо HF-донор недоступний: {str(e)[:60]})"

    if D_mat is None:
        m_model, m_cfg, m_tok, _ = load_guppy(MORB_V2 if MORB_V2.exists() else None)
        D_mat = _get_guppy_vectors(m_model, m_cfg, m_tok, prompts)

    cka_val = _linear_cka(G_mat, D_mat)
    k = min(8, len(G_mat) - 2, G_mat.shape[1], D_mat.shape[1])
    Gc = G_mat - G_mat.mean(axis=0, keepdims=True)
    Dc = D_mat - D_mat.mean(axis=0, keepdims=True)
    Ug, Sg, _ = np.linalg.svd(Gc, full_matrices=False)
    Ud, Sd, _ = np.linalg.svd(Dc, full_matrices=False)
    G_red = Ug[:, :k] * Sg[:k]
    D_red = Ud[:, :k] * Sd[:k]
    G_red /= (np.linalg.norm(G_red, axis=1, keepdims=True) + 1e-8)
    D_red /= (np.linalg.norm(D_red, axis=1, keepdims=True) + 1e-8)

    split_i = int(len(G_red) * 0.7)
    R, _ = orthogonal_procrustes(G_red[:split_i], D_red[:split_i])
    train_res = float(np.linalg.norm(G_red[:split_i] @ R - D_red[:split_i]) / split_i)
    held_res = float(np.linalg.norm(G_red[split_i:] @ R - D_red[split_i:]) / max(len(G_red) - split_i, 1))

    res = {
        "tested_at": datetime.now().isoformat(),
        "pair": f"GuppyLM vs {target_name}",
        "cka_linear": round(cka_val, 4),
        "procrustes_dim": k,
        "procrustes_train_residual": round(train_res, 4),
        "procrustes_heldout_residual": round(held_res, 4),
    }
    out_dir = DATA_DIR / "donor_analysis/EXP-PLATO-001"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "platos_key.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res
