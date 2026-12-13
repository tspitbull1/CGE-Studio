import numpy as np
import torch
from donors.alignment import _linear_cka
from models.guppy.loader import format_chatml

def _effective_rank(mat: np.ndarray) -> float:
    mat = mat - mat.mean(axis=0, keepdims=True)
    s = np.linalg.svd(mat, compute_uv=False)
    s = s[s > 1e-9]
    if len(s) == 0:
        return 0.0
    p = s / s.sum()
    return float(np.exp(-np.sum(p * np.log(p + 1e-12))))

def _redundancy_top_k(mat: np.ndarray, k: int = 8) -> float:
    mat = mat - mat.mean(axis=0, keepdims=True)
    s = np.linalg.svd(mat, compute_uv=False)
    e = s ** 2
    tot = e.sum()
    return float(e[:k].sum() / tot) if tot > 1e-12 else 0.0

def capture_all_blocks(model, config, tokenizer, prompts: list[str], extra_hooks: list | None = None) -> dict[int, np.ndarray]:
    acts = {i: [] for i in range(len(model.blocks))}
    handles = []

    def _make_cap(idx):
        def _h(_m, _i, out):
            t = out[0] if isinstance(out, tuple) else out
            acts[idx].append(t[0, -1, :].detach().cpu().float().numpy())
        return _h

    ext_handles = []
    if extra_hooks:
        for mod, fn in extra_hooks:
            ext_handles.append(mod.register_forward_hook(fn))

    for i, blk in enumerate(model.blocks):
        handles.append(blk.register_forward_hook(_make_cap(i)))

    try:
        with torch.no_grad():
            for p in prompts:
                ids = tokenizer.encode(format_chatml(p)).ids[: config.max_seq_len]
                if ids:
                    _ = model(torch.tensor([ids], dtype=torch.long))
    finally:
        for h in handles + ext_handles:
            h.remove()

    return {i: np.stack(v, axis=0) for i, v in acts.items() if v}

def profile_model_geometry(model, config, tokenizer, prompts: list[str], extra_hooks: list | None = None) -> tuple[dict, dict[int, np.ndarray]]:
    # Основні активації
    acts = capture_all_blocks(model, config, tokenizer, prompts, extra_hooks=extra_hooks)
    # Збурені (перефразовані) запити для вимірювання семантичної стабільності
    perturbed = [f"Скажи будь ласка: {p}" for p in prompts]
    acts_pert = capture_all_blocks(model, config, tokenizer, perturbed, extra_hooks=extra_hooks)

    profile = {}
    for i, mat in acts.items():
        norms = np.linalg.norm(mat, axis=1)
        normed = mat / (norms[:, None] + 1e-9)
        sim = normed @ normed.T
        n = sim.shape[0]
        avg_cos = float((sim.sum() - n) / max(n * (n - 1), 1))

        # Семантична стабільність: середня косинусна схожість між оригіналом і перефразуванням
        p_mat = acts_pert[i]
        p_normed = p_mat / (np.linalg.norm(p_mat, axis=1, keepdims=True) + 1e-9)
        stab = float(np.mean(np.sum(normed * p_normed, axis=1)))

        profile[f"block_{i}"] = {
            "mean_norm": round(float(norms.mean()), 3),
            "effective_rank": round(_effective_rank(mat), 2),
            "avg_cosine_sim": round(avg_cos, 4),
            "redundancy_top8": round(_redundancy_top_k(mat, 8), 4),
            "semantic_stability": round(stab, 4),
        }
    return profile, acts

def compute_convergence_cka(acts_a: dict[int, np.ndarray], acts_b: dict[int, np.ndarray]) -> dict[str, float]:
    out = {}
    for i in acts_a:
        if i in acts_b:
            out[f"block_{i}"] = round(_linear_cka(acts_a[i], acts_b[i]), 4)
    return out
