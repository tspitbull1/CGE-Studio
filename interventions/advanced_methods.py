import json
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from database.repository import get_conn
from models.guppy.loader import format_chatml, load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"
MORB_V1 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.1.pt"

def _prep_pairs(items: list[dict], tokenizer, max_len: int):
    data = []
    for it in items:
        prefix = format_chatml(it["prompt"])
        full = prefix + it["expected"] + "<|im_end|>"
        p_ids = tokenizer.encode(prefix).ids
        f_ids = tokenizer.encode(full).ids[:max_len]
        if len(f_ids) > len(p_ids) + 1:
            data.append((torch.tensor([f_ids[:-1]], dtype=torch.long),
                         torch.tensor([f_ids[1:]], dtype=torch.long),
                         max(0, len(p_ids) - 1)))
    return data

def _eval_pairs(model, pairs) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for x, y, start in pairs:
            logits = model(x)
            if isinstance(logits, tuple):
                logits = logits[0]
            al = logits[:, start:, :].contiguous()
            at = y[:, start:].contiguous()
            if at.numel() > 0:
                losses.append(float(F.cross_entropy(al.view(-1, al.size(-1)), at.view(-1)).item()))
    return float(np.mean(losses)) if losses else 0.0

def _test_loreft(train_pairs, val_pairs, ckpt_path: Path) -> dict:
    model, config, _, _ = load_guppy(ckpt_path)
    for p in model.parameters():
        p.requires_grad = False
    d = config.d_model
    r = 4
    R = nn.Parameter(torch.randn(r, d) * 0.02)
    W = nn.Parameter(torch.zeros(r, d))
    b = nn.Parameter(torch.zeros(r))

    def _hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        R_orth = F.normalize(R, dim=-1)
        delta = (F.linear(h, W, b) - F.linear(h, R_orth)) @ R_orth
        h2 = h + delta
        return (h2,) + out[1:] if isinstance(out, tuple) else h2

    hd = model.blocks[-1].register_forward_hook(_hook)
    opt = torch.optim.AdamW([R, W, b], lr=2e-3)
    try:
        for _ in range(2):
            for x, y, start in train_pairs[:20]:
                opt.zero_grad()
                logits = model(x)
                if isinstance(logits, tuple):
                    logits = logits[0]
                loss = F.cross_entropy(logits[:, start:, :].reshape(-1, logits.size(-1)), y[:, start:].reshape(-1))
                loss.backward()
                opt.step()
        val_loss = _eval_pairs(model, val_pairs)
    finally:
        hd.remove()
    return {"method": "LoReFT (r=4, block_5)", "params_trained": int(R.numel() + W.numel() + b.numel()), "val_loss": round(val_loss, 4)}

def _test_oft(train_pairs, val_pairs, ckpt_path: Path) -> dict:
    model, config, _, _ = load_guppy(ckpt_path)
    for p in model.parameters():
        p.requires_grad = False
    d = config.d_model
    # Блочно-діагональне ортогональне обертання (BOFT/OFT, 8 блоків по 48)
    n_blocks = 8
    bs = d // n_blocks
    A = nn.Parameter(torch.zeros(n_blocks, bs, bs))
    eye = torch.eye(bs).unsqueeze(0).expand(n_blocks, -1, -1)

    def _hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        skew = 0.5 * (A - A.transpose(-1, -2))
        Q = torch.linalg.solve(eye + skew, eye - skew)  # строго ортогональна матриця (Cayley)
        B, T, D = h.shape
        h_blk = h.view(B, T, n_blocks, bs)
        h_rot = torch.einsum("btni,nij->btnj", h_blk, Q).reshape(B, T, D)
        return (h_rot,) + out[1:] if isinstance(out, tuple) else h_rot

    hd = model.blocks[-1].register_forward_hook(_hook)
    opt = torch.optim.AdamW([A], lr=5e-3)
    try:
        for _ in range(2):
            for x, y, start in train_pairs[:20]:
                opt.zero_grad()
                logits = model(x)
                if isinstance(logits, tuple):
                    logits = logits[0]
                loss = F.cross_entropy(logits[:, start:, :].reshape(-1, logits.size(-1)), y[:, start:].reshape(-1))
                loss.backward()
                opt.step()
        val_loss = _eval_pairs(model, val_pairs)
    finally:
        hd.remove()
    return {"method": "BOFT/OFT (8 ортогональних блоків, Cayley)", "params_trained": int(A.numel()), "val_loss": round(val_loss, 4)}

def _test_dora(train_pairs, val_pairs, ckpt_path: Path) -> dict:
    model, config, _, _ = load_guppy(ckpt_path)
    for p in model.parameters():
        p.requires_grad = False
    lin = model.blocks[-1].ffn.down
    W0 = lin.weight.data.clone()
    out_f, in_f = W0.shape
    r = 4
    m = nn.Parameter(W0.norm(dim=1, keepdim=True))
    A_mat = nn.Parameter(torch.randn(r, in_f) * 0.01)
    B_mat = nn.Parameter(torch.zeros(out_f, r))

    orig_fwd = lin.forward
    def dora_fwd(inp):
        W_eff = W0 + (B_mat @ A_mat)
        W_norm = W_eff / (W_eff.norm(dim=1, keepdim=True) + 1e-6)
        return F.linear(inp, m * W_norm, lin.bias)

    lin.forward = dora_fwd
    opt = torch.optim.AdamW([m, A_mat, B_mat], lr=3e-3)
    try:
        for _ in range(2):
            for x, y, start in train_pairs[:20]:
                opt.zero_grad()
                logits = model(x)
                if isinstance(logits, tuple):
                    logits = logits[0]
                loss = F.cross_entropy(logits[:, start:, :].reshape(-1, logits.size(-1)), y[:, start:].reshape(-1))
                loss.backward()
                opt.step()
        val_loss = _eval_pairs(model, val_pairs)
    finally:
        lin.forward = orig_fwd
    return {"method": "DoRA (r=4, роздільно кут + норма FFN)", "params_trained": int(m.numel() + A_mat.numel() + B_mat.numel()), "val_loss": round(val_loss, 4)}

def _test_angular_and_circuits(train_pairs, val_pairs, ckpt_path: Path) -> list[dict]:
    model, _, _, _ = load_guppy(ckpt_path)
    # 1) Збір активацій для пошуку середнього напрямку (Adaptive Angular Steering) та дисперсії каналів (Sparse Circuits)
    acts = []
    def _cap(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        acts.append(h[0, -1, :].detach().clone())
    hd = model.blocks[-1].register_forward_hook(_cap)
    with torch.no_grad():
        for x, _, _ in train_pairs[:20]:
            _ = model(x)
    hd.remove()
    A_stack = torch.stack(acts)
    target_dir = F.normalize(A_stack.mean(dim=0), dim=0)

    # Adaptive Angular Steering: 2D-обертання на кут theta=0.05 рад зі збереженням норми
    theta = torch.tensor(0.05)
    c, s = torch.cos(theta), torch.sin(theta)
    def _ang_hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        proj = (h @ target_dir).unsqueeze(-1) * target_dir
        orth = h - proj
        orth_dir = orth / (orth.norm(dim=-1, keepdim=True) + 1e-6)
        # Обертаємо лише там, де косинус > 0 (адаптивно)
        mask = ((h @ target_dir) > 0).unsqueeze(-1).float()
        h_rot = (h @ target_dir).unsqueeze(-1) * (c * target_dir - s * orth_dir) + orth.norm(dim=-1, keepdim=True) * (s * target_dir + c * orth_dir)
        h2 = mask * h_rot + (1.0 - mask) * h
        return (h2,) + out[1:] if isinstance(out, tuple) else h2

    hd = model.blocks[-1].register_forward_hook(_ang_hook)
    ang_loss = _eval_pairs(model, val_pairs)
    hd.remove()

    # Sparse Feature Circuits (Lite): знаходимо 16 найбільш «шумових» каналів (найвища дисперсія) і приглушуємо їх на 50%
    var_per_ch = A_stack.var(dim=0)
    top_noisy = torch.topk(var_per_ch, k=16).indices
    mask_vec = torch.ones(A_stack.shape[1])
    mask_vec[top_noisy] = 0.5
    def _sfc_hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        h2 = h * mask_vec
        return (h2,) + out[1:] if isinstance(out, tuple) else h2

    hd = model.blocks[-1].register_forward_hook(_sfc_hook)
    sfc_loss = _eval_pairs(model, val_pairs)
    hd.remove()

    return [
        {"method": "Adaptive Angular Steering (2D-обертання, θ=0.05)", "params_trained": 0, "val_loss": round(ang_loss, 4)},
        {"method": "Sparse Feature Circuits (приглушення 16 шумових каналів)", "params_trained": 0, "val_loss": round(sfc_loss, 4)},
    ]

def run_advanced_methods_suite() -> dict:
    model, config, tokenizer, _ = load_guppy(MORB_V1)
    items = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    train_items = [it for it in items if it.get("split") == "diagnostic"][:25]
    val_items = [it for it in items if it.get("split") == "validation"][:25]

    train_pairs = _prep_pairs(train_items, tokenizer, config.max_seq_len)
    val_pairs = _prep_pairs(val_items, tokenizer, config.max_seq_len)
    base_loss = round(_eval_pairs(model, val_pairs), 4)

    results = []
    results.append(_test_loreft(train_pairs, val_pairs, MORB_V1))
    results.append(_test_oft(train_pairs, val_pairs, MORB_V1))
    results.append(_test_dora(train_pairs, val_pairs, MORB_V1))
    results.extend(_test_angular_and_circuits(train_pairs, val_pairs, MORB_V1))

    for r in results:
        r["delta"] = round(r["val_loss"] - base_loss, 4)
    results.sort(key=lambda x: x["val_loss"])

    exp_dir = DATA_DIR / "experiments" / "EXP-ADV-001"
    exp_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "exp_id": "EXP-ADV-001",
        "tested_at": datetime.now().isoformat(),
        "base_val_loss": base_loss,
        "results": results,
    }
    (exp_dir / "advanced_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    with get_conn() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO experiments
               (exp_id, phase_id, model_name, hypothesis, intervention, status, metrics_json, evidence_status)
               VALUES ('EXP-ADV-001', 6, 'MorbLM_v0.1', 'Тестування LoReFT, BOFT, DoRA, Angular Steering, Sparse Circuits', 'advanced_suite', 'Успішно', ?, ?)""",
            (json.dumps(summary, ensure_ascii=False), "Експериментально підтверджено" if results[0]["delta"] < -0.005 else "Спостереження"),
        )
        conn.commit()
    return summary
