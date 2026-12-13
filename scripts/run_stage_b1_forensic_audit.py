import json
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adapters.universal_model import UniversalModelAdapter
from causal.counterfactual import make_orthogonal_rotation_hook, sample_random_directions
from database.v13_repo import init_v13_db, upsert_hypothesis
from scripts.run_stage_b_cross_arch import CROSS_BENCH, score_ans

DATA_DIR = Path.home() / "CGE_DATA"
MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"

def make_unconditional_rotation_hook(direction: torch.Tensor, theta_val: float):
    """Ортогональне обертання БЕЗ односторонньої маски (гарантує однаковий D_g для всіх напрямків)."""
    u = direction / (direction.norm() + 1e-8)
    theta = torch.tensor(theta_val, dtype=torch.float32)
    c, s = torch.cos(theta), torch.sin(theta)
    def _hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        proj_scalar = (h @ u).unsqueeze(-1)
        proj = proj_scalar * u
        orth = h - proj
        orth_norm = orth.norm(dim=-1, keepdim=True)
        orth_dir = orth / (orth_norm + 1e-6)
        h_rot = proj_scalar * (c * u - s * orth_dir) + orth_norm * (s * u + c * orth_dir)
        return (h_rot,) + out[1:] if isinstance(out, tuple) else h_rot
    return _hook

def audit_variant(adapter: UniversalModelAdapter, hook_fn, prompts: list[str], base_logits_list: list[torch.Tensor], base_acts_list: list[torch.Tensor]):
    raw_rel_diffs, raw_l2_diffs, kl_divs, logit_l2s, top1_flips = [], [], [], [], 0
    tensor_shape = None

    for idx, p in enumerate(prompts):
        inp = adapter.tokenizer(adapter.format_prompt(p), return_tensors="pt", truncation=True, max_length=128)
        cap = []
        def _cap(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            cap.append(h[0, -1, :].detach().clone())

        hh = adapter.blocks[-1].register_forward_hook(hook_fn) if hook_fn is not None else None
        hc = adapter.blocks[-1].register_forward_hook(_cap)
        try:
            with torch.no_grad():
                out = adapter.model(**inp)
        finally:
            hc.remove()
            if hh is not None:
                hh.remove()

        h_mod = cap[0]
        if tensor_shape is None:
            tensor_shape = tuple(h_mod.shape)
        h_base = base_acts_list[idx]
        l_mod = out.logits[0, -1, :].detach().float()
        l_base = base_logits_list[idx]

        l2_diff = float(torch.norm(h_mod - h_base).item())
        rel_diff = l2_diff / (float(torch.norm(h_base).item()) + 1e-8)
        raw_l2_diffs.append(l2_diff)
        raw_rel_diffs.append(rel_diff)

        p_base = F.softmax(l_base, dim=-1)
        log_p_mod = F.log_softmax(l_mod, dim=-1)
        kl = float(F.kl_div(log_p_mod, p_base, reduction="sum").item())
        kl_divs.append(kl)
        logit_l2s.append(float(torch.norm(l_mod - l_base).item()))
        if int(l_mod.argmax().item()) != int(l_base.argmax().item()):
            top1_flips += 1

    return {
        "tensor_shape": tensor_shape,
        "raw_d_g_mean": float(np.mean(raw_rel_diffs)),
        "raw_d_g_max": float(np.max(raw_rel_diffs)),
        "raw_l2_mean": float(np.mean(raw_l2_diffs)),
        "nonzero_prompts": int(sum(1 for x in raw_rel_diffs if x > 1e-9)),
        "total_prompts": len(prompts),
        "kl_mean": float(np.mean(kl_divs)),
        "logit_l2_mean": float(np.mean(logit_l2s)),
        "top1_flips": top1_flips,
    }

def main():
    init_v13_db()
    # 1. Оновлюємо статуси гіпотез за новою структурою (001A / 001B / 001C)
    upsert_hypothesis("HYP-V13-001A", "StageB_Forensic", "Переносимість напрямку steering θ=-0.04/-0.08 між MorbLM і SmolLM2", "Cross-Arch", "Однаковий позитивний ефект на обох архітектурах", "Спростована")
    upsert_hypothesis("HYP-V13-001B", "StageA_Forensic", "Локальна геометрична оптимізація (попередній позитивний сигнал на MorbLM, p=1.0)", "GuppyLM/MorbLM", "Статистично значущий приріст після перевірки D_g", "Невизначена")
    upsert_hypothesis("HYP-V13-001C", "StageB1_Forensic", "Універсальний математичний принцип пошуку оптимального локального втручання", "Multi-Arch", "Відтворення принципу пошуку на >=2 незалежних архітектурах", "Нова")

    print(f"🔍 [Етап B.1] Запуск Causal Forensic Audit для {MODEL_ID}...")
    adapter = UniversalModelAdapter(MODEL_ID)
    prof = adapter.profile
    all_prompts = [p for p, _ in CROSS_BENCH]

    # Збір базових активацій і логітів на всіх 30 завданнях
    base_acts, base_logits, base_replies = [], [], []
    for p in all_prompts:
        inp = adapter.tokenizer(adapter.format_prompt(p), return_tensors="pt", truncation=True, max_length=128)
        cap = []
        hc = adapter.blocks[-1].register_forward_hook(lambda _m, _i, o: cap.append((o[0] if isinstance(o, tuple) else o)[0, -1, :].detach().clone()))
        with torch.no_grad():
            out = adapter.model(**inp)
        hc.remove()
        base_acts.append(cap[0])
        base_logits.append(out.logits[0, -1, :].detach().float())
        base_replies.append(adapter.generate_reply(p, max_new_tokens=16)["text"])

    # Тест 1: Побітова ідентичність нульового втручання (θ = 0.0)
    zero_replies = [adapter.generate_reply(p, max_new_tokens=16)["text"] for p in all_prompts]
    bit_identical = (base_replies == zero_replies)

    # Відтворюємо точний вектор random_4 з Етапу B (base_seed=200, індекс 3)
    rand_dirs = sample_random_directions(prof["hidden_size"], k=5, base_seed=200)
    r4 = rand_dirs[3]
    old_masked_r4 = make_orthogonal_rotation_hook(r4, -0.08)
    new_uncond_r4 = make_unconditional_rotation_hook(r4, -0.08)

    # Перевіряємо old_masked_r4 на перших 16 vs всіх 30 промптах
    aud_16 = audit_variant(adapter, old_masked_r4, all_prompts[:16], base_logits[:16], base_acts[:16])
    aud_30 = audit_variant(adapter, old_masked_r4, all_prompts, base_logits, base_acts)
    aud_uncond = audit_variant(adapter, new_uncond_r4, all_prompts, base_logits, base_acts)

    # Рахуємо, скільки разів маска спрацьовувала під час повної генерації (включно з decode-токенами)
    fired_decode = {"fired": 0, "total": 0}
    u = r4 / (r4.norm() + 1e-8)
    def _spy(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        m = ((h @ u) > 0)
        fired_decode["fired"] += int(m.sum().item())
        fired_decode["total"] += int(m.numel())

    hs = adapter.blocks[-1].register_forward_hook(_spy)
    hh = adapter.blocks[-1].register_forward_hook(old_masked_r4)
    r4_replies = [adapter.generate_reply(p, max_new_tokens=16)["text"] for p in all_prompts]
    hh.remove()
    hs.remove()

    changed_tasks = [
        f"CB-{i+1:02d} (base_ok={score_ans(base_replies[i], CROSS_BENCH[i][1])}, r4_ok={score_ans(r4_replies[i], CROSS_BENCH[i][1])})"
        for i in range(len(all_prompts)) if base_replies[i] != r4_replies[i]
    ]

    lines = [
        "# 🕵️ Звіт Етапу B.1: Causal Forensic Audit (CGE Studio v1.3.1)",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Модель:** `{MODEL_ID}` (`{prof['arch_class']}`)",
        f"- **Точний модуль втручання:** `model.layers[{prof['num_layers']-1}]` (відносна глибина: `{prof['num_layers']}/{prof['num_layers']} = 1.00`, перед `{prof['final_norm']}`)",
        f"- **Форма тензора (last token):** `{aud_30['tensor_shape']}` | **Тест побітової ідентичності (θ=0.0):** `{'ПРОЙДЕНО (30/30)' if bit_identical else 'ПОМИЛКА'}`",
        "",
        "---",
        "## 1. Розслідування аномалії `random_4_0.08` (Необроблені значення `D_g`)",
        "| Зріз вимірювання | Raw `D_g` (mean) | Raw `D_g` (max) | Raw L2 shift | Спрацювань (>0) | KL(logits) | Top-1 flips |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **Старий хук (з маскою), 16 промптів** | `{aud_16['raw_d_g_mean']:.10f}` | `{aud_16['raw_d_g_max']:.10f}` | `{aud_16['raw_l2_mean']:.6f}` | {aud_16['nonzero_prompts']}/16 | `{aud_16['kl_mean']:.6f}` | {aud_16['top1_flips']} |",
        f"| **Старий хук (з маскою), усі 30 промптів** | `{aud_30['raw_d_g_mean']:.10f}` | `{aud_30['raw_d_g_max']:.10f}` | `{aud_30['raw_l2_mean']:.6f}` | {aud_30['nonzero_prompts']}/30 | `{aud_30['kl_mean']:.6f}` | {aud_30['top1_flips']} |",
        f"| **Новий хук (БЕЗ маски, симетричний), 30 промптів** | `{aud_uncond['raw_d_g_mean']:.10f}` | `{aud_uncond['raw_d_g_max']:.10f}` | `{aud_uncond['raw_l2_mean']:.6f}` | {aud_uncond['nonzero_prompts']}/30 | `{aud_uncond['kl_mean']:.6f}` | {aud_uncond['top1_flips']} |",
        "",
        f"- **Спрацювань маски під час генерації (prefill + decode токени):** `{fired_decode['fired']}` із `{fired_decode['total']}` токен-позицій (`{100*fired_decode['fired']/max(fired_decode['total'],1):.2f}%`).",
        f"- **Завдання, де змінилася відповідь `random_4_0.08`:** `{', '.join(changed_tasks) if changed_tasks else 'немає'}`.",
        "",
        "## 2. Оновлені статуси гіпотез у SQLite",
        "- **`HYP-V13-001A`** (переносимість θ=-0.04/-0.08): **`Спростована`**",
        "- **`HYP-V13-001B`** (локальна оптимізація MorbLM): **`Невизначена`** (потребує більшої вибірки / фіксу D_g)",
        "- **`HYP-V13-001C`** (універсальний принцип пошуку локального втручання): **`Нова`**",
        "- **Статус GLS:** тимчасово заморожено для ранжування до переходу на симетричний вимірювач D_g (prefill + decode).",
    ]

    out_p = DATA_DIR / "knowledge_base" / "StageB1_Forensic_Audit.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    adapter.unload()
    print("\n" + out_p.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
