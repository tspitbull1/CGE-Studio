import gc
import json
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adapters.universal_model import UniversalModelAdapter
from benchmark.evaluator import _score_item
from causal.counterfactual import make_orthogonal_rotation_hook, sample_random_directions
from database.v13_repo import init_v13_db, upsert_hypothesis
from models.guppy.loader import format_chatml, generate_reply, load_guppy
from scripts.run_stage_b_cross_arch import CROSS_BENCH, score_ans

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"
MORB_V2 = DATA_DIR / "validated_models" / "MorbLM_v0.2_LASER_win.pt"
if not MORB_V2.exists():
    MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"

def scan_morb(theta: float = -0.04) -> list[dict]:
    print("🔬 [1/2] Пошаровий скан MorbLM v0.2 (6 шарів, 30 validation завдань)...")
    items = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_items = [it for it in items if it.get("split") == "validation"][:30]
    prompts = [it["prompt"] for it in val_items]

    model, cfg, tok, _ = load_guppy(MORB_V2)
    base_logits, base_flags = [], []
    with torch.no_grad():
        for it in val_items:
            ids = tok.encode(format_chatml(it["prompt"])).ids[: cfg.max_seq_len]
            logits = model(torch.tensor([ids], dtype=torch.long))
            if isinstance(logits, tuple):
                logits = logits[0]
            base_logits.append(logits[0, -1, :].detach().float())
            rep = generate_reply(model, cfg, tok, it["prompt"], max_new_tokens=36)["text"]
            base_flags.append(int(_score_item(rep, it["expected"], it.get("eval_method", "contains_keyword"))))
    base_acc = round(100.0 * sum(base_flags) / len(val_items), 2)
    rand_dir = sample_random_directions(cfg.d_model, k=1, base_seed=300)[0]

    rows = []
    n_layers = len(model.blocks)
    for idx in range(n_layers):
        # Збір базових активацій шару idx
        acts_b = []
        hc = model.blocks[idx].register_forward_hook(lambda _m, _i, o: acts_b.append((o[0] if isinstance(o, tuple) else o)[0, -1, :].detach().clone()))
        with torch.no_grad():
            for p in prompts:
                ids = tok.encode(format_chatml(p)).ids[: cfg.max_seq_len]
                _ = model(torch.tensor([ids], dtype=torch.long))
        hc.remove()
        mean_dir = torch.stack(acts_b).mean(dim=0)
        mean_dir = mean_dir / (mean_dir.norm() + 1e-8)

        for label, dvec in (("target", mean_dir), ("random", rand_dir)):
            hk = make_orthogonal_rotation_hook(dvec, theta)
            dgs, kls, flips, flags = [], [], 0, []
            for j, it in enumerate(val_items):
                ids = tok.encode(format_chatml(it["prompt"])).ids[: cfg.max_seq_len]
                cap = []
                hh = model.blocks[idx].register_forward_hook(hk)
                hc = model.blocks[idx].register_forward_hook(lambda _m, _i, o: cap.append((o[0] if isinstance(o, tuple) else o)[0, -1, :].detach().clone()))
                with torch.no_grad():
                    logits = model(torch.tensor([ids], dtype=torch.long))
                    if isinstance(logits, tuple):
                        logits = logits[0]
                hc.remove()
                # Генерація з активним хуком
                rep = generate_reply(model, cfg, tok, it["prompt"], max_new_tokens=36)["text"]
                hh.remove()

                h_mod = cap[0]
                dgs.append(float(torch.norm(h_mod - acts_b[j]) / (torch.norm(acts_b[j]) + 1e-8)))
                l_mod = logits[0, -1, :].detach().float()
                kls.append(float(F.kl_div(F.log_softmax(l_mod, dim=-1), F.softmax(base_logits[j], dim=-1), reduction="sum").item()))
                if int(l_mod.argmax()) != int(base_logits[j].argmax()):
                    flips += 1
                flags.append(int(_score_item(rep, it["expected"], it.get("eval_method", "contains_keyword"))))

            acc = round(100.0 * sum(flags) / len(val_items), 2)
            rows.append({
                "arch": "MorbLM_v0.2", "layer": idx, "depth_pct": round(100 * (idx + 1) / n_layers),
                "type": label, "d_g": round(float(np.mean(dgs)), 4), "kl": round(float(np.mean(kls)), 5),
                "flips": flips, "base_acc": base_acc, "acc": acc, "delta": round(acc - base_acc, 2),
            })
    del model
    gc.collect()
    return rows

def scan_smollm(theta: float = -0.04) -> list[dict]:
    print("🔬 [2/2] Пошаровий скан SmolLM2-135M (шари 7, 14, 21, 29; 30 завдань)...")
    adapter = UniversalModelAdapter("HuggingFaceTB/SmolLM2-135M-Instruct")
    prompts = [p for p, _ in CROSS_BENCH]
    base_logits, base_flags = [], []
    with torch.no_grad():
        for p, exp in CROSS_BENCH:
            inp = adapter.tokenizer(adapter.format_prompt(p), return_tensors="pt", truncation=True, max_length=128)
            out = adapter.model(**inp)
            base_logits.append(out.logits[0, -1, :].detach().float())
            rep = adapter.generate_reply(p, max_new_tokens=16)["text"]
            base_flags.append(score_ans(rep, exp))
    base_acc = round(100.0 * sum(base_flags) / len(CROSS_BENCH), 2)
    rand_dir = sample_random_directions(adapter.profile["hidden_size"], k=1, base_seed=300)[0]

    rows = []
    n_layers = len(adapter.blocks)
    for idx in (7, 14, 21, 29):
        acts_b = []
        hc = adapter.blocks[idx].register_forward_hook(lambda _m, _i, o: acts_b.append((o[0] if isinstance(o, tuple) else o)[0, -1, :].detach().clone()))
        with torch.no_grad():
            for p in prompts:
                inp = adapter.tokenizer(adapter.format_prompt(p), return_tensors="pt", truncation=True, max_length=128)
                _ = adapter.model(**inp)
        hc.remove()
        mean_dir = torch.stack(acts_b).mean(dim=0)
        mean_dir = mean_dir / (mean_dir.norm() + 1e-8)

        for label, dvec in (("target", mean_dir), ("random", rand_dir)):
            hk = make_orthogonal_rotation_hook(dvec, theta)
            dgs, kls, flips, flags = [], [], 0, []
            for j, (p, exp) in enumerate(CROSS_BENCH):
                inp = adapter.tokenizer(adapter.format_prompt(p), return_tensors="pt", truncation=True, max_length=128)
                cap = []
                hh = adapter.blocks[idx].register_forward_hook(hk)
                hc = adapter.blocks[idx].register_forward_hook(lambda _m, _i, o: cap.append((o[0] if isinstance(o, tuple) else o)[0, -1, :].detach().clone()))
                with torch.no_grad():
                    out = adapter.model(**inp)
                hc.remove()
                rep = adapter.generate_reply(p, max_new_tokens=16)["text"]
                hh.remove()

                h_mod = cap[0]
                dgs.append(float(torch.norm(h_mod - acts_b[j]) / (torch.norm(acts_b[j]) + 1e-8)))
                l_mod = out.logits[0, -1, :].detach().float()
                kls.append(float(F.kl_div(F.log_softmax(l_mod, dim=-1), F.softmax(base_logits[j], dim=-1), reduction="sum").item()))
                if int(l_mod.argmax()) != int(base_logits[j].argmax()):
                    flips += 1
                flags.append(score_ans(rep, exp))

            acc = round(100.0 * sum(flags) / len(CROSS_BENCH), 2)
            rows.append({
                "arch": "SmolLM2-135M", "layer": idx, "depth_pct": round(100 * (idx + 1) / n_layers),
                "type": label, "d_g": round(float(np.mean(dgs)), 4), "kl": round(float(np.mean(kls)), 5),
                "flips": flips, "base_acc": base_acc, "acc": acc, "delta": round(acc - base_acc, 2),
            })
    adapter.unload()
    return rows

def main():
    init_v13_db()
    all_rows = scan_morb(-0.04) + scan_smollm(-0.04)

    lines = [
        "# 🧭 Звіт Етапу B.2: Пошаровий причинний скан (Симетричний хук, θ = -0.04)",
        f"- **Дата:** {datetime.now().isoformat()}",
        "- **Перевірка:** однаковий симетричний `D_g ≈ 0.0400` на кожному шарі (Target vs Random) + `KL(logits)` + `Top-1 flips`.",
        "",
        "| Архітектура | Шар (Глибина) | Тип | D_g | KL(logits) | Top-1 flips | Acc | Δ (п.п.) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in all_rows:
        lines.append(
            f"| `{r['arch']}` | `L{r['layer']}` ({r['depth_pct']}%) | {r['type']} | `{r['d_g']:.4f}` | `{r['kl']:.5f}` | {r['flips']} | {r['acc']}% | **{r['delta']:+.2f}** |"
        )

    out_p = DATA_DIR / "knowledge_base" / "StageB2_LayerScan_Report.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    upsert_hypothesis("HYP-V13-001C", "StageB2_LayerScan", "Пошаровий причинний скан (MorbLM + SmolLM2) із симетричним D_g", "Multi-Arch", "Виявлення спільного патерну чутливості шарів", "В роботі")
    print("\n" + out_p.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
