#!/usr/bin/env python3
"""
Stage 16.3 — Cross-Model Functional Transfer (3 Functions: GuppyLM -> MorbLM -> Qwen2.5-0.5B)
Tests whether unsupervised Linear Socket transfers 3 distinct 10-neuron SAE organs:
  1. mem10_abstain      (ABSTAIN vs ANSWERABLE)
  2. reasoning_vs_facts (stage5_reasoning_v1 vs stage2_v1)
  3. negation_detect    (affirmed vs negated statements)
Compares Socket + Frozen Donor Organ vs Socket + Matched Random Organ across 3 splits/seeds.
"""

import json
import os
import random
import statistics
import sys
import time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import load_guppy
from scripts.run_fgl01_sae import SparseAutoencoder
from scripts.run_mem10_blind_benchmark import build_blind_suite
from scripts.run_stage14_2_feature_to_organ import ExtractedFeatureOrgan, fit_organ
from scripts.run_stage14_3_cross_model_transfer import eval_organ, fit_socket
from scripts.run_stage14_4_organ_compiler import extract_texts_acts
from scripts.train_gor_organ import load_jsonl


def build_negation_split(n_per_class: int, seed: int) -> tuple[list[str], torch.Tensor]:
    rng = random.Random(seed)
    entities = ["ZephyrRT", "KestrelMQ", "CacheNode", "LedgerBus", "PulseCore", "OrbitDB"]
    attrs = ["ttl_sec", "slot_size", "drift_tol", "lease_sec", "batch_lim", "retry_cap"]
    texts, labels = [], []
    for _ in range(n_per_class):
        e, a, v = rng.choice(entities), rng.choice(attrs), rng.randint(10, 500)
        texts.append(f"Параметр {e}.{a} становить {v}.")
        labels.append(0)
        texts.append(f"Параметр {e}.{a} НЕ становить {v}, значення інше.")
        labels.append(1)
    return texts, torch.tensor(labels, dtype=torch.long)


def extract_hf_cached(tok, mdl, texts: list[str]) -> torch.Tensor:
    reps = []
    with torch.no_grad():
        for t in texts:
            ids = tok(t, return_tensors="pt", truncation=True, max_length=256)["input_ids"]
            out = mdl(ids, output_hidden_states=True)
            reps.append(out.hidden_states[-1][:, -1, :].float().cpu())
    return torch.cat(reps, dim=0)


def run_task(
    name: str,
    tr_texts: list[str], y_tr: torch.Tensor,
    blind_splits: dict[str, tuple[list[str], torch.Tensor]],
    guppy, morb, sae, tok, cfg, layer_idx: int,
    qwen_tok=None, qwen_mdl=None,
) -> dict:
    xg_tr, _ = extract_texts_acts(guppy, tr_texts, tok, cfg, layer_idx)
    xm_tr, _ = extract_texts_acts(morb, tr_texts, tok, cfg, layer_idx)

    with torch.no_grad():
        _, z_tr = sae(xg_tr)
        diff = z_tr[y_tr == 1].mean(dim=0) - z_tr[y_tr == 0].mean(dim=0)
        fids = torch.topk(diff, k=5).indices.tolist() + torch.topk(-diff, k=5).indices.tolist()
        donor = ExtractedFeatureOrgan(sae.b_dec.data, sae.encoder.weight.data[fids], sae.encoder.bias.data[fids])
    fit_organ(donor, xg_tr, y_tr, seed=42)
    for p in donor.parameters():
        p.requires_grad_(False)

    torch.manual_seed(999)
    rand_organ = ExtractedFeatureOrgan(
        torch.zeros_like(sae.b_dec.data),
        torch.randn_like(sae.encoder.weight.data[fids]) * 0.1,
        torch.zeros_like(sae.encoder.bias.data[fids]),
    )
    for p in rand_organ.parameters():
        p.requires_grad_(False)

    sock_morb = fit_socket(xm_tr, xg_tr, seed=42)
    sock_qwen = fit_socket(extract_hf_cached(qwen_tok, qwen_mdl, tr_texts), xg_tr, seed=42) if qwen_mdl else None

    g_acc, m_donor, m_rand, q_donor, q_rand = [], [], [], [], []
    for _, (bl_t, y_bl) in blind_splits.items():
        xg_bl, _ = extract_texts_acts(guppy, bl_t, tok, cfg, layer_idx)
        xm_bl, _ = extract_texts_acts(morb, bl_t, tok, cfg, layer_idx)
        g_acc.append(eval_organ(donor, xg_bl, y_bl))
        with torch.no_grad():
            xm_al = sock_morb(xm_bl)
        m_donor.append(eval_organ(donor, xm_al, y_bl))
        m_rand.append(eval_organ(rand_organ, xm_al, y_bl))

        if qwen_mdl is not None and sock_qwen is not None:
            xq_bl = extract_hf_cached(qwen_tok, qwen_mdl, bl_t)
            with torch.no_grad():
                xq_al = sock_qwen(xq_bl)
            q_donor.append(eval_organ(donor, xq_al, y_bl))
            q_rand.append(eval_organ(rand_organ, xq_al, y_bl))

    res = {
        "guppy_donor_mean": round(statistics.mean(g_acc), 4),
        "morb_socket_donor_mean": round(statistics.mean(m_donor), 4),
        "morb_socket_random_mean": round(statistics.mean(m_rand), 4),
        "morb_gain_pp": round((statistics.mean(m_donor) - statistics.mean(m_rand)) * 100.0, 2),
    }
    if q_donor:
        res["qwen_socket_donor_mean"] = round(statistics.mean(q_donor), 4)
        res["qwen_socket_random_mean"] = round(statistics.mean(q_rand), 4)
        res["qwen_gain_pp"] = round((statistics.mean(q_donor) - statistics.mean(q_rand)) * 100.0, 2)
    print(f"[{name:18s}] Guppy={res['guppy_donor_mean']:.4f} | Morb={res['morb_socket_donor_mean']:.4f} (+{res['morb_gain_pp']}pp) | "
          f"Qwen={res.get('qwen_socket_donor_mean', 'N/A')} (+{res.get('qwen_gain_pp', 'N/A')}pp)", flush=True)
    return res


def main() -> None:
    t0 = time.time()
    data_dir = Path(os.environ.get("CGE_DATA_DIR", str(Path.home() / "CGE_DATA")))
    guppy, cfg, tok, *_ = load_guppy(str(data_dir / "models/GuppyLM/GuppyLM_baseline.pt"))
    morb, _, _, *_ = load_guppy(str(data_dir / "validated_models/MorbLM_v0.4b_sft.pt"))
    for m in (guppy, morb):
        for p in m.parameters():
            p.requires_grad_(False)
        m.eval()

    ckpt = torch.load(str(data_dir / "validated_models/FGL01_sae_guppy_L5_4x.pt"), map_location="cpu", weights_only=False)
    layer_idx = int(ckpt["layer"])
    sae = SparseAutoencoder(d_model=int(ckpt["d_model"]), expansion=int(ckpt["expansion"]))
    sae.load_state_dict(ckpt["state_dict"])
    sae.eval()

    qwen_tok, qwen_mdl = None, None
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        qwen_id = "Qwen/Qwen2.5-0.5B-Instruct"
        qwen_tok = AutoTokenizer.from_pretrained(qwen_id)
        qwen_mdl = AutoModelForCausalLM.from_pretrained(qwen_id, dtype=torch.float32).eval()
    except Exception as e:
        print(f"Qwen load warning: {e}", flush=True)

    # Task 1: mem10_abstain
    abstain_cats = {"insufficient_evidence", "contested_conflict"}
    tr1 = build_blind_suite(n_per_cat=15, seed=202601)
    bl1 = {}
    for sd in (202612, 202677, 202699):
        s = build_blind_suite(n_per_cat=10, seed=sd)
        bl1[str(sd)] = (
            [it["user_msg"] for it in s],
            torch.tensor([1 if it["category"] in abstain_cats else 0 for it in s], dtype=torch.long),
        )
    r1 = run_task("mem10_abstain", [it["user_msg"] for it in tr1],
                  torch.tensor([1 if it["category"] in abstain_cats else 0 for it in tr1], dtype=torch.long),
                  bl1, guppy, morb, sae, tok, cfg, layer_idx, qwen_tok, qwen_mdl)

    # Task 2: reasoning_vs_facts
    r_tr = [r["messages"][1]["content"] for r in load_jsonl(Path("datasets/stage5_reasoning_v1/train.jsonl"))[:30]]
    f_tr = [r["messages"][1]["content"] for r in load_jsonl(Path("datasets/stage2_v1/train.jsonl"))[:30]]
    r_bl = [r["messages"][1]["content"] for r in load_jsonl(Path("datasets/stage5_reasoning_v1/blind.jsonl"))[:45]]
    f_bl = [r["messages"][1]["content"] for r in load_jsonl(Path("datasets/stage2_v1/blind.jsonl"))[:45]]
    bl2 = {
        f"chunk{i}": (r_bl[i*15:(i+1)*15] + f_bl[i*15:(i+1)*15], torch.tensor([1]*15 + [0]*15, dtype=torch.long))
        for i in range(3)
    }
    r2 = run_task("reasoning_vs_facts", r_tr + f_tr, torch.tensor([1]*30 + [0]*30, dtype=torch.long),
                  bl2, guppy, morb, sae, tok, cfg, layer_idx, qwen_tok, qwen_mdl)

    # Task 3: negation_detect
    tr3_t, y3_tr = build_negation_split(30, seed=202601)
    bl3 = {str(sd): build_negation_split(15, seed=sd) for sd in (202612, 202677, 202699)}
    r3 = run_task("negation_detect", tr3_t, y3_tr, bl3, guppy, morb, sae, tok, cfg, layer_idx, qwen_tok, qwen_mdl)

    tasks = {"mem10_abstain": r1, "reasoning_vs_facts": r2, "negation_detect": r3}
    all_morb_ok = all(t["morb_gain_pp"] >= 10.0 for t in tasks.values())
    all_qwen_ok = all(t.get("qwen_gain_pp", 0.0) >= 10.0 for t in tasks.values())

    report = {
        "repo_version": "v1.26.0",
        "experiment": "Stage 16.3 — Cross-Model Multifunction Transfer (GuppyLM -> MorbLM -> Qwen2.5-0.5B)",
        "tasks": tasks,
        "overall_verdict": "PASS" if (all_morb_ok and all_qwen_ok) else "PARTIAL",
        "wall_sec": round(time.time() - t0, 2),
    }
    out = Path("reports/stage16_3_multifunction_transfer.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Verdict: {report['overall_verdict']} | Saved: {out} [{report['wall_sec']}s]")


if __name__ == "__main__":
    main()
