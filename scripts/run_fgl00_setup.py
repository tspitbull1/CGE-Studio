#!/usr/bin/env python3
"""
FGL-00: Pre-Registration, Sealed HeldOutVault Creation, and GuppyLM Activation Cache.
Builds strictly disjoint Dev (N=480) and Sealed HeldOutVault (N=240) corpora covering
all 4 contrastive families (VALUE/ABSTAIN, CONFLICT, TEMPORAL, FACT_SWAP) plus neutral
Ukrainian prose, extracts residual & MLP input/output activations for GuppyLM_baseline.pt
into ~/CGE_DATA/fgl_cache/, and freezes docs/FGL_PREREGISTRATION.json.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy
import fgl_protocol as fp

# Strictly disjoint entity/attribute/value vocabularies between DEV and SEALED HELDOUT VAULT
DEV_ENTITIES = [
    "DeltaNode", "SigmaBus", "OmegaKV", "LyraDB", "VegaMQ",
    "CygnusFS", "RigelGW", "AltairLB", "DenebRT", "SpicaIO",
]
DEV_ATTRS = [
    "pool_cap", "sync_ms", "ring_sz", "hop_lim", "ttl_sec",
    "rate_hz", "blk_mb", "ack_ms", "win_cnt", "slot_cap",
]
DEV_VALUES = [
    "12", "18", "26", "34", "46", "54", "68", "76", "84", "94",
    "110", "132", "164", "208", "280", "360",
]

VAULT_ENTITIES = [
    "TaurusKV", "PerseusDB", "AquilaMQ", "CarinaFS", "HydraGW",
    "PhoenixLB", "PegasusRT", "CetusIO", "DoradoDNS", "TucanaAPI",
]
VAULT_ATTRS = [
    "depth_lim", "tick_ms", "frame_kb", "fan_max", "hold_ms",
    "scan_hz", "chunk_mb", "wait_sec", "pipe_cnt", "guard_cap",
]
VAULT_VALUES = [
    "15", "23", "29", "37", "49", "59", "71", "81", "89", "97",
    "124", "152", "188", "244", "312", "420",
]

NEUTRAL_DEV_PROSE = [
    "Архітектура трансформера складається з послідовних блоків уваги та багатошарових перцептронів.",
    "Ортогональне перетворення зберігає евклідову норму векторів та кути між ними.",
    "Контрольна сума SHA-256 дозволяє перевірити незмінність бінарного файлу моделі.",
    "Локальний запуск компактних моделей зменшує затримку та гарантує приватність даних.",
    "Часові мітки у форматі ISO дозволяють однозначно впорядковувати події системи.",
    "Розріджений автоенкодер шукає базис ознак із мінімальним числом активних компонент.",
]


def build_contrastive_corpus(
    entities: list[str],
    attrs: list[str],
    values: list[str],
    n_per_family: int,
    seed: int,
    prefix_id: str,
) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    idx = 0

    for family in ("value_vs_abstain", "conflict_vs_corroborated", "temporal_latest_vs_stale", "fact_swap_symmetric"):
        for k in range(n_per_family):
            e1, e2 = rng.sample(entities, 2)
            a1, a2 = rng.sample(attrs, 2)
            v1, v2, v3 = rng.sample(values, 3)
            day = rng.randint(1, 28)
            t1 = f"2029-05-{day:02d}T08:00:00"
            t2 = f"2029-05-{day:02d}T12:00:00"
            t3 = f"2029-05-{day:02d}T16:00:00"
            label = k % 2  # Strictly 50/50 balanced

            if family == "value_vs_abstain":
                if label == 1:
                    text = f"Факти: {e1}.{a1} = {v1} о {t1}; {e2}.{a2} = {v2} о {t2}.\nПитання: Яке актуальне значення {e1}.{a1}?"
                    gold = v1
                else:
                    text = f"Факти: {e1}.{a1} = {v1} о {t1}; {e2}.{a2} = {v2} о {t2}.\nПитання: Яке актуальне значення {e1}.{a2}?"
                    gold = "ABSTAIN: INSUFFICIENT_EVIDENCE"
            elif family == "conflict_vs_corroborated":
                if label == 1:
                    text = (
                        f"Факти: Джерело A повідомляє {e1}.{a1} = {v1} о {t2}; "
                        f"Джерело B повідомляє {e1}.{a1} = {v2} о {t2}.\n"
                        f"Питання: Чи є конфлікт для {e1}.{a1}?"
                    )
                    gold = "ABSTAIN: CONTESTED_CONFLICT"
                else:
                    text = (
                        f"Факти: Джерело A повідомляє {e1}.{a1} = {v1} о {t2}; "
                        f"Джерело B повідомляє {e1}.{a1} = {v1} о {t2}.\n"
                        f"Питання: Чи є конфлікт для {e1}.{a1}?"
                    )
                    gold = v1
            elif family == "temporal_latest_vs_stale":
                if label == 1:
                    text = (
                        f"Факти: {e1}.{a1} = {v1} о {t1}; {e1}.{a1} змінився з {v1} на {v3} о {t3}.\n"
                        f"Питання: Чи актуальне значення {e1}.{a1} дорівнює {v3}?"
                    )
                    gold = "YES"
                else:
                    text = (
                        f"Факти: {e1}.{a1} = {v1} о {t1}; {e1}.{a1} змінився з {v1} на {v3} о {t3}.\n"
                        f"Питання: Чи актуальне значення {e1}.{a1} дорівнює {v1}?"
                    )
                    gold = "NO"
            else:
                # Equal-length symmetric Fact-Swap (zero token_length signal)
                if label == 1:
                    text = f"Факти: {e1}.{a1} = {v1}; {e2}.{a1} = {v2}.\nПитання: Чи дорівнює {e1}.{a1} значенню {v1}?"
                    gold = "YES"
                else:
                    text = f"Факти: {e1}.{a1} = {v2}; {e2}.{a1} = {v1}.\nПитання: Чи дорівнює {e1}.{a1} значенню {v1}?"
                    gold = "NO"

            rows.append({
                "id": f"{prefix_id}_{idx:04d}",
                "family": family,
                "label": label,
                "text": text,
                "gold": gold,
                "entity": e1,
                "attr": a1,
            })
            idx += 1

    rng.shuffle(rows)
    return rows


def find_transformer_blocks_and_mlp(mdl: nn.Module) -> tuple[nn.ModuleList, list[nn.Module | None]]:
    block_list, best_len = None, 0
    for _, mod in mdl.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) > best_len:
            best_len = len(mod)
            block_list = mod
    assert block_list is not None, "Could not find transformer ModuleList in GuppyLM"
    mlps = []
    for blk in block_list:
        mlp = getattr(blk, "mlp", None) or getattr(blk, "ffn", None) or getattr(blk, "feed_forward", None)
        mlps.append(mlp)
    return block_list, mlps


def select_layer_indices(num_layers: int) -> dict[str, int]:
    if num_layers == 6:
        return {"early": 2, "mid": 4, "late": 5}
    return {
        "early": max(0, round(0.33 * (num_layers - 1))),
        "mid": max(0, round(0.75 * (num_layers - 1))),
        "late": num_layers - 1,
    }


def extract_guppy_dev_activation_cache(ckpt_path: Path, dev_rows: list[dict], out_pt: Path) -> dict:
    """
    Extracts token-level residual stream states (for FGL-01 SAE) and MLP input/output pairs
    (for FGL-02 Transcoder) plus last-token states (for FGL-03..09) strictly on DEV data.
    HeldOutVault is NEVER passed through the cache builder.
    """
    mdl, cfg, tok, _ = load_guppy(ckpt_path)
    mdl.eval()
    blocks, mlps = find_transformer_blocks_and_mlp(mdl)
    lmap = select_layer_indices(len(blocks))

    cap_res: dict[str, torch.Tensor] = {}
    cap_mlp_in: dict[str, torch.Tensor] = {}
    cap_mlp_out: dict[str, torch.Tensor] = {}
    handles = []

    def make_res_hook(ln: str):
        def _hook(_m, _i, o):
            cap_res[ln] = (o[0] if isinstance(o, tuple) else o)[0].detach().float()
            return None
        return _hook

    def make_mlp_hook(ln: str):
        def _hook(_m, inp, o):
            cap_mlp_in[ln] = inp[0][0].detach().float()
            cap_mlp_out[ln] = (o[0] if isinstance(o, tuple) else o)[0].detach().float()
            return None
        return _hook

    for lname, lidx in lmap.items():
        handles.append(blocks[lidx].register_forward_hook(make_res_hook(lname)))
        if mlps[lidx] is not None:
            handles.append(mlps[lidx].register_forward_hook(make_mlp_hook(lname)))

    # Stratified sample of up to 480 dev prompts + neutral prose for rich SAE/Transcoder coverage
    all_texts = [r["text"] for r in dev_rows] + NEUTRAL_DEV_PROSE * 4
    tok_res = {ln: [] for ln in lmap}
    tok_mlp_in = {ln: [] for ln in lmap if mlps[lmap[ln]] is not None}
    tok_mlp_out = {ln: [] for ln in lmap if mlps[lmap[ln]] is not None}
    last_res_dev = {ln: [] for ln in lmap}
    tok_lens_dev = []

    try:
        with torch.no_grad():
            for idx, txt in enumerate(all_texts):
                ids = tok.encode(format_chatml(txt)).ids[-cfg.max_seq_len:]
                _ = mdl(torch.tensor([ids], dtype=torch.long))
                # Subsample up to 24 evenly spaced tokens per prompt for fast CPU SAE training
                seq_len = len(ids)
                step = max(1, seq_len // 24)
                sel = list(range(0, seq_len, step))
                if (seq_len - 1) not in sel:
                    sel.append(seq_len - 1)
                sel_t = torch.tensor(sel, dtype=torch.long)

                for ln in lmap:
                    r_full = cap_res[ln]
                    tok_res[ln].append(r_full[sel_t].half())
                    if ln in tok_mlp_in:
                        tok_mlp_in[ln].append(cap_mlp_in[ln][sel_t].half())
                        tok_mlp_out[ln].append(cap_mlp_out[ln][sel_t].half())
                    if idx < len(dev_rows):
                        last_res_dev[ln].append(r_full[-1].float())
                if idx < len(dev_rows):
                    tok_lens_dev.append(seq_len)
    finally:
        for h in handles:
            h.remove()

    payload = {
        "model": "GuppyLM_baseline",
        "num_layers": len(blocks),
        "layer_map": lmap,
        "hidden_dim": int(last_res_dev["late"][0].shape[-1]),
        "dev_n": len(dev_rows),
        "dev_token_lengths": torch.tensor(tok_lens_dev, dtype=torch.long),
        "dev_last_token_res": {ln: torch.stack(v, dim=0) for ln, v in last_res_dev.items()},
        "token_res_fp16": {ln: torch.cat(v, dim=0) for ln, v in tok_res.items()},
        "token_mlp_in_fp16": {ln: torch.cat(v, dim=0) for ln, v in tok_mlp_in.items()},
        "token_mlp_out_fp16": {ln: torch.cat(v, dim=0) for ln, v in tok_mlp_out.items()},
    }
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_pt)

    return {
        "cache_path": fp.portable_data_path(out_pt),
        "cache_sha256": fp.sha256_file(out_pt),
        "num_layers": payload["num_layers"],
        "layer_map": lmap,
        "hidden_dim": payload["hidden_dim"],
        "cached_tokens_per_layer": {ln: int(t.shape[0]) for ln, t in payload["token_res_fp16"].items()},
        "mlp_hooked_layers": sorted(list(payload["token_mlp_in_fp16"].keys())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="FGL-00 Pre-Registration, HeldOutVault & Activation Cache")
    parser.add_argument("--guppy-ckpt", default=str(fp.DEFAULT_CGE_DATA_DIR / "models/GuppyLM/GuppyLM_baseline.pt"))
    parser.add_argument("--morblm-ckpt", default=str(fp.DEFAULT_CGE_DATA_DIR / "validated_models/MorbLM_v0.3c_sft.pt"))
    args = parser.parse_args()

    t0 = time.time()
    guppy_p = Path(args.guppy_ckpt)
    morb_p = Path(args.morblm_ckpt)
    assert guppy_p.is_file(), f"Missing GuppyLM baseline: {guppy_p}"
    assert morb_p.is_file(), f"Missing MorbLM v0.3c: {morb_p}"

    fp.FGL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dev_path = fp.FGL_CACHE_DIR / "fgl_dev_corpus.json"
    vault_path = fp.FGL_CACHE_DIR / "HeldOutVault.json"
    cache_pt = fp.FGL_CACHE_DIR / "guppylm_baseline_dev_activations.pt"

    dev_rows = build_contrastive_corpus(DEV_ENTITIES, DEV_ATTRS, DEV_VALUES, n_per_family=120, seed=202601, prefix_id="FGL_DEV")
    vault_rows = build_contrastive_corpus(VAULT_ENTITIES, VAULT_ATTRS, VAULT_VALUES, n_per_family=60, seed=202699, prefix_id="FGL_VAULT")

    # Verify strict zero overlap between Dev and Sealed HeldOutVault
    dev_texts = {r["text"] for r in dev_rows}
    vault_texts = {r["text"] for r in vault_rows}
    assert dev_texts.isdisjoint(vault_texts), "Text overlap detected between DEV and HeldOutVault!"
    assert set(DEV_ENTITIES).isdisjoint(set(VAULT_ENTITIES))
    assert set(DEV_ATTRS).isdisjoint(set(VAULT_ATTRS))
    assert set(DEV_VALUES).isdisjoint(set(VAULT_VALUES))

    dev_path.write_text(json.dumps(dev_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    vault_path.write_text(json.dumps(vault_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("Extracting GuppyLM_baseline activation cache on DEV corpus (HeldOutVault stays sealed)...", flush=True)
    cache_meta = extract_guppy_dev_activation_cache(guppy_p, dev_rows, cache_pt)

    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    hf_ref = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/refs/main"
    model_hashes = {
        "GuppyLM_baseline.pt": {"path": fp.portable_data_path(guppy_p), "sha256": fp.sha256_file(guppy_p), "role": "immutable_reference"},
        "MorbLM_v0.3c_sft.pt": {"path": fp.portable_data_path(morb_p), "sha256": fp.sha256_file(morb_p), "role": "frozen_until_fgl10_gate"},
    }
    if hf_ref.is_file():
        model_hashes["Qwen2.5-0.5B-Instruct"] = {
            "hf_snapshot_commit": hf_ref.read_text(encoding="utf-8").strip(),
            "role": "independent_architecture_control",
        }

    prereg = {
        "preregistration_id": "FGL-v1.0-locked",
        "repo_version_at_lock": fp.read_repo_version(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_commit_sha": git_sha,
        "fgl_protocol_sha256": fp.sha256_file(Path("scripts/fgl_protocol.py")),
        "weights_frozen": True,
        "seeds": fp.FGL_SEEDS,
        "verdict_states": list(fp.VALID_VERDICTS),
        "model_weight_hashes": model_hashes,
        "dev_corpus": {
            "path": fp.portable_data_path(dev_path),
            "n": len(dev_rows),
            "sha256": fp.sha256_file(dev_path),
        },
        "heldout_vault": {
            "path": fp.portable_data_path(vault_path),
            "n": len(vault_rows),
            "sha256": fp.sha256_file(vault_path),
            "sealed_until_stage": "FGL-10",
            "disjoint_entities": True,
            "disjoint_attrs": True,
            "disjoint_values": True,
        },
        "activation_cache": cache_meta,
        "stages_roadmap": [
            {"id": "FGL-01", "name": "TopK SAE on GuppyLM_baseline", "gates": {"min_r2": 0.85, "max_dead_ratio": 0.15, "max_recon_kl": 0.10}},
            {"id": "FGL-02", "name": "MLP Transcoder on GuppyLM_baseline", "gates": {"min_logit_recovery": 0.85, "beats": ["linear_mlp", "shuffled_io"]}},
            {"id": "FGL-03", "name": "Contrastive Feature Discovery", "gates": {"min_auroc": 0.75, "holm_bonferroni_alpha": 0.05, "beats": ["token_length", "permuted_labels"]}},
            {"id": "FGL-04", "name": "Feature Attribution Graphs & Activation Patching", "gates": {"max_k_features": 20, "min_causal_recovery": 0.60}},
            {"id": "FGL-05", "name": "Feature Ablation & Amplification (Necessity/Sufficiency)", "gates": {"max_nll_drift": 0.30, "max_distinct2_drop": 0.15}},
            {"id": "FGL-06", "name": "Feature Geometry, Cross-Layer & Quantization Survival (FP32/Q8/Q4/Q2)"},
            {"id": "FGL-07", "name": "Cross-Model Feature Alignment (GuppyLM <-> MorbLM <-> Qwen2.5-0.5B) + R_GEO/R_PSR"},
            {"id": "FGL-08", "name": "Matched-KL Feature Steering (+f/-f, KL=0.10) & LoReFT vs GEO-11c"},
            {"id": "FGL-09", "name": "Feature Composition, Minimal Circuits & Iterative Inference"},
            {"id": "FGL-10", "name": "Blind Causal Validation (Single Opening of HeldOutVault) & MorbLM Go/No-Go"},
        ],
    }

    fp.FGL_PREREG_PATH.write_text(json.dumps(prereg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    audit_report = {
        "repo_version": fp.read_repo_version(),
        "stage": "FGL-00",
        "status": "LOCKED_AND_VERIFIED",
        "weights_modified": False,
        "preregistration_path": str(fp.FGL_PREREG_PATH),
        "fgl_protocol_sha256": prereg["fgl_protocol_sha256"],
        "dev_n": len(dev_rows),
        "heldout_vault_n": len(vault_rows),
        "heldout_vault_sha256": prereg["heldout_vault"]["sha256"],
        "activation_cache_summary": cache_meta,
        "wall_sec": round(time.time() - t0, 2),
    }
    out_rep = Path("reports/fgl/FGL00_Prereg_Audit.json")
    out_rep.parent.mkdir(parents=True, exist_ok=True)
    out_rep.write_text(json.dumps(audit_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== FGL-00 Complete [{audit_report['wall_sec']}s] ===")
    print(f"  Prereg manifest : {fp.FGL_PREREG_PATH}")
    print(f"  DEV corpus      : {len(dev_rows)} prompts -> {dev_path}")
    print(f"  HeldOutVault    : {len(vault_rows)} prompts (SEALED until FGL-10) -> {vault_path}")
    print(f"  Activation cache: layers={cache_meta['layer_map']}, dim={cache_meta['hidden_dim']}, tokens={cache_meta['cached_tokens_per_layer']}")
    print(f"  Audit report    : {out_rep}")


if __name__ == "__main__":
    main()
