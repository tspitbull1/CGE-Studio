import json
import urllib.request
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from scipy.linalg import orthogonal_procrustes

from database.repository import get_conn, update_phase_status
from models.guppy.loader import format_chatml, generate_reply, load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"
OLLAMA_URL = "http://localhost:11434"

def _ollama_post(endpoint: str, payload: dict, timeout: int = 120) -> dict:
    req = urllib.request.Request(
        f"{OLLAMA_URL}{endpoint}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))

def _linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    X = X - X.mean(axis=0, keepdims=True)
    Y = Y - Y.mean(axis=0, keepdims=True)
    hsic = np.linalg.norm(X.T @ Y, ord="fro") ** 2
    norm_x = np.linalg.norm(X.T @ X, ord="fro")
    norm_y = np.linalg.norm(Y.T @ Y, ord="fro")
    denom = norm_x * norm_y
    return float(hsic / denom) if denom > 1e-12 else 0.0

def _get_guppy_vectors(model, config, tokenizer, prompts: list[str]) -> np.ndarray:
    vecs = []
    def _hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        vecs.append(h[0, -1, :].detach().cpu().float().numpy())
    hd = model.blocks[-1].register_forward_hook(_hook)
    try:
        with torch.no_grad():
            for p in prompts:
                ids = tokenizer.encode(format_chatml(p)).ids[: config.max_seq_len]
                if ids:
                    _ = model(torch.tensor([ids], dtype=torch.long))
    finally:
        hd.remove()
    return np.stack(vecs, axis=0)

def _get_donor_embeddings(donor_model: str, prompts: list[str]) -> np.ndarray | None:
    try:
        res = _ollama_post("/api/embed", {"model": donor_model, "input": prompts}, timeout=180)
        embs = res.get("embeddings")
        if embs and len(embs) == len(prompts):
            return np.array(embs, dtype=np.float32)
    except Exception:
        pass
    return None

def run_phase_7_donor_alignment(donor_model: str = "lapa:latest", n_samples: int = 12) -> dict:
    update_phase_status(7, "Виконується")
    items = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Беремо порівну з усіх 4 категорій (diagnostic)
    by_cat = {}
    for it in items:
        if it.get("split") == "diagnostic":
            by_cat.setdefault(it["category"], []).append(it)
    per_cat = max(1, n_samples // max(len(by_cat), 1))
    sample = []
    for cat_items in by_cat.values():
        sample.extend(cat_items[:per_cat])
    sample = sample[:n_samples]
    prompts = [s["prompt"] for s in sample]

    model, config, tokenizer, _ = load_guppy()

    # Рівень 1: Поведінкове порівняння
    behavioral = []
    guppy_hits = 0
    donor_hits = 0
    donor_online = True

    for it in sample:
        g_rep = generate_reply(model, config, tokenizer, it["prompt"], max_new_tokens=32)["text"]
        g_ok = it["expected"].lower() in g_rep.lower()
        guppy_hits += int(g_ok)

        d_rep = ""
        d_ok = False
        if donor_online:
            try:
                out = _ollama_post(
                    "/api/generate",
                    {
                        "model": donor_model,
                        "prompt": it["prompt"],
                        "stream": False,
                        "options": {"num_predict": 32, "temperature": 0.0},
                    },
                    timeout=120,
                )
                d_rep = out.get("response", "").strip()
                d_ok = it["expected"].lower() in d_rep.lower()
                donor_hits += int(d_ok)
            except Exception as e:
                donor_online = False
                d_rep = f"[Ollama недоступна: {e}]"

        behavioral.append({
            "id": it["id"],
            "category": it["category"],
            "prompt": it["prompt"],
            "expected": it["expected"],
            "guppy_reply": g_rep,
            "guppy_ok": g_ok,
            "donor_reply": d_rep,
            "donor_ok": d_ok,
        })

    # Рівень 2: Геометричне вирівнювання (CKA + Orthogonal Procrustes)
    geom_info = {"available": False, "note": "Ембедінги донора недоступні або Ollama офлайн"}
    if donor_online:
        G_mat = _get_guppy_vectors(model, config, tokenizer, prompts)
        D_mat = _get_donor_embeddings(donor_model, prompts)
        if D_mat is not None and len(G_mat) == len(D_mat) and len(G_mat) >= 6:
            cka_val = _linear_cka(G_mat, D_mat)
            # Зводимо обидві матриці до спільної розмірності через SVD/PCA (k=min(6, N-2))
            k = min(6, len(G_mat) - 2, G_mat.shape[1], D_mat.shape[1])
            Gc = G_mat - G_mat.mean(axis=0, keepdims=True)
            Dc = D_mat - D_mat.mean(axis=0, keepdims=True)
            Ug, Sg, _ = np.linalg.svd(Gc, full_matrices=False)
            Ud, Sd, _ = np.linalg.svd(Dc, full_matrices=False)
            G_red = Ug[:, :k] * Sg[:k]
            D_red = Ud[:, :k] * Sd[:k]
            G_red /= (np.linalg.norm(G_red, axis=1, keepdims=True) + 1e-8)
            D_red /= (np.linalg.norm(D_red, axis=1, keepdims=True) + 1e-8)

            split_i = max(4, int(len(G_red) * 0.7))
            R, scale = orthogonal_procrustes(G_red[:split_i], D_red[:split_i])
            train_res = float(np.linalg.norm(G_red[:split_i] @ R - D_red[:split_i]) / split_i)
            held_res = float(np.linalg.norm(G_red[split_i:] @ R - D_red[split_i:]) / max(len(G_red) - split_i, 1))

            geom_info = {
                "available": True,
                "cka_linear": round(cka_val, 4),
                "procrustes_dim": k,
                "procrustes_train_residual": round(train_res, 4),
                "procrustes_heldout_residual": round(held_res, 4),
                "donor_embed_dim": int(D_mat.shape[1]),
                "guppy_hidden_dim": int(G_mat.shape[1]),
            }

    exp_id = "EXP-DONOR-001"
    out_dir = DATA_DIR / "donor_analysis" / exp_id
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "exp_id": exp_id,
        "donor_model": donor_model,
        "donor_online": donor_online,
        "evaluated_at": datetime.now().isoformat(),
        "samples": len(sample),
        "guppy_accuracy": round((guppy_hits / len(sample)) * 100, 2),
        "donor_accuracy": round((donor_hits / len(sample)) * 100, 2) if donor_online else None,
        "geometry_alignment": geom_info,
    }
    (out_dir / "donor_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "behavioral_comparison.jsonl").write_text(
        "\n".join(json.dumps(b, ensure_ascii=False) for b in behavioral) + "\n", encoding="utf-8"
    )

    lines = [
        f"# Donor Alignment Report: GuppyLM vs {donor_model} (Фаза 7)",
        "",
        f"- **Статус донора:** {'Онлайн (Ollama)' if donor_online else 'Офлайн / недоступний'}",
        f"- **Рівень 1 (Поведінка, {len(sample)} фраз):** GuppyLM = **{summary['guppy_accuracy']}%** | {donor_model} = **{summary['donor_accuracy']}%**",
        f"- **Рівень 2 (Геометрія):** `{json.dumps(geom_info, ensure_ascii=False)}`",
    ]
    (out_dir / "Donor_Alignment_Report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    with get_conn() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO experiments
               (exp_id, phase_id, model_name, hypothesis, intervention, status, metrics_json, evidence_status)
               VALUES (?, 7, ?, 'Дворівневе порівняння GuppyLM та LapaLM', 'donor_alignment', 'Успішно', ?, 'Спостереження')""",
            (exp_id, f"GuppyLM_vs_{donor_model}", json.dumps(summary, ensure_ascii=False)),
        )
        conn.commit()

    update_phase_status(7, "Успішно")
    return summary
