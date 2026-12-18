import argparse, hashlib, json
from pathlib import Path
import torch

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def load_state(path: Path):
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(path), device="cpu")
    obj = torch.load(str(path), map_location="cpu")
    if isinstance(obj, dict) and "state_dict" in obj:
        return obj["state_dict"]
    if isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], dict):
        return obj["model"]
    return obj

def summarize(state: dict, path: Path):
    layers = {}
    total = 0
    dtypes = set()
    for k, v in state.items():
        if not torch.is_tensor(v):
            continue
        n = v.numel()
        total += n
        dtypes.add(str(v.dtype))
        prefix = ".".join(k.split(".")[:2])
        layers[prefix] = layers.get(prefix, 0) + n
    return {
        "file": str(path),
        "sha256": sha256_file(path),
        "total_params": total,
        "dtypes": sorted(dtypes),
        "num_tensors": len(state),
        "by_prefix": layers,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--guppy", required=True, type=Path)
    ap.add_argument("--morb", required=True, type=Path)
    ap.add_argument("--out", default=Path("audit"), type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    g_state = load_state(args.guppy)
    m_state = load_state(args.morb)

    g_info = summarize(g_state, args.guppy)
    m_info = summarize(m_state, args.morb)

    (args.out / "guppylm_architecture.json").write_text(json.dumps(g_info, indent=2, ensure_ascii=False))
    (args.out / "morblm_architecture.json").write_text(json.dumps(m_info, indent=2, ensure_ascii=False))

    diffs = []
    for k in sorted(set(g_state) | set(m_state)):
        if k not in g_state or k not in m_state:
            diffs.append({"key": k, "status": "missing_in_one"})
            continue
        gv, mv = g_state[k], m_state[k]
        if not (torch.is_tensor(gv) and torch.is_tensor(mv)):
            continue
        if gv.shape != mv.shape or gv.dtype != mv.dtype:
            diffs.append({"key": k, "status": "shape_or_dtype_mismatch"})
            continue
        delta = (mv.float() - gv.float())
        l2 = float(torch.linalg.vector_norm(delta).item())
        if l2 > 0:
            diffs.append({"key": k, "l2_diff": l2, "max_abs": float(delta.abs().max().item())})

    diffs.sort(key=lambda x: x.get("l2_diff", 1e18), reverse=True)
    (args.out / "weight_diff.json").write_text(json.dumps({"changed_count": len(diffs), "top_diffs": diffs[:200]}, indent=2))
    print(f"Guppy params: {g_info['total_params']:,} | Morb params: {m_info['total_params']:,} | Changed tensors: {len(diffs)}")

if __name__ == "__main__":
    main()
