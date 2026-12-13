import sys
import time
from pathlib import Path
import torch
from tokenizers import Tokenizer

GUPPY_ROOT = Path.home() / "guppylm"

def format_chatml(prompt: str) -> str:
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"

def load_guppy(ckpt_path: str | Path | None = None):
    if str(GUPPY_ROOT) not in sys.path:
        sys.path.insert(0, str(GUPPY_ROOT))

    from guppylm.model import GuppyConfig, GuppyLM

    weight_path = Path(ckpt_path) if ckpt_path else (GUPPY_ROOT / "checkpoints" / "best_model.pt")
    if not weight_path.exists():
        raise FileNotFoundError(f"Чекпоінт не знайдено: {weight_path}")

    ckpt = torch.load(str(weight_path), map_location="cpu", weights_only=False)
    config = GuppyConfig(**ckpt["config"])
    model = GuppyLM(config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tok_candidates = [
        GUPPY_ROOT / "data" / "tokenizer.json",
        GUPPY_ROOT / "docs" / "tokenizer.json",
    ]
    tok_path = next((p for p in tok_candidates if p.exists()), None)
    if tok_path is None:
        raise FileNotFoundError("Файл tokenizer.json не знайдено в ~/guppylm")

    tokenizer = Tokenizer.from_file(str(tok_path))
    return model, config, tokenizer, weight_path

def generate_reply(model, config, tokenizer, prompt: str, max_new_tokens: int = 40) -> dict:
    chat_prompt = format_chatml(prompt)
    encoded = tokenizer.encode(chat_prompt)
    ids = encoded.ids if hasattr(encoded, "ids") else encoded
    ids = ids[-(config.max_seq_len - max_new_tokens):]
    x = torch.tensor([ids], dtype=torch.long)

    im_end_id = tokenizer.token_to_id("<|im_end|>")
    stop_ids = {config.eos_id}
    if im_end_id is not None:
        stop_ids.add(im_end_id)

    t0 = time.perf_counter()
    generated = []
    with torch.no_grad():
        for _ in range(max_new_tokens):
            if x.size(1) >= config.max_seq_len:
                break
            logits = model(x)
            if isinstance(logits, tuple):
                logits = logits[0]
            next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            tok_val = next_id.item()
            if tok_val in stop_ids:
                break
            generated.append(tok_val)
            x = torch.cat([x, next_id], dim=1)

    dt = time.perf_counter() - t0
    text = tokenizer.decode(generated).replace("<|im_end|>", "").strip()
    return {
        "text": text,
        "in_tokens": len(ids),
        "out_tokens": len(generated),
        "elapsed_sec": dt,
        "tok_per_sec": (len(generated) / dt) if dt > 0 else 0.0,
    }
