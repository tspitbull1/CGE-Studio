import gc
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

class UniversalModelAdapter:
    """Універсальний адаптер із реальною архітектурною діагностикою та тестом хуків."""

    def __init__(self, model_id: str):
        self.model_id = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)
        self.model.eval()
        self.blocks = self._detect_blocks()
        self.profile = self.diagnose_architecture()

    def _detect_blocks(self):
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model.layers
        if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            return self.model.transformer.h
        if hasattr(self.model, "blocks"):
            return self.model.blocks
        raise RuntimeError(f"Не вдалося виявити Transformer-блоки для {self.model_id}")

    def diagnose_architecture(self) -> dict:
        b0 = self.blocks[0]
        norm_type = "unknown"
        for name, mod in b0.named_modules():
            cls = mod.__class__.__name__
            if "RMSNorm" in cls or "LayerNorm" in cls:
                norm_type = cls
                break

        ffn_down = None
        for attr in ("mlp.down_proj", "mlp.c_proj", "ffn.down"):
            obj = b0
            ok = True
            for part in attr.split("."):
                if hasattr(obj, part):
                    obj = getattr(obj, part)
                else:
                    ok = False
                    break
            if ok:
                ffn_down = attr
                break

        final_norm = "model.norm" if (hasattr(self.model, "model") and hasattr(self.model.model, "norm")) else "other"
        hidden_size = getattr(self.model.config, "hidden_size", getattr(self.model.config, "n_embd", -1))

        return {
            "model_id": self.model_id,
            "arch_class": self.model.__class__.__name__,
            "num_layers": len(self.blocks),
            "hidden_size": int(hidden_size),
            "norm_type": norm_type,
            "ffn_down_path": ffn_down,
            "final_norm": final_norm,
            "dtype": str(next(self.model.parameters()).dtype),
        }

    def verify_hook_integrity(self, hook_fn) -> dict:
        """Перевіряє, що хук на останньому блоці працює без NaN і зберігає норму вектора."""
        inp = self.tokenizer("Test hook integrity.", return_tensors="pt")
        acts_before, acts_after = [], []

        def _cap_b(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            acts_before.append(h[0, -1, :].detach().clone())

        def _cap_a(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            acts_after.append(h[0, -1, :].detach().clone())

        hb = self.blocks[-1].register_forward_hook(_cap_b)
        with torch.no_grad():
            _ = self.model(**inp)
        hb.remove()

        hh = self.blocks[-1].register_forward_hook(hook_fn)
        ha = self.blocks[-1].register_forward_hook(_cap_a)
        with torch.no_grad():
            _ = self.model(**inp)
        ha.remove()
        hh.remove()

        v0, v1 = acts_before[0], acts_after[0]
        has_nan = bool(torch.isnan(v1).any() or torch.isinf(v1).any())
        norm_diff = float(abs(v1.norm().item() - v0.norm().item()) / (v0.norm().item() + 1e-8))
        cos_sim = float(torch.nn.functional.cosine_similarity(v0.unsqueeze(0), v1.unsqueeze(0)).item())
        ok = (not has_nan) and (norm_diff < 1e-3)
        return {"ok": ok, "has_nan": has_nan, "rel_norm_diff": round(norm_diff, 6), "cos_before_after": round(cos_sim, 6)}

    def format_prompt(self, prompt: str) -> str:
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            msgs = [{"role": "user", "content": prompt}]
            return self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return f"User: {prompt}\nAssistant:"

    def capture_last_block(self, prompts: list[str], hook_fn=None):
        acts = []
        def _cap(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            acts.append(h[0, -1, :].detach().cpu().float().numpy())

        hh = self.blocks[-1].register_forward_hook(hook_fn) if hook_fn is not None else None
        hc = self.blocks[-1].register_forward_hook(_cap)
        try:
            with torch.no_grad():
                for p in prompts:
                    inp = self.tokenizer(self.format_prompt(p), return_tensors="pt", truncation=True, max_length=128)
                    _ = self.model(**inp)
        finally:
            hc.remove()
            if hh is not None:
                hh.remove()
        import numpy as np
        return np.stack(acts, axis=0)

    def generate_reply(self, prompt: str, max_new_tokens: int = 24) -> dict:
        t0 = time.perf_counter()
        text_in = self.format_prompt(prompt)
        inp = self.tokenizer(text_in, return_tensors="pt", truncation=True, max_length=128)
        in_len = inp["input_ids"].shape[1]
        with torch.no_grad():
            out = self.model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_ids = out[0][in_len:]
        reply = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        return {"text": reply, "elapsed_sec": time.perf_counter() - t0, "out_tokens": len(new_ids)}

    def unload(self):
        del self.model
        del self.tokenizer
        gc.collect()
