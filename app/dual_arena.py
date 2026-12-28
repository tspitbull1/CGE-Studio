#!/usr/bin/env python3
"""
CGE Dual-Window LLM Arena (enhanced)
- Select from all installed / cached / local LLMs
- Auto-save comparison results
- Optional auto-push to GitHub
CPU-first, NO_GO_WEIGHT_UPDATE
"""

import asyncio
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict

import torch
from nicegui import ui
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = REPO_ROOT / "reports" / "arena"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

MODELS_CONFIG = REPO_ROOT / "app" / "arena_models.json"

# ---------------------------------------------------------------------------
# Model discovery
# ---------------------------------------------------------------------------
def discover_models() -> List[Dict[str, str]]:
    """Return list of {id, label, source} for all discoverable models."""
    found: List[Dict[str, str]] = []
    seen = set()

    def add(mid: str, label: str, source: str):
        if mid not in seen:
            seen.add(mid)
            found.append({"id": mid, "label": label, "source": source})

    # 1. User-defined list (arena_models.json)
    if MODELS_CONFIG.exists():
        try:
            cfg = json.loads(MODELS_CONFIG.read_text(encoding="utf-8"))
            for item in cfg.get("models", []):
                add(item["id"], item.get("label", item["id"]), "config")
        except Exception:
            pass

    # 2. Hugging Face cache
    hf_cache = Path.home() / ".cache" / "huggingface" / "hub"
    if hf_cache.exists():
        for d in hf_cache.glob("models--*"):
            name = d.name.replace("models--", "").replace("--", "/")
            if name and "/" in name:
                add(name, name, "hf-cache")

    # 3. Local directories
    candidates = [
        Path.home() / "CGE_DATA" / "models",
        REPO_ROOT / "models",
        Path.home() / "models",
    ]
    for base in candidates:
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if p.is_dir() and ((p / "config.json").exists() or (p / "pytorch_model.bin").exists() or (p / "model.safetensors").exists()):
                add(str(p), p.name, "local")

    # 4. Defaults
    if not found:
        add("Qwen/Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B-Instruct", "default")
        add("Qwen/Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B-Instruct", "default")

    return sorted(found, key=lambda x: x["label"].lower())


# ---------------------------------------------------------------------------
# Model wrapper
# ---------------------------------------------------------------------------
class ArenaModel:
    def __init__(self, name: str, model_id: str, device: str = "cpu"):
        self.name = name
        self.model_id = model_id
        self.device = device
        self.model = None
        self.tokenizer = None
        self.loaded = False
        self.error: Optional[str] = None

    def load(self) -> bool:
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
            ).to(self.device)
            self.model.eval()
            self.loaded = True
            self.error = None
            return True
        except Exception as e:
            self.error = str(e)
            self.loaded = False
            return False

    async def generate(self, prompt: str, max_new_tokens: int = 256, temperature: float = 0.7) -> dict:
        if not self.loaded:
            return {"text": f"[ERROR] Model not loaded: {self.error or 'unknown'}", "time": 0.0, "tokens": 0, "tps": 0.0}

        try:
            messages = [{"role": "user", "content": prompt}]
            if hasattr(self.tokenizer, "apply_chat_template"):
                text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            else:
                text = f"User: {prompt}\nAssistant:"

            inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
            t0 = time.perf_counter()

            with torch.no_grad():
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature if temperature > 0 else None,
                    do_sample=temperature > 0,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )

            elapsed = time.perf_counter() - t0
            new_tokens = output[0][inputs.input_ids.shape[1]:]
            reply = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            n_tokens = len(new_tokens)
            tps = n_tokens / elapsed if elapsed > 0 else 0.0

            return {"text": reply, "time": elapsed, "tokens": n_tokens, "tps": tps}
        except Exception as e:
            return {"text": f"[GENERATION ERROR] {e}", "time": 0.0, "tokens": 0, "tps": 0.0}


# ---------------------------------------------------------------------------
# Results persistence + optional GitHub push
# ---------------------------------------------------------------------------
def save_result(prompt: str, left_id: str, right_id: str, res_l: dict, res_r: dict, meta: dict) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = REPORTS_DIR / f"arena_{ts}"
    payload = {
        "timestamp": datetime.now().isoformat(),
        "prompt": prompt,
        "left_model": left_id,
        "right_model": right_id,
        "left": res_l,
        "right": res_r,
        "meta": meta,
        "policy": "NO_GO_WEIGHT_UPDATE",
        "core_version": "v1.29.2",
    }
    json_path = base.with_suffix(".json")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md = f"""# Arena Comparison {ts}

**Prompt:** {prompt}

| Side | Model | Tokens | Time | tok/s |
|------|-------|--------|------|-------|
| Left | `{left_id}` | {res_l.get('tokens',0)} | {res_l.get('time',0):.2f}s | {res_l.get('tps',0):.1f} |
| Right | `{right_id}` | {res_r.get('tokens',0)} | {res_r.get('time',0):.2f}s | {res_r.get('tps',0):.1f} |

## Left
{res_l.get('text','')}

## Right
{res_r.get('text','')}
"""
    md_path = base.with_suffix(".md")
    md_path.write_text(md, encoding="utf-8")
    return json_path


def try_git_push(message: str) -> str:
    """Try to commit and push reports if inside a git repo with credentials."""
    try:
        import subprocess
        cwd = str(REPO_ROOT)
        r = subprocess.run(["git", "status", "--porcelain", "reports/arena"], cwd=cwd, capture_output=True, text=True)
        if not r.stdout.strip():
            return "no changes"
        subprocess.run(["git", "add", "reports/arena"], cwd=cwd, check=True)
        subprocess.run(["git", "commit", "-m", message], cwd=cwd, check=True)
        r2 = subprocess.run(["git", "push"], cwd=cwd, capture_output=True, text=True)
        if r2.returncode == 0:
            return "pushed"
        return f"commit ok, push failed: {r2.stderr[:200]}"
    except Exception as e:
        return f"git error: {e}"


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
AVAILABLE = discover_models()
left_model = ArenaModel("Left", AVAILABLE[0]["id"] if AVAILABLE else "")
right_model = ArenaModel("Right", AVAILABLE[1]["id"] if len(AVAILABLE) > 1 else (AVAILABLE[0]["id"] if AVAILABLE else ""))

@ui.page("/")
def arena_page():
    ui.dark_mode().enable()
    ui.query("body").style("background-color: #0b0d10; color: #e5e7eb;")

    with ui.header().classes("items-center justify-between bg-[#14171d] border-b border-gray-800 px-6"):
        with ui.row().classes("items-center gap-3"):
            ui.label("CGE Dual-Window LLM Arena").classes("text-xl font-bold text-white")
            ui.badge("CPU-first • NO_GO_WEIGHT_UPDATE", color="emerald").classes("text-xs")
        ui.label(f"{len(AVAILABLE)} models discovered").classes("text-xs text-gray-400")

    with ui.column().classes("w-full max-w-7xl mx-auto p-4 gap-4"):
        # Model selection
        with ui.card().classes("w-full bg-[#14171d] border border-gray-800"):
            ui.label("Моделі (всі встановлені / кешовані / локальні)").classes("text-lg font-semibold text-white mb-2")
            options = {m["id"]: f"{m['label']}  ({m['source']})" for m in AVAILABLE}
            with ui.row().classes("w-full gap-4"):
                with ui.column().classes("flex-1"):
                    left_sel = ui.select(options, value=left_model.model_id, label="Ліва модель").classes("w-full")
                    left_status = ui.label("не завантажена").classes("text-xs text-amber-400")
                with ui.column().classes("flex-1"):
                    right_sel = ui.select(options, value=right_model.model_id, label="Права модель").classes("w-full")
                    right_status = ui.label("не завантажена").classes("text-xs text-amber-400")

            with ui.row().classes("gap-2 mt-2"):
                async def load_both():
                    left_model.model_id = left_sel.value
                    right_model.model_id = right_sel.value
                    left_status.set_text("завантаження...")
                    right_status.set_text("завантаження...")
                    ok_l = await asyncio.to_thread(left_model.load)
                    ok_r = await asyncio.to_thread(right_model.load)
                    left_status.set_text("готово" if ok_l else f"помилка: {(left_model.error or '')[:80]}")
                    right_status.set_text("готово" if ok_r else f"помилка: {(right_model.error or '')[:80]}")
                    left_status.classes(replace="text-xs text-emerald-400" if ok_l else "text-xs text-rose-400")
                    right_status.classes(replace="text-xs text-emerald-400" if ok_r else "text-xs text-rose-400")

                ui.button("Завантажити обидві", on_click=load_both, color="emerald").props("unelevated")
                ui.button("Оновити список моделей", on_click=lambda: ui.navigate.reload()).props("outline")

        # Prompt + controls
        with ui.card().classes("w-full bg-[#14171d] border border-gray-800"):
            prompt = ui.textarea("Промпт", value="Поясни коротко, що таке causal steering у малих моделях.").classes("w-full")
            with ui.row().classes("w-full items-center gap-4 mt-2"):
                max_tokens = ui.number("max tokens", value=192, min=16, max=1024).classes("w-32")
                temp = ui.slider(min=0.0, max=1.5, value=0.7, step=0.1).props("label-always").classes("flex-1")
                ui.label().bind_text_from(temp, "value", lambda v: f"temp: {v:.1f}")
                auto_push = ui.checkbox("Авто-пуш на GitHub", value=False)

            generate_btn = ui.button("Генерувати (обидва вікна)", color="blue").classes("mt-2 font-bold")

        # Dual windows
        with ui.row().classes("w-full gap-4"):
            with ui.card().classes("flex-1 bg-[#14171d] border border-gray-800 min-h-[420px]"):
                with ui.row().classes("items-center justify-between"):
                    ui.label("Ліве вікно").classes("text-lg font-semibold text-emerald-400")
                    left_meta = ui.label("").classes("text-xs text-gray-400")
                left_out = ui.markdown("*очікування...*").classes("w-full prose prose-invert max-w-none")

            with ui.card().classes("flex-1 bg-[#14171d] border border-gray-800 min-h-[420px]"):
                with ui.row().classes("items-center justify-between"):
                    ui.label("Праве вікно").classes("text-lg font-semibold text-blue-400")
                    right_meta = ui.label("").classes("text-xs text-gray-400")
                right_out = ui.markdown("*очікування...*").classes("w-full prose prose-invert max-w-none")

        result_info = ui.label("").classes("text-xs text-gray-500")

        async def on_generate():
            if not left_model.loaded or not right_model.loaded:
                ui.notify("Спочатку завантажте обидві моделі", type="warning")
                return

            generate_btn.disable()
            left_out.set_content("*генерується...*")
            right_out.set_content("*генерується...*")
            left_meta.set_text("")
            right_meta.set_text("")

            p = prompt.value.strip()
            mt = int(max_tokens.value)
            t = float(temp.value)

            res_l, res_r = await asyncio.gather(
                left_model.generate(p, mt, t),
                right_model.generate(p, mt, t),
            )

            left_out.set_content(res_l["text"] or "*порожньо*")
            right_out.set_content(res_r["text"] or "*порожньо*")
            left_meta.set_text(f"{res_l['tokens']} tok · {res_l['time']:.1f}s · {res_l['tps']:.1f} tok/s")
            right_meta.set_text(f"{res_r['tokens']} tok · {res_r['time']:.1f}s · {res_r['tps']:.1f} tok/s")

            # Save results
            saved = save_result(
                p, left_model.model_id, right_model.model_id, res_l, res_r,
                {"max_tokens": mt, "temperature": t}
            )
            msg = f"Збережено: {saved.name}"
            if auto_push.value:
                push_status = await asyncio.to_thread(try_git_push, f"arena: {left_model.model_id} vs {right_model.model_id}")
                msg += f" | GitHub: {push_status}"
            result_info.set_text(msg)
            ui.notify("Результат збережено" + (" і запушено" if auto_push.value else ""), type="positive")
            generate_btn.enable()

        generate_btn.on_click(on_generate)

        ui.label(
            "CPU-first • ваги не змінюються • результати → reports/arena/ • "
            "для авто-пушу потрібен git remote + credentials • "
            "додайте моделі в app/arena_models.json"
        ).classes("text-xs text-gray-500 text-center mt-2")


if __name__ in {"__main__", "__mp_main__"}:
    ui.run(
        title="CGE Dual-Window LLM Arena",
        host="0.0.0.0",
        port=8091,
        reload=False,
        show=False,
        dark=True,
    )
