#!/usr/bin/env python3
"""
CGE Dual-Window LLM Arena
Self-contained side-by-side comparison arena for local / HuggingFace models.
CPU-first, no weight updates, matches CGE Studio style.
"""

import asyncio
import time
from pathlib import Path
from typing import Optional

import torch
from nicegui import ui, app
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------------------
# Model manager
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
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True,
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
# UI
# ---------------------------------------------------------------------------
left_model = ArenaModel("Left", "Qwen/Qwen2.5-0.5B-Instruct")
right_model = ArenaModel("Right", "Qwen/Qwen2.5-1.5B-Instruct")

@ui.page("/")
def arena_page():
    ui.dark_mode().enable()
    ui.query("body").style("background-color: #0b0d10; color: #e5e7eb;")

    with ui.header().classes("items-center justify-between bg-[#14171d] border-b border-gray-800 px-6"):
        with ui.row().classes("items-center gap-3"):
            ui.label("CGE Dual-Window LLM Arena").classes("text-xl font-bold text-white")
            ui.badge("CPU-first • NO_GO_WEIGHT_UPDATE", color="emerald").classes("text-xs")
        ui.label("v2.4.0+ style").classes("text-xs text-gray-400")

    with ui.column().classes("w-full max-w-7xl mx-auto p-4 gap-4"):
        # Model selection
        with ui.card().classes("w-full bg-[#14171d] border border-gray-800"):
            ui.label("Модели").classes("text-lg font-semibold text-white mb-2")
            with ui.row().classes("w-full gap-4"):
                with ui.column().classes("flex-1"):
                    left_id = ui.input("Ліва модель (HF ID або шлях)", value=left_model.model_id).classes("w-full")
                    left_status = ui.label("не завантажена").classes("text-xs text-amber-400")
                with ui.column().classes("flex-1"):
                    right_id = ui.input("Права модель (HF ID або шлях)", value=right_model.model_id).classes("w-full")
                    right_status = ui.label("не завантажена").classes("text-xs text-amber-400")

            with ui.row().classes("gap-2 mt-2"):
                async def load_both():
                    left_model.model_id = left_id.value
                    right_model.model_id = right_id.value
                    left_status.set_text("завантаження...")
                    right_status.set_text("завантаження...")
                    ok_l = await asyncio.to_thread(left_model.load)
                    ok_r = await asyncio.to_thread(right_model.load)
                    left_status.set_text("готово" if ok_l else f"помилка: {left_model.error[:60]}")
                    right_status.set_text("готово" if ok_r else f"помилка: {right_model.error[:60]}")
                    left_status.classes(replace="text-xs text-emerald-400" if ok_l else "text-xs text-rose-400")
                    right_status.classes(replace="text-xs text-emerald-400" if ok_r else "text-xs text-rose-400")

                ui.button("Завантажити обидві", on_click=load_both, color="emerald").props("unelevated")

        # Prompt + controls
        with ui.card().classes("w-full bg-[#14171d] border border-gray-800"):
            prompt = ui.textarea("Промпт", value="Поясни коротко, що таке causal steering у малих моделях.").classes("w-full")
            with ui.row().classes("w-full items-center gap-4 mt-2"):
                max_tokens = ui.number("max tokens", value=192, min=16, max=1024).classes("w-32")
                temp = ui.slider(min=0.0, max=1.5, value=0.7, step=0.1).props("label-always").classes("flex-1")
                ui.label().bind_text_from(temp, "value", lambda v: f"temp: {v:.1f}")

            generate_btn = ui.button("Генерувати (обидва вікна)", color="blue").classes("mt-2 font-bold")

        # Dual windows
        with ui.row().classes("w-full gap-4"):
            # Left
            with ui.card().classes("flex-1 bg-[#14171d] border border-gray-800 min-h-[420px]"):
                with ui.row().classes("items-center justify-between"):
                    ui.label("Ліве вікно").classes("text-lg font-semibold text-emerald-400")
                    left_meta = ui.label("").classes("text-xs text-gray-400")
                left_out = ui.markdown("*очікування...*").classes("w-full prose prose-invert max-w-none")

            # Right
            with ui.card().classes("flex-1 bg-[#14171d] border border-gray-800 min-h-[420px]"):
                with ui.row().classes("items-center justify-between"):
                    ui.label("Праве вікно").classes("text-lg font-semibold text-blue-400")
                    right_meta = ui.label("").classes("text-xs text-gray-400")
                right_out = ui.markdown("*очікування...*").classes("w-full prose prose-invert max-w-none")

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
            generate_btn.enable()

        generate_btn.on_click(on_generate)

        # Footer note
        ui.label(
            "CPU-first • ваги не змінюються • сумісно з CGE Studio (v1.29.2 / v2.4.0+) • "
            "для локальних Guppy/Morb використовуйте їхні loaders або конвертуйте в HF формат"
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
