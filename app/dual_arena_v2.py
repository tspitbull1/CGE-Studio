#!/usr/bin/env python3
"""Isolated CGE Dual-Window Arena v2.4.1. Legacy app/dual_arena.py is untouched."""
from __future__ import annotations
import asyncio, json, uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from nicegui import ui
from app.arena_backends import ModelProfile, check_backend, generate

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "app" / "arena_models_v2.json"
REPORTS = ROOT / "reports" / "arena"

def load_profiles() -> list[ModelProfile]:
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    profiles = [ModelProfile(**item) for item in raw.get("profiles", [])]
    if len(profiles) < 2: raise ValueError("app/arena_models_v2.json must contain at least two profiles")
    for p in profiles: p.validate()
    if len({p.name for p in profiles}) != len(profiles): raise ValueError("Profile names must be unique")
    return profiles

def save_report(prompt: str, a: ModelProfile, b: ModelProfile, ra: dict[str, Any], rb: dict[str, Any], settings: dict[str, Any]) -> Path:
    run_id = uuid.uuid4().hex
    now = datetime.now(timezone.utc)
    payload = {"schema_version":"1.0","run_id":run_id,"timestamp_utc":now.isoformat(),"prompt":prompt,
        "profile_a":a.public_dict(),"profile_b":b.public_dict(),"result_a":ra,"result_b":rb,
        "settings":settings,"policy":"NO_GO_WEIGHT_UPDATE",
        "note":"Inference is performed by external local backends; Arena does not load or modify model weights."}
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"arena_{now:%Y%m%d_%H%M%S}_{run_id[:8]}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
    tmp.replace(path)
    md = path.with_suffix(".md")
    mdtmp = md.with_suffix(".md.tmp")
    mdtmp.write_text(
        f"# Arena run {run_id}\n\nUTC: {now.isoformat()}\n\nPrompt: {prompt}\n\n"
        f"| Metric | A | B |\n|---|---:|---:|\n"
        f"| Status | {ra.get('status')} | {rb.get('status')} |\n"
        f"| Model | {a.backend}/{a.model} | {b.backend}/{b.model} |\n"
        f"| Seconds | {ra.get('elapsed_seconds')} | {rb.get('elapsed_seconds')} |\n"
        f"| Completion tokens | {ra.get('completion_tokens')} | {rb.get('completion_tokens')} |\n"
        f"| Tokens/sec | {ra.get('tokens_per_second')} | {rb.get('tokens_per_second')} |\n\n"
        f"## A\n\n{ra.get('text') or ra.get('error') or '(empty)'}\n\n"
        f"## B\n\n{rb.get('text') or rb.get('error') or '(empty)'}\n",encoding="utf-8")
    mdtmp.replace(md)
    return path

@ui.page("/")
def arena_page() -> None:
    ui.dark_mode().enable()
    ui.query("body").style("background:#0b0d10;color:#e5e7eb")
    profiles = load_profiles()
    by_name = {p.name:p for p in profiles}
    names = [p.name for p in profiles]
    with ui.header().classes("items-center justify-between bg-[#14171d]"):
        ui.label("CGE Dual-Window LLM Arena · v2.4.1").classes("text-lg font-bold")
        ui.badge("NO_GO_WEIGHT_UPDATE",color="positive")
    with ui.column().classes("w-full max-w-7xl mx-auto p-4 gap-4"):
        ui.label("Arena надсилає запити до локальних inference-серверів і не завантажує ваги моделей у власний процес.").classes("text-sm text-gray-400")
        with ui.card().classes("w-full bg-[#14171d]"):
            with ui.row().classes("w-full gap-4"):
                sel_a = ui.select(names,value=names[0],label="Модель A").classes("flex-1")
                sel_b = ui.select(names,value=names[1],label="Модель B").classes("flex-1")
            status = ui.label("Сервери ще не перевірені").classes("text-xs text-gray-400")
            async def health() -> None:
                a,b = by_name[sel_a.value],by_name[sel_b.value]
                x,y = await asyncio.gather(asyncio.to_thread(check_backend,a),asyncio.to_thread(check_backend,b))
                status.set_text(f"A: {x} | B: {y}")
            ui.button("Перевірити сервери",on_click=health).props("outline")
        with ui.card().classes("w-full bg-[#14171d]"):
            prompt = ui.textarea("Спільний промпт",value="Поясни причинне steering у малих мовних моделях. Наведи приклад та обмеження.").classes("w-full")
            system = ui.textarea("System prompt",value="Відповідай українською. Якщо не знаєш — прямо скажи.").classes("w-full")
            with ui.row().classes("items-center gap-4"):
                max_tokens = ui.number("Max tokens",value=256,min=1,max=8192).classes("w-32")
                temperature = ui.number("Temperature",value=0,min=0,max=2,step=0.1).classes("w-32")
                seed = ui.number("Seed",value=42,min=0,max=2147483647).classes("w-32")
                parallel = ui.checkbox("Паралельно (може збільшити конкуренцію за CPU)",value=False)
            run = ui.button("Запустити порівняння",color="primary")
        with ui.row().classes("w-full gap-4 items-stretch"):
            with ui.card().classes("flex-1 bg-[#14171d] min-w-0"):
                out_a = ui.markdown("*Очікування запуску…*").classes("w-full")
                meta_a = ui.label("").classes("text-xs text-gray-400")
            with ui.card().classes("flex-1 bg-[#14171d] min-w-0"):
                out_b = ui.markdown("*Очікування запуску…*").classes("w-full")
                meta_b = ui.label("").classes("text-xs text-gray-400")
        info = ui.label("").classes("text-sm text-gray-400")
        async def compare() -> None:
            p = (prompt.value or "").strip()
            if not p: ui.notify("Введи промпт",type="warning"); return
            if sel_a.value == sel_b.value: ui.notify("Обери дві різні конфігурації",type="warning"); return
            a,b = by_name[sel_a.value],by_name[sel_b.value]
            run.disable()
            out_a.set_content("*Генерація…*"); out_b.set_content("*Генерація…*")
            try:
                args = {"max_tokens":int(max_tokens.value),"temperature":float(temperature.value),"seed":int(seed.value),"system_prompt":system.value or ""}
                if parallel.value:
                    ra,rb = await asyncio.gather(asyncio.to_thread(generate,a,p,**args),asyncio.to_thread(generate,b,p,**args))
                else:
                    ra = await asyncio.to_thread(generate,a,p,**args)
                    rb = await asyncio.to_thread(generate,b,p,**args)
                da,db = ra.to_dict(),rb.to_dict()
                out_a.set_content(da["text"] or f"**{da['status']}** — {da.get('error','')}")
                out_b.set_content(db["text"] or f"**{db['status']}** — {db.get('error','')}")
                meta_a.set_text(f"{da['status']} · {da['elapsed_seconds']:.2f}s · {da.get('completion_tokens')} tokens · {da.get('tokens_per_second')} tok/s")
                meta_b.set_text(f"{db['status']} · {db['elapsed_seconds']:.2f}s · {db.get('completion_tokens')} tokens · {db.get('tokens_per_second')} tok/s")
                saved = save_report(p,a,b,da,db,args|{"parallel":bool(parallel.value)})
                info.set_text(f"Збережено: {saved.relative_to(ROOT)}")
                ui.notify("Звіт збережено. Помилки генерації не є перемогою моделі." if da["status"]!="SUCCESS" or db["status"]!="SUCCESS" else "Порівняння завершено",type="warning" if da["status"]!="SUCCESS" or db["status"]!="SUCCESS" else "positive")
            except Exception as exc: ui.notify(f"Помилка Arena: {exc}",type="negative")
            finally: run.enable()
        run.on_click(compare)

if __name__ in {"__main__","__mp_main__"}:
    ui.run(title="CGE Dual-Window LLM Arena",host="127.0.0.1",port=8091,reload=False,show=False,dark=True)
