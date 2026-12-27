import app.reports_viewer  # noqa: F401
import asyncio
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nicegui import ui
from causal.hypothesis_agent import get_all_hypotheses, propose_next_hypothesis
from core.resource_monitor import get_system_metrics
from database.repository import init_db
from database.v13_repo import init_v13_db

init_db()
init_v13_db()
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path.home() / "CGE_DATA"

HYP_COLORS = {
    "Нова": "text-blue-400",
    "В роботі": "text-amber-400",
    "Підтверджена локально": "text-emerald-400 font-semibold",
    "Кандидат на універсальність": "text-teal-400 font-semibold",
    "Універсально підтверджена": "text-green-400 font-bold",
    "Спростована": "text-rose-400 font-semibold",
    "Невизначена": "text-gray-400",
}

REPORTS = {
    "🌐 Етап B (SmolLM2)": DATA_DIR / "knowledge_base/StageB_CrossArch_Report.md",
    "🧪 Етап A (Causal Core)": DATA_DIR / "knowledge_base/StageA_Verification_Report.md",
    "🔓 Аудит HeldOutVault": DATA_DIR / "knowledge_base/HeldOut_Audit_Report.md",
    "🧬 Звіт GIR v0.3": DATA_DIR / "knowledge_base/GIR_v03_Report.md",
    "📘 Повний звіт v1.1": DATA_DIR / "knowledge_base/Full_Research_Report.md",
}

def _run_script(rel_path: str) -> str:
    proc = subprocess.run(
        [sys.executable, str(BASE_DIR / rel_path)],
        cwd=str(BASE_DIR),
        capture_output=True,
        text=True,
    )
    out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    if proc.returncode != 0:
        raise RuntimeError(out[-600:])
    return out

@ui.page("/")
def dashboard():
    ui.button("📄 Звіти", on_click=lambda: ui.navigate.to("/reports")).props("flat color=white")
    ui.dark_mode().enable()
    ui.query("body").style("background-color: #0b0d10; color: #e5e7eb;")
    current_report = {"text": ""}

    with ui.column().classes("w-full max-w-5xl mx-auto p-4 sm:p-6 gap-5"):
        with ui.row().classes("w-full items-center justify-between"):
            with ui.column().classes("gap-0"):
                ui.label("CGE Studio v1.3").classes("text-3xl font-bold text-white tracking-tight")
                ui.label("Autonomous Causal Geometry Lab • Human-in-the-Loop").classes("text-sm text-gray-400")
            ui.badge("CPU-only • FP32", color="emerald").classes("text-xs px-3 py-1")

        with ui.card().classes("w-full bg-[#14171d] border border-gray-800 rounded-xl p-3"):
            with ui.row().classes("w-full items-center justify-between text-xs text-gray-300"):
                cpu_lbl = ui.label("CPU: --%")
                ram_lbl = ui.label("RAM: -- / -- GB (ліміт CGE: 22 GB)")

        # ПАНЕЛЬ КЕРУВАННЯ v1.3
        with ui.card().classes("w-full bg-[#14171d] border border-emerald-800/60 rounded-2xl p-5 gap-3"):
            ui.label("🔬 Панель причинних експериментів (v1.3)").classes("text-lg font-bold text-white")
            with ui.grid(columns=2).classes("w-full gap-3"):
                btn_a = ui.button("🧪 Етап A: Causal Core (MorbLM v0.2)", color="emerald").classes("h-11 font-bold")
                btn_b = ui.button("🌐 Етап B: Cross-Arch (SmolLM2-135M)", color="blue").classes("h-11 font-bold")
                btn_hyp = ui.button("🤖 Згенерувати наступну гіпотезу (Agent)", color="purple").classes("h-11 font-bold")
                btn_vault = ui.button("🔓 Перевірити фіналіста на HeldOutVault", color="amber").classes("h-11 font-bold text-black")

            log_box = ui.log(max_lines=60).classes(
                "w-full h-44 bg-[#0b0d10] border border-gray-800 rounded-xl p-2 text-xs font-mono text-gray-300"
            )

        # ЧЕРГА ГІПОТЕЗ (SQLite)
        with ui.card().classes("w-full bg-[#14171d] border border-gray-800 rounded-2xl p-5 gap-3"):
            ui.label("🧠 Черга наукових гіпотез (SQLite)").classes("text-lg font-bold text-white")
            hyp_container = ui.column().classes("w-full gap-2")

        # ПЕРЕГЛЯДАЧ ЗВІТІВ + КОПІЮВАННЯ
        with ui.card().classes("w-full bg-[#14171d] border border-gray-800 rounded-2xl p-5 gap-3"):
            with ui.row().classes("w-full items-center justify-between"):
                ui.label("📄 Лабораторні звіти").classes("text-lg font-bold text-white")
                async def copy_rep():
                    if not current_report["text"]:
                        ui.notify("Немає тексту для копіювання", type="warning")
                        return
                    await ui.run_javascript(f"navigator.clipboard.writeText({json.dumps(current_report['text'])})")
                    ui.notify("Звіт скопійовано в буфер обміну!", type="positive")
                ui.button("📋 Копіювати звіт", on_click=copy_rep, color="blue").props("size=sm")

            report_title = ui.label("").classes("text-xs text-gray-400")
            report_view = ui.markdown("").classes("w-full bg-[#0b0d10] border border-gray-800 rounded-xl p-4 text-sm overflow-x-auto")

            def open_report(name: str):
                p = REPORTS[name]
                if p.exists():
                    txt = p.read_text(encoding="utf-8")
                    current_report["text"] = txt
                    report_title.set_text(f"Файл: {p}")
                    report_view.set_content(txt)
                else:
                    current_report["text"] = ""
                    report_title.set_text(f"Ще не створено: {p}")
                    report_view.set_content("*Звіт ще не згенеровано.*")

            with ui.row().classes("w-full flex-wrap gap-2"):
                for r_name in REPORTS:
                    ui.button(r_name, on_click=lambda n=r_name: open_report(n)).props("outline size=sm")

        def refresh_hyps():
            hyp_container.clear()
            with hyp_container:
                for h in get_all_hypotheses():
                    with ui.card().classes("w-full bg-[#0b0d10] border border-gray-800 rounded-xl p-3"):
                        with ui.row().classes("w-full items-center justify-between"):
                            ui.label(f"{h['hyp_id']} • {h['target_arch']}").classes("text-sm font-bold text-white")
                            ui.label(h["status"]).classes(f"text-xs {HYP_COLORS.get(h['status'], 'text-gray-400')}")
                        ui.label(h["statement"]).classes("text-xs text-gray-300 mt-1")
                        ui.label(f"Фальсифікація: {h['falsification_rule']}").classes("text-[11px] text-gray-500 mt-1")

        def _set_busy(busy: bool):
            for b in (btn_a, btn_b, btn_hyp, btn_vault):
                b.disable() if busy else b.enable()

        async def run_task(label: str, script: str, rep_key: str):
            _set_busy(True)
            log_box.clear()
            log_box.push(f"▶ Запуск: {label}...")
            try:
                await asyncio.to_thread(_run_script, script)
                log_box.push(f"✓ {label} успішно завершено!")
                refresh_hyps()
                open_report(rep_key)
                ui.notify(f"{label} завершено!", type="positive")
            except Exception as e:
                log_box.push(f"❌ ПОМИЛКА: {e}")
                ui.notify("Помилка виконання", type="negative")
            finally:
                _set_busy(False)

        async def handle_propose():
            h = await asyncio.to_thread(propose_next_hypothesis)
            log_box.push(f"🤖 Агент сформував нову гіпотезу: {h['hyp_id']} ({h['target_arch']})")
            refresh_hyps()
            ui.notify(f"Додано гіпотезу {h['hyp_id']}", type="positive")

        btn_a.on_click(lambda: run_task("Етап A (Causal Core)", "scripts/run_stage_a_verify.py", "🧪 Етап A (Causal Core)"))
        btn_b.on_click(lambda: run_task("Етап B (SmolLM2 Cross-Arch)", "scripts/run_stage_b_cross_arch.py", "🌐 Етап B (SmolLM2)"))
        btn_hyp.on_click(handle_propose)
        btn_vault.on_click(lambda: run_task("Ізольований аудит HeldOutVault", "scripts/eval_heldout_vault.py", "🔓 Аудит HeldOutVault"))

        refresh_hyps()
        open_report("🌐 Етап B (SmolLM2)")

        def update_metrics():
            m = get_system_metrics()
            cpu_lbl.set_text(f"CPU: {m['cpu_percent']:.1f}%")
            ram_lbl.set_text(f"RAM: {m['ram_used_gb']} / {m['ram_total_gb']} GB ({m['ram_percent']}%)")

        ui.timer(2.0, update_metrics)


from app.memory_audit_ui import render_memory_audit_page

@ui.page('/memory-audit')
def memory_audit_route():
    render_memory_audit_page()

if __name__ in {"__main__", "__mp_main__"}:
    ui.run(title="CGE Studio v1.4", host="0.0.0.0", port=8090, reload=False, show=False)
