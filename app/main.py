import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nicegui import ui
from core.model_registry import run_phase_0_audit
from core.resource_monitor import get_system_metrics
from database.repository import get_phases, get_stats, init_db

init_db()

STATUS_COLORS = {
    "Очікує": "text-gray-400",
    "Виконується": "text-amber-400 font-semibold",
    "Успішно": "text-emerald-400 font-semibold",
    "Помилка": "text-rose-400 font-semibold",
}

@ui.page("/")
def dashboard():
    ui.dark_mode().enable()
    ui.query("body").style("background-color: #0b0d10; color: #e5e7eb;")

    with ui.column().classes("w-full max-w-4xl mx-auto p-4 sm:p-6 gap-5"):
        # Шапка
        with ui.row().classes("w-full items-center justify-between"):
            with ui.column().classes("gap-0"):
                ui.label("CGE Studio").classes("text-3xl font-bold text-white tracking-tight")
                ui.label("Research & Optimization Center • v1.0").classes("text-sm text-gray-400")
            ui.badge("Локальний CPU-режим", color="emerald").classes("text-xs px-3 py-1")

        # Живий монітор CPU / RAM
        with ui.card().classes("w-full bg-[#14171d] border border-gray-800 rounded-xl p-3"):
            with ui.row().classes("w-full items-center justify-between text-xs text-gray-300"):
                cpu_lbl = ui.label("CPU: --%")
                ram_lbl = ui.label("RAM: -- / -- GB (ліміт CGE: 22 GB)")

        # 4 головні картки (як на макеті)
        stats = get_stats()
        with ui.grid(columns=2).classes("w-full gap-4"):
            with ui.card().classes("bg-[#14171d] border border-gray-800 rounded-2xl p-4"):
                ui.label("Еталонна модель").classes("text-xs text-gray-400")
                ui.label("GuppyLM").classes("text-xl font-bold text-white mt-1")
                ui.badge("Захищена", color="teal").classes("mt-2 w-fit")

            with ui.card().classes("bg-[#14171d] border border-gray-800 rounded-2xl p-4"):
                ui.label("Робоча модель").classes("text-xs text-gray-400")
                ui.label("MorbLM").classes("text-xl font-bold text-white mt-1")
                ui.badge("Експериментальна", color="blue").classes("mt-2 w-fit")

            with ui.card().classes("bg-[#14171d] border border-gray-800 rounded-2xl p-4"):
                ui.label("Експерименти").classes("text-xs text-gray-400")
                exp_lbl = ui.label(str(stats["total_experiments"])).classes("text-3xl font-bold text-white mt-1")
                ui.label("Зареєстровано в SQLite").classes("text-xs text-gray-500 mt-1")

            with ui.card().classes("bg-[#14171d] border border-gray-800 rounded-2xl p-4"):
                ui.label("Підтверджені зміни").classes("text-xs text-gray-400")
                conf_lbl = ui.label(str(stats["confirmed_changes"])).classes("text-3xl font-bold text-white mt-1")
                ui.label("Пройшли контрольні тести").classes("text-xs text-gray-500 mt-1")

        # Панель швидкого запуску Фази 0
        with ui.card().classes("w-full bg-[#14171d] border border-gray-800 rounded-2xl p-4 gap-3"):
            ui.label("Фаза 0 — Аудит GuppyLM").classes("text-base font-semibold text-white")
            with ui.row().classes("w-full items-center gap-3"):
                path_input = ui.input(
                    label="Шлях до папки GuppyLM",
                    value=str(Path.home() / "guppylm"),
                ).classes("flex-grow")
                audit_btn = ui.button("Запустити аудит", color="emerald").classes("h-12 px-5")
            audit_result = ui.label("").classes("text-xs text-gray-300")

        # Дорожня карта виконання
        ui.label("Дорожня карта виконання").classes("text-lg font-bold text-white mt-2")
        roadmap_container = ui.column().classes("w-full gap-2")

        def render_roadmap():
            roadmap_container.clear()
            with roadmap_container:
                for p in get_phases():
                    with ui.card().classes("w-full bg-[#14171d] border border-gray-800 rounded-xl px-4 py-3"):
                        with ui.row().classes("w-full items-center justify-between"):
                            with ui.row().classes("items-center gap-3"):
                                ui.label(str(p["phase_id"])).classes(
                                    "w-7 h-7 flex items-center justify-center rounded-lg bg-[#1e232d] text-gray-200 font-bold text-sm"
                                )
                                ui.label(p["name"]).classes("text-sm sm:text-base text-gray-100 font-medium")
                            color_cls = STATUS_COLORS.get(p["status"], "text-gray-400")
                            ui.label(p["status"]).classes(f"text-xs sm:text-sm {color_cls}")

        async def handle_phase_0():
            audit_btn.disable()
            audit_result.set_text("Виконується сканування файлів, ваг та обчислення SHA-256...")
            render_roadmap()
            try:
                manifest = await asyncio.to_thread(run_phase_0_audit, path_input.value)
                audit_result.set_text(
                    f"Готово! Знайдено параметрів: {manifest['params_count']:,} | "
                    f"Файлів ваг: {len(manifest['weight_files_found'])} | "
                    f"Паспорт збережено в ~/CGE_DATA/models/GuppyLM/GuppyLM_manifest.json"
                )
                ui.notify("Фаза 0 успішно завершена!", type="positive")
            except Exception as e:
                audit_result.set_text(f"Помилка: {e}")
                ui.notify(f"Помилка аудиту: {e}", type="negative")
            finally:
                audit_btn.enable()
                render_roadmap()

        audit_btn.on_click(handle_phase_0)
        render_roadmap()

        def update_metrics():
            m = get_system_metrics()
            cpu_lbl.set_text(f"CPU: {m['cpu_percent']:.1f}%")
            ram_lbl.set_text(f"RAM: {m['ram_used_gb']} / {m['ram_total_gb']} GB ({m['ram_percent']}%)")

        ui.timer(2.0, update_metrics)

if __name__ in {"__main__", "__mp_main__"}:
    ui.run(title="CGE Studio", host="0.0.0.0", port=8090, reload=False, show=False)
