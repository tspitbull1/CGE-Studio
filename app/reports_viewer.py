from pathlib import Path
from nicegui import ui

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIRS = [
    ("Етап C (v1.4)", REPO_ROOT / "reports" / "stage_c"),
    ("Етап B.4 (v1.3.2)", REPO_ROOT / "reports" / "stage_b4"),
    ("База знань (B.1–B.3)", Path.home() / "CGE_DATA" / "knowledge_base"),
]

def _collect_reports() -> dict[str, Path]:
    found = {}
    for group, d in REPORT_DIRS:
        if d.exists():
            for p in sorted(d.glob("*.md"), reverse=True):
                found[f"[{group}] {p.name}"] = p
    return found

@ui.page("/reports")
def reports_page():
    ui.dark_mode().enable()
    with ui.header().classes("items-center justify-between bg-slate-900 px-6"):
        ui.label("🔬 CGE Studio v1.4 — Звіти експериментів").classes("text-lg font-bold")
        with ui.row().classes("gap-3"):
            ui.button("← Головна", on_click=lambda: ui.navigate.to("/")).props("flat color=white")

    reports = _collect_reports()
    if not reports:
        ui.label("Звітів (.md) поки не знайдено.").classes("p-6 text-slate-400")
        return

    keys = list(reports.keys())
    with ui.column().classes("w-full max-w-6xl mx-auto p-6 gap-4"):
        sel = ui.select(options=keys, value=keys[0], label="Оберіть звіт").classes("w-full")
        md_view = ui.markdown(
            reports[keys[0]].read_text(encoding="utf-8"),
            extras=["tables", "fenced-code-blocks"],
        ).classes("w-full bg-slate-900/60 p-6 rounded-xl border border-slate-700")

        def _on_change(e):
            p = reports.get(e.value)
            if p and p.exists():
                md_view.set_content(p.read_text(encoding="utf-8"))

        sel.on_value_change(_on_change)
