import os
from pathlib import Path
from nicegui import ui
from memory.audit_service import MemoryAuditService

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = str(REPO_ROOT / "reports" / "mem" / "cge_audit_memory.db")

def render_memory_audit_page(db_path: str = DEFAULT_DB, read_only: bool = True, demo_mode: bool = False):
    svc = MemoryAuditService(db_path)
    if demo_mode:
        svc.seed_demo_data()

    mode_badge = "READ-ONLY AUDIT" if read_only else "INGESTION ENABLED"
    ui.label(f"🛡️ CGE Studio v1.13.1 — Memory Engine Audit [{mode_badge}]").classes("text-2xl font-bold")
    ui.label("Історія фактів у таблицях не редагується напряму. Демо-дані додаються лише при demo_mode=True.").classes("text-sm text-gray-500 mb-2")

    with ui.tabs().classes("w-full") as tabs:
        t_facts = ui.tab("1. Facts & Provenance")
        t_hist = ui.tab("2. Temporal History")
        t_conf = ui.tab("3. Conflicts & Transitions")
        t_obs = ui.tab("4. Observer & Guard")
        t_val = ui.tab("5. EvidenceValidator")

    with ui.tab_panels(tabs, value=t_facts).classes("w-full"):
        with ui.tab_panel(t_facts):
            with ui.row().classes("items-center gap-3"):
                st_sel = ui.select(["ALL", "active", "superseded", "contested"], value="ALL", label="Status")
                q_inp = ui.input(label="Filter entity/attribute").classes("w-56")
                fact_id_inp = ui.input(label="Fact ID для Provenance").classes("w-56")
            facts_tbl = ui.table(columns=[
                {"name": "fact_id", "label": "Fact ID", "field": "fact_id"},
                {"name": "entity", "label": "Entity", "field": "entity"},
                {"name": "attribute", "label": "Attr", "field": "attribute"},
                {"name": "value", "label": "Value", "field": "value"},
                {"name": "status", "label": "Status", "field": "status"},
                {"name": "source_id", "label": "Source", "field": "source_id"},
                {"name": "valid_from", "label": "Valid From", "field": "valid_from"},
            ], rows=svc.list_atomic_facts()).classes("w-full")
            prov_box = ui.markdown("*Введіть `fact_id` та натисніть **Trace Provenance**.*")
            def trace_fact():
                tr = svc.trace_fact_provenance(fact_id_inp.value.strip())
                if not tr["steps"]:
                    prov_box.set_content(f"❌ `{tr.get('error')}`")
                    return
                hdr = "✅ **Повний ланцюг підтверджено**" if tr["ok"] else f"⚠️ **Прогалини:** `{', '.join(tr['gaps'])}`"
                body = "\n".join(f"- **{s['stage']}** (`{s['status']}`): {s['detail']}" for s in tr["steps"])
                prov_box.set_content(f"{hdr}\n\n{body}")
            with ui.row():
                ui.button("Refresh", on_click=lambda: setattr(facts_tbl, "rows", svc.list_atomic_facts(st_sel.value, q_inp.value)))
                ui.button("Trace Provenance", on_click=trace_fact)

        with ui.tab_panel(t_hist):
            with ui.row().classes("items-center gap-3"):
                h_ent = ui.input("Entity", value="CGE_Optimizer")
                h_attr = ui.input("Attribute", value="gate_threshold")
            hist_tbl = ui.table(columns=[
                {"name": "valid_from", "label": "Valid From", "field": "valid_from"},
                {"name": "valid_to", "label": "Valid To", "field": "valid_to"},
                {"name": "value", "label": "Value", "field": "value"},
                {"name": "status", "label": "Status", "field": "status"},
                {"name": "source_id", "label": "Source", "field": "source_id"},
            ], rows=svc.get_temporal_history("CGE_Optimizer", "gate_threshold")).classes("w-full")
            ui.button("Load Timeline", on_click=lambda: setattr(hist_tbl, "rows", svc.get_temporal_history(h_ent.value.strip(), h_attr.value.strip())))

        with ui.tab_panel(t_conf):
            conf_tbl = ui.table(columns=[
                {"name": "entity", "label": "Entity", "field": "entity"},
                {"name": "attribute", "label": "Attr", "field": "attribute"},
                {"name": "value", "label": "Value", "field": "value"},
                {"name": "source_id", "label": "Source", "field": "source_id"},
            ], rows=svc.list_conflicts()).classes("w-full")
            trn_tbl = ui.table(columns=[
                {"name": "timestamp", "label": "Timestamp", "field": "timestamp"},
                {"name": "entity", "label": "Entity", "field": "entity"},
                {"name": "attribute", "label": "Attr", "field": "attribute"},
                {"name": "prev_actual", "label": "Prev", "field": "prev_actual"},
                {"name": "new_val", "label": "New", "field": "new_val"},
                {"name": "outcome", "label": "Outcome", "field": "outcome"},
            ], rows=svc.list_transitions()).classes("w-full")

        with ui.tab_panel(t_obs):
            grd_tbl = ui.table(columns=[
                {"name": "timestamp", "label": "Time", "field": "timestamp"},
                {"name": "claim_id", "label": "Claim ID", "field": "claim_id"},
                {"name": "entity", "label": "Entity", "field": "entity"},
                {"name": "attribute", "label": "Attr", "field": "attribute"},
                {"name": "value", "label": "Value", "field": "value"},
                {"name": "reason", "label": "Guard", "field": "reason"},
            ], rows=svc.list_guard_audit()).classes("w-full")
            if read_only:
                ui.label("Режим тільки читання: додавання подій вимкнено (передайте read_only=False для ingestion).").classes("text-amber-700 mt-2")
            else:
                with ui.row().classes("w-full gap-3 mt-2"):
                    o_sid = ui.input("source_id", value="log:manual_01")
                    o_stype = ui.select(["execution_log", "audit_report", "verified_commit", "manual_note"], value="execution_log", label="source_type")
                    o_ts = ui.input("timestamp (ISO, optional)", value="")
                o_txt = ui.textarea("Текст природною мовою (UK/EN)").classes("w-full")
                o_res = ui.markdown("")
                def do_ingest():
                    r = svc.ingest_event(o_sid.value.strip(), o_stype.value, o_txt.value, o_ts.value.strip() or None)
                    o_res.set_content(f"ok=`{r['ok']}` | event=`{r['event_id']}` | stored=`{r['stored']}` | rejected=`{r['rejected']}`")
                    grd_tbl.rows = svc.list_guard_audit()
                    facts_tbl.rows = svc.list_atomic_facts(st_sel.value, q_inp.value)
                    conf_tbl.rows = svc.list_conflicts()
                    trn_tbl.rows = svc.list_transitions()
                ui.button("Ingest via ObserverV2", on_click=do_ingest)

        with ui.tab_panel(t_val):
            with ui.row().classes("w-full gap-3"):
                v_q = ui.input("Retrieval Query", value="CGE_Optimizer gate_threshold")
                v_ent = ui.input("Target Entity", value="CGE_Optimizer")
                v_attr = ui.input("Target Attr", value="gate_threshold")
                v_asof = ui.input("as_of (optional ISO)", value="")
            v_ans = ui.input("Reader Output", value="0.30").classes("w-full")
            v_out = ui.markdown("")
            def do_val():
                r = svc.run_validator_audit(v_q.value, v_ent.value, v_attr.value, v_ans.value, v_asof.value)
                v_out.set_content(f"- **Bundle:** `{r['bundle_status']}` | **Validator:** `validated={r['validated']}` (`{r['validator_status']}`)\n- **Context:** `{r['context']}`\n- **Final:** **`{r['final_answer']}`**")
            ui.button("Run Validator Audit", on_click=do_val)

if __name__ in {"__main__", "__mp_main__"}:
    host = os.environ.get("CGE_AUDIT_HOST", "127.0.0.1")
    allow_write = os.environ.get("CGE_AUDIT_ALLOW_WRITE", "0") == "1"
    demo = os.environ.get("CGE_AUDIT_DEMO", "0") == "1"
    @ui.page("/")
    def _standalone():
        render_memory_audit_page(read_only=not allow_write, demo_mode=demo)
    ui.run(title="CGE Studio — Memory Engine Audit", host=host, port=8081, reload=False)
