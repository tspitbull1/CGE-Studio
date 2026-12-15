from pathlib import Path
from nicegui import ui
from memory.audit_service import MemoryAuditService

DEFAULT_DB = str(Path.home() / "CGE-Studio" / "reports" / "mem" / "cge_audit_memory.db")

def render_memory_audit_page(db_path: str = DEFAULT_DB):
    svc = MemoryAuditService(db_path)
    svc.seed_demo_data()

    ui.label("🛡️ CGE Studio v1.13.0 — Memory Engine Audit Dashboard").classes("text-2xl font-bold")
    ui.label("Read-only аудит фактів, часової історії, конфліктів, переходів і EvidenceValidator. Будь-які зміни — лише через append-only ObserverV2.").classes("text-sm text-gray-500 mb-2")

    with ui.tabs().classes("w-full") as tabs:
        t_facts = ui.tab("1. Atomic Facts & Provenance")
        t_hist = ui.tab("2. Temporal History")
        t_conf = ui.tab("3. Conflicts & Transitions")
        t_obs = ui.tab("4. Observer & Reflector (Append-Only)")
        t_val = ui.tab("5. EvidenceValidator Inspector")

    with ui.tab_panels(tabs, value=t_facts).classes("w-full"):
        with ui.tab_panel(t_facts):
            with ui.row().classes("items-center gap-3"):
                st_sel = ui.select(["ALL", "active", "superseded", "contested"], value="ALL", label="Status")
                q_inp = ui.input(label="Filter entity/attribute").classes("w-64")
                fact_id_inp = ui.input(label="Fact ID для Provenance Chain").classes("w-64")
            facts_tbl = ui.table(columns=[
                {"name": "fact_id", "label": "Fact ID", "field": "fact_id"},
                {"name": "entity", "label": "Entity", "field": "entity"},
                {"name": "attribute", "label": "Attr", "field": "attribute"},
                {"name": "value", "label": "Value", "field": "value"},
                {"name": "status", "label": "Status", "field": "status"},
                {"name": "epistemic_type", "label": "Type", "field": "epistemic_type"},
                {"name": "source_id", "label": "Source", "field": "source_id"},
                {"name": "valid_from", "label": "Valid From", "field": "valid_from"},
            ], rows=svc.list_atomic_facts()).classes("w-full")
            prov_box = ui.markdown("*Введіть `fact_id` і натисніть **Trace Provenance**, щоб перевірити повний ланцюг походження.*")
            def refresh_facts():
                facts_tbl.rows = svc.list_atomic_facts(st_sel.value, q_inp.value)
            def trace_fact():
                tr = svc.trace_fact_provenance(fact_id_inp.value.strip())
                if not tr["steps"]:
                    prov_box.set_content(f"❌ `{tr.get('error')}`")
                    return
                hdr = "✅ **Повний ланцюг підтверджено**" if tr["ok"] else f"⚠️ **Виявлено прогалини:** `{', '.join(tr['gaps'])}`"
                body = "\n".join(f"- **{s['stage']}** (`{s['status']}`): {s['detail']}" for s in tr["steps"])
                prov_box.set_content(f"{hdr}\n\n{body}")
            with ui.row():
                ui.button("Refresh", on_click=refresh_facts)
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
                {"name": "epistemic_type", "label": "Type", "field": "epistemic_type"},
                {"name": "source_id", "label": "Source", "field": "source_id"},
            ], rows=svc.get_temporal_history("CGE_Optimizer", "gate_threshold")).classes("w-full")
            ui.button("Load Timeline", on_click=lambda: setattr(hist_tbl, "rows", svc.get_temporal_history(h_ent.value.strip(), h_attr.value.strip())))

        with ui.tab_panel(t_conf):
            ui.label("Contested Facts (Active Conflicts)").classes("text-lg font-semibold")
            conf_tbl = ui.table(columns=[
                {"name": "entity", "label": "Entity", "field": "entity"},
                {"name": "attribute", "label": "Attr", "field": "attribute"},
                {"name": "value", "label": "Value", "field": "value"},
                {"name": "source_id", "label": "Source", "field": "source_id"},
                {"name": "valid_from", "label": "Valid From", "field": "valid_from"},
            ], rows=svc.list_conflicts()).classes("w-full")
            ui.label("Transition Audit Log").classes("text-lg font-semibold mt-4")
            trn_tbl = ui.table(columns=[
                {"name": "timestamp", "label": "Timestamp", "field": "timestamp"},
                {"name": "entity", "label": "Entity", "field": "entity"},
                {"name": "attribute", "label": "Attr", "field": "attribute"},
                {"name": "prev_actual", "label": "Prev Actual", "field": "prev_actual"},
                {"name": "new_val", "label": "New Val", "field": "new_val"},
                {"name": "outcome", "label": "Outcome", "field": "outcome"},
            ], rows=svc.list_transitions()).classes("w-full")

        with ui.tab_panel(t_obs):
            with ui.row().classes("w-full gap-3"):
                o_sid = ui.input("source_id", value="log:manual_01")
                o_stype = ui.select(["execution_log", "audit_report", "verified_commit", "manual_note"], value="execution_log", label="source_type")
                o_ts = ui.input("timestamp (ISO, optional)", value="")
            o_txt = ui.textarea("Текст природною мовою (UK/EN)").classes("w-full")
            o_res = ui.markdown("")
            grd_tbl = ui.table(columns=[
                {"name": "timestamp", "label": "Time", "field": "timestamp"},
                {"name": "source_id", "label": "Source", "field": "source_id"},
                {"name": "entity", "label": "Entity", "field": "entity"},
                {"name": "attribute", "label": "Attr", "field": "attribute"},
                {"name": "value", "label": "Value", "field": "value"},
                {"name": "reason", "label": "Guard Decision", "field": "reason"},
            ], rows=svc.list_guard_audit()).classes("w-full")
            def do_ingest():
                r = svc.ingest_event(o_sid.value.strip(), o_stype.value, o_txt.value, o_ts.value.strip() or None)
                o_res.set_content(f"Extracted: `{r['extracted']}` | Stored: `{r['stored']}` | Rejected: `{r['rejected']}`")
                grd_tbl.rows = svc.list_guard_audit()
                facts_tbl.rows = svc.list_atomic_facts(st_sel.value, q_inp.value)
                conf_tbl.rows = svc.list_conflicts()
                trn_tbl.rows = svc.list_transitions()
            ui.button("Ingest via ObserverV2 (Append-Only)", on_click=do_ingest)

        with ui.tab_panel(t_val):
            with ui.row().classes("w-full gap-3"):
                v_q = ui.input("Retrieval Query", value="CGE_Optimizer gate_threshold")
                v_ent = ui.input("Target Entity", value="CGE_Optimizer")
                v_attr = ui.input("Target Attr", value="gate_threshold")
                v_asof = ui.input("as_of (optional ISO)", value="")
            v_ans = ui.input("Reader Output to Validate", value="0.30").classes("w-full")
            v_out = ui.markdown("")
            def do_val():
                r = svc.run_validator_audit(v_q.value, v_ent.value, v_attr.value, v_ans.value, v_asof.value)
                v_out.set_content(f"- **Bundle Status:** `{r['bundle_status']}`\n- **Compact Context:** `{r['context']}`\n- **Validator:** `validated={r['validated']}` (`{r['validator_status']}`)\n- **Final Answer:** **`{r['final_answer']}`**")
            ui.button("Run EvidenceValidator Audit", on_click=do_val)

if __name__ in {"__main__", "__mp_main__"}:
    @ui.page("/")
    def _standalone():
        render_memory_audit_page()
    ui.run(title="CGE Studio — Memory Engine Audit", port=8081, reload=False)
