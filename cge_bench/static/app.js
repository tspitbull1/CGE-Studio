(() => {
  const state = {
    lang: "uk",
    env: null,
    presets: [],
    models: [],
    selectedModelIds: new Set(),
    catalog: [],
    decisions: {},
    selectedTestIds: new Set(),
    runs: [],
    currentRun: null,
    activeRunId: null,
    ghStatus: null,
    runEventSource: null,
  };

  function sanitizeTestid(raw) {
    return String(raw).replaceAll("/", "__").replaceAll(":", "__").replace(/[^a-zA-Z0-9_.-]/g, "-");
  }

  function t(key) {
    const dict = (window.CGE_I18N && window.CGE_I18N[state.lang]) || {};
    return dict[key] || key;
  }

  function mk(tag, attrs = {}, text = null) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") el.className = String(v);
      else if (k === "checked" || k === "disabled" || k === "hidden") el[k] = Boolean(v);
      else el.setAttribute(k, v === true ? "" : String(v));
    }
    if (text !== null) el.textContent = String(text);
    return el;
  }

  function clear(node) {
    while (node && node.firstChild) node.removeChild(node.firstChild);
  }

  async function api(url, opts = {}) {
    const headers = Object.assign({ "Content-Type": "application/json" }, opts.headers || {});
    const res = await fetch(url, Object.assign({}, opts, { headers }));
    const text = await res.text();
    let data = null;
    try { data = text ? JSON.parse(text) : null; } catch { data = text; }
    if (!res.ok) {
      const msg = (data && data.detail) || `HTTP ${res.status}`;
      throw new Error(msg);
    }
    return data;
  }

  function applyLocale() {
    document.documentElement.lang = state.lang;
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      el.textContent = t(el.getAttribute("data-i18n"));
    });
    document.getElementById("lang-uk").setAttribute("aria-pressed", String(state.lang === "uk"));
    document.getElementById("lang-en").setAttribute("aria-pressed", String(state.lang === "en"));
    renderPresets();
    renderModels();
    renderMatchTable();
    renderAnalysis();
  }

  function switchView(name) {
    const isArena = name === "arena";
    document.getElementById("window-models").hidden = isArena;
    document.getElementById("window-arena").hidden = !isArena;
    document.getElementById("nav-models").classList.toggle("active", !isArena);
    document.getElementById("nav-arena").classList.toggle("active", isArena);
    const desired = isArena ? "#arena" : "#models";
    if (window.location.hash !== desired) window.location.hash = desired;
    if (isArena) refreshRuns().catch(() => {});
  }

  function renderHardware() {
    const e = state.env;
    if (!e) return;
    document.getElementById("repo-meta").textContent = `CGE-Studio ${e.repo_version} (${e.repo_commit})`;
    document.getElementById("hw-cpu").textContent = `${e.cpu_model} (${e.cpu_cores} cores) [${(e.simd_flags || []).join(", ")}]`;
    document.getElementById("hw-ram").textContent = `${e.ram_available_gb} / ${e.ram_total_gb} GB`;
    document.getElementById("hw-disk").textContent = `${e.disk_free_gb} GB`;
    document.getElementById("hw-gpu").textContent = e.has_gpu ? `${e.gpu_name} (CUDA ${e.cuda_version || "?"})` : "CPU-only";
    const assets = [
      e.has_cge_data ? "CGE_DATA" : null,
      e.has_guppylm ? "guppylm" : null,
      e.has_morblm_bundle ? "MorbLM" : null,
      ...(e.available_datasets || []),
    ].filter(Boolean);
    document.getElementById("hw-assets").textContent = assets.length ? assets.join(", ") : "portable only";
  }

  function renderPresets() {
    const box = document.getElementById("preset-list");
    clear(box);
    state.presets.forEach((p) => {
      const slug = sanitizeTestid(p.repo_id);
      const card = mk("div", { class: "item-card", "data-testid": `preset-card-${slug}` });
      card.appendChild(mk("div", { class: "item-title" }, p.display_name || p.repo_id));
      card.appendChild(mk("div", { class: "mono muted" }, p.repo_id));
      card.appendChild(mk("div", { class: "muted" }, state.lang === "uk" ? p.description_uk : p.description_en));
      const row = mk("div", { class: "tag-row" });
      row.appendChild(mk("span", { class: "badge badge-ok" }, p.params_label || ""));
      row.appendChild(mk("span", { class: "badge" }, `~${p.est_ram_gb} GB RAM`));
      card.appendChild(row);
      const dl = mk("button", { class: "btn btn-secondary btn-sm", type: "button", "data-testid": `preset-download-${slug}` }, t("downloadBtn"));
      dl.addEventListener("click", () => startDownload(p.repo_id));
      card.appendChild(dl);
      box.appendChild(card);
    });
  }

  async function startDownload(repoId) {
    const jobsBox = document.getElementById("hf-download-jobs");
    try {
      const res = await api("/api/models/download", { method: "POST", body: JSON.stringify({ repo_id: repoId }) });
      const jid = res.job_id;
      const safe = sanitizeTestid(jid);
      const wrap = mk("div", { class: "item-card", "data-testid": `download-progress-${safe}` });
      const lbl = mk("div", { class: "mono" }, `${repoId}: starting...`);
      const cancelBtn = mk("button", { class: "btn btn-danger btn-sm", type: "button", "data-testid": `download-cancel-${safe}` }, t("cancelBtn"));
      cancelBtn.addEventListener("click", () => api(`/api/models/downloads/${encodeURIComponent(jid)}/cancel`, { method: "POST" }).catch(() => {}));
      wrap.appendChild(lbl);
      wrap.appendChild(cancelBtn);
      jobsBox.prepend(wrap);

      const es = new EventSource(`/api/models/downloads/${encodeURIComponent(jid)}/events`);
      es.addEventListener("progress", (ev) => {
        const d = JSON.parse(ev.data);
        lbl.textContent = `${repoId}: ${d.pct || 0}% ${d.file || ""}`;
      });
      es.addEventListener("completed", async () => {
        lbl.textContent = `${repoId}: completed`;
        cancelBtn.disabled = true;
        es.close();
        await refreshModels();
      });
      es.addEventListener("error", (ev) => {
        lbl.textContent = `${repoId}: error`;
        cancelBtn.disabled = true;
        es.close();
      });
      es.addEventListener("cancelled", () => {
        lbl.textContent = `${repoId}: cancelled`;
        cancelBtn.disabled = true;
        es.close();
      });
    } catch (err) {
      jobsBox.prepend(mk("div", { class: "badge badge-neg" }, `${repoId}: ${err.message}`));
    }
  }

  function renderModels() {
    const box = document.getElementById("model-library");
    clear(box);
    if (!state.models.length) {
      box.appendChild(mk("div", { class: "muted" }, t("emptyLibrary")));
      return;
    }
    state.models.forEach((m) => {
      const safe = sanitizeTestid(m.model_id);
      const selected = state.selectedModelIds.has(m.model_id);
      const card = mk("div", { class: `item-card${selected ? " selected" : ""}`, "data-testid": `model-card-${safe}` });
      const head = mk("div", { class: "card-head" });
      head.appendChild(mk("div", { class: "item-title" }, m.display_name));
      const chk = mk("input", { type: "checkbox", checked: selected, "data-testid": `model-select-${safe}`, "aria-label": t("selectLbl") });
      chk.addEventListener("change", async () => {
        if (chk.checked) state.selectedModelIds.add(m.model_id);
        else state.selectedModelIds.delete(m.model_id);
        card.classList.toggle("selected", chk.checked);
        document.getElementById("compare-selected-count").textContent = String(state.selectedModelIds.size);
        await refreshMatch();
      });
      head.appendChild(chk);
      card.appendChild(head);
      card.appendChild(mk("div", { class: "mono muted" }, `${m.kind} · ${m.arch_class || "n/a"} · ${m.block_accessor || "n/a"}`));

      const caps = mk("div", { class: "tag-row", "data-testid": `model-caps-${safe}` });
      if (m.supports_hooks) caps.appendChild(mk("span", { class: "badge badge-pos" }, "hooks"));
      if (m.supports_hidden_states) caps.appendChild(mk("span", { class: "badge badge-pos" }, "HS"));
      if (m.supports_gradients) caps.appendChild(mk("span", { class: "badge badge-ok" }, "grad"));
      if (m.supports_generation) caps.appendChild(mk("span", { class: "badge" }, "gen"));
      if (m.black_box_only) caps.appendChild(mk("span", { class: "badge badge-warn" }, "black-box"));
      card.appendChild(caps);

      const delBtn = mk("button", { class: "btn btn-danger btn-sm", type: "button", "data-testid": `model-delete-${safe}` }, t("deleteBtn"));
      delBtn.addEventListener("click", async () => {
        await api(`/api/models/${encodeURIComponent(m.model_id)}`, { method: "DELETE" });
        state.selectedModelIds.delete(m.model_id);
        await refreshModels();
      });
      card.appendChild(delBtn);
      box.appendChild(card);
    });
  }

  function renderMatchTable() {
    const tbody = document.getElementById("match-table-body");
    clear(tbody);
    const q = (document.getElementById("match-filter-input").value || "").trim().toLowerCase();
    const stFilter = document.getElementById("match-filter-status").value;

    const vals = Object.values(state.decisions);
    const compatCnt = vals.filter((d) => d.compatible).length;
    document.getElementById("compare-selected-count").textContent = String(state.selectedModelIds.size);
    document.getElementById("compare-compatible-count").textContent = String(compatCnt);
    document.getElementById("match-summary-counts").textContent = `${compatCnt}/${state.catalog.length} compatible · ${state.selectedTestIds.size} selected`;

    state.catalog.forEach((entry) => {
      const dec = state.decisions[entry.id];
      const compatible = dec ? dec.compatible : false;
      if (stFilter === "compatible" && !compatible) return;
      if (stFilter === "incompatible" && compatible) return;
      if (stFilter === "stub" && !entry.is_stub) return;
      if (q && !`${entry.id} ${entry.title} ${entry.family} ${entry.path}`.toLowerCase().includes(q)) return;

      const safe = sanitizeTestid(entry.id);
      const tr = mk("tr", { "data-testid": `match-row-${safe}` });
      const tdChk = mk("td");
      const chk = mk("input", { type: "checkbox", checked: state.selectedTestIds.has(entry.id), "data-testid": `match-toggle-${safe}` });
      chk.addEventListener("change", () => {
        if (chk.checked) state.selectedTestIds.add(entry.id);
        else state.selectedTestIds.delete(entry.id);
        document.getElementById("match-summary-counts").textContent = `${compatCnt}/${state.catalog.length} compatible · ${state.selectedTestIds.size} selected`;
      });
      tdChk.appendChild(chk);
      tr.appendChild(tdChk);
      tr.appendChild(mk("td", { class: "mono" }, entry.id));
      tr.appendChild(mk("td", {}, entry.family));
      const tdMode = mk("td");
      tdMode.appendChild(mk("span", { class: `badge ${compatible ? "badge-ok" : "badge-muted"}` }, dec ? dec.execution_mode : "n/a"));
      tr.appendChild(tdMode);
      const reason = dec ? (state.lang === "uk" ? dec.reason_uk : dec.reason_en) : "";
      tr.appendChild(mk("td", { class: "muted", "data-testid": `match-reason-${safe}` }, reason));
      tbody.appendChild(tr);
    });
  }

  function appendLog(line) {
    const panel = document.getElementById("sse-log-panel");
    const row = mk("div", { class: "log-line", "data-testid": "sse-log-line" }, line);
    panel.appendChild(row);
    panel.scrollTop = panel.scrollHeight;
  }

  function renderRunHistory() {
    const box = document.getElementById("run-history-list");
    clear(box);
    if (!state.runs.length) {
      box.appendChild(mk("div", { class: "muted" }, t("emptyHistory")));
      return;
    }
    state.runs.forEach((r) => {
      const safe = sanitizeTestid(r.run_id);
      const active = state.currentRun && state.currentRun.run_id === r.run_id;
      const btn = mk("button", { type: "button", class: `history-item${active ? " active" : ""}`, "data-testid": `run-history-item-${safe}` });
      btn.appendChild(mk("span", { class: "mono" }, r.run_id));
      btn.appendChild(mk("span", { class: `badge ${r.status === "completed" ? "badge-pos" : "badge-warn"}` }, r.status));
      btn.addEventListener("click", async () => {
        const fresh = await api(`/api/runs/${encodeURIComponent(r.run_id)}`);
        state.currentRun = fresh;
        renderRunHistory();
        renderResults();
      });
      box.appendChild(btn);
    });
  }

  function renderResults() {
    const run = state.currentRun;
    const s = (run && run.summary) || {};
    document.getElementById("run-status-badge").textContent = run ? run.status : "idle";
    document.getElementById("res-pass").textContent = String(s.execution_passed || 0);
    document.getElementById("res-pos").textContent = String(s.scientific_positive || 0);
    document.getElementById("res-inc").textContent = String(s.scientific_inconclusive || 0);
    document.getElementById("res-neg").textContent = String(s.scientific_negative || 0);
    document.getElementById("res-rec").textContent = String(s.scientific_recorded || 0);
    document.getElementById("res-stub").textContent = String(s.scientific_stub_excluded || 0);

    window.CGE_CHARTS.renderVerdictStacked(document.getElementById("chart-verdict-stacked"), s);
    window.CGE_CHARTS.renderComparisonBars(document.getElementById("chart-comparison-bars"), run);
    window.CGE_CHARTS.renderFamilyHeatmap(document.getElementById("chart-family-heatmap"), run);

    const tbody = document.getElementById("results-table-body");
    clear(tbody);
    if (run && Array.isArray(run.results)) {
      run.results.forEach((r) => {
        const safe = sanitizeTestid(r.test_id);
        const tr = mk("tr", { "data-testid": `result-row-${safe}` });
        tr.appendChild(mk("td", { class: "mono" }, r.test_id));

        const tdExec = mk("td");
        tdExec.appendChild(mk("span", { class: `badge ${r.execution_status === "PASSED" ? "badge-ok" : "badge-warn"}`, "data-testid": `result-exec-badge-${safe}` }, r.execution_status));
        tr.appendChild(tdExec);

        const tdSci = mk("td");
        const isPos = r.scientific_verdict === "POSITIVE_SUPPORTED" || r.scientific_verdict === "POSITIVE_PASS";
        const isNeg = r.scientific_verdict === "NEGATIVE_FALSIFIED" || r.scientific_verdict === "NEGATIVE_FAIL";
        tdSci.appendChild(mk("span", { class: `badge ${isPos ? "badge-pos" : isNeg ? "badge-neg" : "badge-muted"}`, "data-testid": `result-verdict-badge-${safe}` }, r.scientific_verdict));
        tr.appendChild(tdSci);

        const tdCav = mk("td");
        if (r.caveat_codes && r.caveat_codes.length) {
          const cavWrap = mk("span", { class: "tag-row", "data-testid": `result-caveat-badge-${safe}` });
          r.caveat_codes.forEach((c) => cavWrap.appendChild(mk("span", { class: "badge badge-warn" }, c)));
          tdCav.appendChild(cavWrap);
        } else tdCav.textContent = "—";
        tr.appendChild(tdCav);

        tr.appendChild(mk("td", { class: "mono" }, `${Number(r.latency_sec || 0).toFixed(2)}s`));

        const drawerTr = mk("tr", { hidden: true });
        const drawerTd = mk("td", { colspan: 6, class: "drawer-cell", "data-testid": `result-drawer-${safe}` });
        const content = [
          `rule: ${r.verdict_rule}`,
          `exit_code: ${r.exit_code}`,
          `artifact_dir: ${r.artifact_dir || "-"}`,
          r.reason ? `reason: ${r.reason}` : "",
          r.stdout_tail ? `--- stdout ---\n${r.stdout_tail}` : "",
          r.stderr_tail ? `--- stderr ---\n${r.stderr_tail}` : "",
        ].filter(Boolean).join("\n");
        drawerTd.appendChild(mk("pre", { class: "drawer-pre mono" }, content || "No logs"));
        drawerTr.appendChild(drawerTd);

        const tdAct = mk("td");
        const btn = mk("button", { type: "button", class: "btn btn-secondary btn-sm", "data-testid": `result-drawer-toggle-${safe}` }, t("detailsBtn"));
        btn.addEventListener("click", () => { drawerTr.hidden = !drawerTr.hidden; });
        tdAct.appendChild(btn);
        tr.appendChild(tdAct);

        tbody.appendChild(tr);
        tbody.appendChild(drawerTr);
      });
    }
    renderAnalysis();
  }

  function renderAnalysis() {
    const run = state.currentRun;
    const analysis = run ? (state.lang === "uk" ? run.analysis_uk : run.analysis_en) : null;
    document.getElementById("analysis-exec-summary").textContent = analysis ? analysis.executive_summary : "—";

    const cavUl = document.getElementById("analysis-caveats-list");
    const negUl = document.getElementById("analysis-negative-list");
    const recUl = document.getElementById("analysis-recommendations");
    clear(cavUl); clear(negUl); clear(recUl);
    if (!analysis) return;

    (analysis.caveats || []).forEach((c) => cavUl.appendChild(mk("li", {}, `${c.code}: ${c.note}`)));
    (analysis.negative_findings || []).forEach((n) => negUl.appendChild(mk("li", {}, `${n.test_id}: ${n.execution_status} / ${n.scientific_verdict}`)));
    (analysis.recommendations || []).forEach((r) => recUl.appendChild(mk("li", {}, r)));
  }

  function renderGitHubStatus() {
    const st = state.ghStatus;
    const badge = document.getElementById("gh-auth-badge");
    const banner = document.getElementById("gh-locked-banner");
    const upBtn = document.getElementById("gh-upload-btn");
    const dryBtn = document.getElementById("gh-dry-run-btn");
    const autoToggle = document.getElementById("auto-upload-toggle");
    const isOwner = Boolean(st && st.is_owner);
    if (isOwner) {
      badge.className = "badge badge-pos";
      badge.textContent = `GitHub: ${st.login} (owner)`;
      banner.hidden = true;
      upBtn.disabled = false;
      dryBtn.disabled = false;
      if (autoToggle) autoToggle.disabled = false;
    } else {
      badge.className = "badge badge-muted";
      badge.textContent = st && st.authenticated ? `GitHub: ${st.login} (locked)` : "GitHub: read-only";
      banner.hidden = false;
      upBtn.disabled = true;
      dryBtn.disabled = true;
      if (autoToggle) { autoToggle.disabled = true; autoToggle.checked = false; }
    }
  }

  async function refreshMatch() {
    const res = await api("/api/match", {
      method: "POST",
      body: JSON.stringify({ model_ids: Array.from(state.selectedModelIds) }),
    });
    state.decisions = res.decisions || {};
    state.selectedTestIds = new Set(Object.values(state.decisions).filter((d) => d.auto_selected).map((d) => d.test_id));
    renderMatchTable();
  }

  async function refreshModels() {
    const res = await api("/api/models");
    state.models = res.models || [];
    renderModels();
    await refreshMatch();
  }

  async function refreshRuns() {
    const res = await api("/api/runs");
    state.runs = res.runs || [];
    renderRunHistory();
  }

  async function refreshGitHub() {
    state.ghStatus = await api("/api/github/status");
    renderGitHubStatus();
  }

  function exportRun(fmt) {
    if (!state.currentRun) return;
    const url = `/api/runs/${encodeURIComponent(state.currentRun.run_id)}/export/${fmt}?lang=${state.lang}`;
    window.open(url, "_blank", "noopener,noreferrer");
  }

  async function uploadRun(dryRun) {
    if (!state.currentRun) return;
    const out = document.getElementById("gh-upload-result");
    const branch = document.getElementById("gh-branch-input").value.trim() || "benchmark-results";
    try {
      const res = await api(`/api/runs/${encodeURIComponent(state.currentRun.run_id)}/upload`, {
        method: "POST",
        body: JSON.stringify({ branch, dry_run: dryRun }),
      });
      out.textContent = JSON.stringify(res, null, 2);
    } catch (err) {
      out.textContent = `Error: ${err.message}`;
    }
  }

  function wireEvents() {
    document.getElementById("nav-models").addEventListener("click", () => switchView("models"));
    document.getElementById("nav-arena").addEventListener("click", () => switchView("arena"));
    document.getElementById("goto-arena-btn").addEventListener("click", () => switchView("arena"));
    window.addEventListener("hashchange", () => switchView(window.location.hash === "#arena" ? "arena" : "models"));

    document.getElementById("lang-uk").addEventListener("click", () => { state.lang = "uk"; applyLocale(); });
    document.getElementById("lang-en").addEventListener("click", () => { state.lang = "en"; applyLocale(); });

    document.getElementById("hf-search-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const q = document.getElementById("hf-search-input").value.trim();
      const box = document.getElementById("hf-search-results");
      clear(box);
      try {
        const res = await api("/api/models/search", { method: "POST", body: JSON.stringify({ query: q, limit: 12 }) });
        (res.results || []).forEach((item) => {
          const slug = sanitizeTestid(item.repo_id);
          const row = mk("div", { class: "result-item", "data-testid": `hf-result-${slug}` });
          row.appendChild(mk("span", { class: "mono" }, item.repo_id));
          const btn = mk("button", { type: "button", class: "btn btn-secondary btn-sm", "data-testid": `hf-download-btn-${slug}` }, t("downloadBtn"));
          btn.addEventListener("click", () => startDownload(item.repo_id));
          row.appendChild(btn);
          box.appendChild(row);
        });
      } catch (err) {
        box.appendChild(mk("div", { class: "badge badge-neg" }, err.message));
      }
    });

    document.getElementById("register-local-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const msg = document.getElementById("local-reg-msg");
      try {
        const path = document.getElementById("local-path-input").value.trim();
        const displayName = document.getElementById("local-name-input").value.trim() || null;
        const model = await api("/api/models/register-local", { method: "POST", body: JSON.stringify({ path, display_name: displayName }) });
        msg.textContent = `Registered: ${model.display_name}`;
        await refreshModels();
      } catch (err) {
        msg.textContent = `Error: ${err.message}`;
      }
    });

    document.getElementById("register-api-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const msg = document.getElementById("api-reg-msg");
      try {
        const baseUrl = document.getElementById("api-url-input").value.trim();
        const modelName = document.getElementById("api-model-input").value.trim();
        const apiKey = document.getElementById("api-key-input").value.trim() || null;
        const model = await api("/api/models/register-api", { method: "POST", body: JSON.stringify({ base_url: baseUrl, api_model_name: modelName, api_key: apiKey }) });
        document.getElementById("api-key-input").value = "";
        msg.textContent = `Connected: ${model.display_name}`;
        await refreshModels();
      } catch (err) {
        msg.textContent = `Error: ${err.message}`;
      }
    });

    document.getElementById("match-filter-input").addEventListener("input", renderMatchTable);
    document.getElementById("match-filter-status").addEventListener("change", renderMatchTable);

    document.getElementById("start-run-btn").addEventListener("click", async () => {
      const testIds = Array.from(state.selectedTestIds);
      if (!testIds.length) { appendLog("Select at least 1 test."); return; }
      const startBtn = document.getElementById("start-run-btn");
      const cancelBtn = document.getElementById("cancel-run-btn");
      const fill = document.getElementById("run-progress-fill");
      const bar = document.getElementById("run-progress-bar");
      startBtn.disabled = true;
      fill.style.width = "0%";
      bar.setAttribute("aria-valuenow", "0");
      const body = {
        model_ids: Array.from(state.selectedModelIds),
        test_ids: testIds,
        mode: document.getElementById("run-mode-select").value,
        device: document.getElementById("run-device-select").value,
        timeout_sec: Number(document.getElementById("run-timeout-input").value || 120),
        auto_upload: document.getElementById("auto-upload-toggle").checked,
      };
      try {
        const res = await api("/api/runs", { method: "POST", body: JSON.stringify(body) });
        const runId = res.run_id;
        state.activeRunId = runId;
        cancelBtn.disabled = false;
        document.getElementById("run-status-badge").textContent = "running";
        clear(document.getElementById("sse-log-panel"));
        appendLog(`Started ${runId}`);
        if (state.runEventSource) {
          state.runEventSource.close();
          state.runEventSource = null;
        }
        const es = new EventSource(`/api/runs/${encodeURIComponent(runId)}/events`);
        state.runEventSource = es;
        let finalized = false;
        const resetControls = () => {
          es.close();
          if (state.runEventSource === es) state.runEventSource = null;
          if (state.activeRunId === runId) state.activeRunId = null;
          cancelBtn.disabled = true;
          startBtn.disabled = false;
        };
        es.addEventListener("test_completed", (ev) => {
          try {
            const d = JSON.parse(ev.data);
            const pct = Math.round((d.index / Math.max(1, d.total)) * 100);
            fill.style.width = `${pct}%`;
            bar.setAttribute("aria-valuenow", String(pct));
            appendLog(`${d.test_id}: ${d.execution_status} / ${d.scientific_verdict} (${d.latency_sec}s)`);
          } catch (err) {
            appendLog(`Error parsing progress event: ${err.message}`);
          }
        });
        es.addEventListener("log", (ev) => {
          try {
            const d = JSON.parse(ev.data);
            appendLog(d.line || "");
          } catch (err) {
            appendLog(`Error parsing log event: ${err.message}`);
          }
        });
        const finish = async () => {
          if (finalized) return;
          finalized = true;
          resetControls();
          try {
            state.currentRun = await api(`/api/runs/${encodeURIComponent(runId)}`);
            await refreshRuns();
            renderResults();
          } catch (err) {
            document.getElementById("run-status-badge").textContent = "error";
            appendLog(`Error loading run results: ${err.message}`);
          }
        };
        es.addEventListener("run_completed", finish);
        es.addEventListener("run_cancelled", finish);
        es.addEventListener("run_failed", finish);
        es.addEventListener("error", async () => {
          if (finalized) return;
          finalized = true;
          resetControls();
          appendLog(`Stream connection error for ${runId}`);
          try {
            state.currentRun = await api(`/api/runs/${encodeURIComponent(runId)}`);
            await refreshRuns();
            renderResults();
          } catch (err) {
            document.getElementById("run-status-badge").textContent = "error";
            appendLog(`Error refreshing run status: ${err.message}`);
          }
        });
      } catch (err) {
        startBtn.disabled = false;
        cancelBtn.disabled = true;
        appendLog(`Error: ${err.message}`);
      }
    });

    document.getElementById("cancel-run-btn").addEventListener("click", async () => {
      const targetId = state.activeRunId || (state.currentRun && state.currentRun.status === "running" ? state.currentRun.run_id : null);
      if (!targetId) return;
      try {
        await api(`/api/runs/${encodeURIComponent(targetId)}/cancel`, { method: "POST" });
      } catch (err) {
        appendLog(`Cancel error: ${err.message}`);
        document.getElementById("cancel-run-btn").disabled = true;
        document.getElementById("start-run-btn").disabled = false;
      }
    });

    document.getElementById("export-json-btn").addEventListener("click", () => exportRun("json"));
    document.getElementById("export-md-btn").addEventListener("click", () => exportRun("md"));
    document.getElementById("export-html-btn").addEventListener("click", () => exportRun("html"));
    document.getElementById("gh-dry-run-btn").addEventListener("click", () => uploadRun(true));
    document.getElementById("gh-upload-btn").addEventListener("click", () => uploadRun(false));

    const modal = document.getElementById("github-token-modal");
    document.getElementById("gh-token-btn").addEventListener("click", () => { modal.hidden = false; });
    document.getElementById("gh-token-close").addEventListener("click", () => { modal.hidden = true; });
    document.getElementById("gh-token-save").addEventListener("click", async () => {
      const tok = document.getElementById("gh-token-input").value.trim();
      state.ghStatus = await api("/api/github/token", { method: "POST", body: JSON.stringify({ token: tok }) });
      document.getElementById("gh-token-input").value = "";
      renderGitHubStatus();
      modal.hidden = true;
    });
    document.getElementById("gh-token-clear").addEventListener("click", async () => {
      state.ghStatus = await api("/api/github/token", { method: "POST", body: JSON.stringify({ token: "" }) });
      renderGitHubStatus();
      modal.hidden = true;
    });
  }

  async function init() {
    wireEvents();
    switchView(window.location.hash === "#arena" ? "arena" : "models");
    const [env, presets, catalog] = await Promise.all([
      api("/api/environment"),
      api("/api/presets"),
      api("/api/catalog"),
    ]);
    state.env = env;
    state.presets = presets.presets || [];
    state.catalog = catalog.entries || [];
    renderHardware();
    renderPresets();
    await Promise.all([refreshModels(), refreshRuns(), refreshGitHub()]);
    applyLocale();
    renderResults();
  }

  init().catch((err) => {
    appendLog(`Initialization failed: ${err.message}`);
  });
})();
