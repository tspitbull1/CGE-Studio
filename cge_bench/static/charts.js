(() => {
  const SVG_NS = "http://www.w3.org/2000/svg";

  function el(tag, attrs = {}, text = null) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      node.setAttribute(k, String(v));
    }
    if (text !== null) node.textContent = String(text);
    return node;
  }

  function clearAndMount(container, svg) {
    if (!container) return;
    while (container.firstChild) container.removeChild(container.firstChild);
    container.appendChild(svg);
  }

  function renderVerdictStacked(container, summary) {
    const s = summary || {};
    const segments = [
      ["POSITIVE", Number(s.scientific_positive || 0), "#22c55e"],
      ["CONTRACT", Number(s.scientific_contract_verified || 0), "#38bdf8"],
      ["RECORDED", Number(s.scientific_recorded || 0), "#94a3b8"],
      ["INCONC", Number(s.scientific_inconclusive || 0), "#f59e0b"],
      ["NEGATIVE", Number(s.scientific_negative || 0), "#ef4444"],
      ["STUB", Number(s.scientific_stub_excluded || 0), "#64748b"],
    ];
    const total = Math.max(1, segments.reduce((a, x) => a + x[1], 0));
    const svg = el("svg", { viewBox: "0 0 380 110", width: 380, height: 110, role: "img" });
    svg.appendChild(el("rect", { x: 10, y: 18, width: 360, height: 28, rx: 6, fill: "#1e293b" }));
    let x = 10;
    let lx = 10;
    let ly = 68;
    segments.forEach(([label, val, color], idx) => {
      if (val > 0) {
        const w = Math.max(4, (val / total) * 360);
        svg.appendChild(el("rect", { x: x.toFixed(1), y: 18, width: w.toFixed(1), height: 28, fill: color }));
        x += w;
      }
      if (idx === 3) { lx = 10; ly = 90; }
      svg.appendChild(el("rect", { x: lx, y: ly - 9, width: 10, height: 10, rx: 2, fill: color }));
      svg.appendChild(el("text", { x: lx + 14, y: ly, fill: "#cbd5e1", "font-size": 11 }, `${label}: ${val}`));
      lx += 120;
    });
    clearAndMount(container, svg);
  }

  function renderComparisonBars(container, run) {
    const byModel = (run && run.summary && run.summary.by_model) || {};
    const rawKeys = Object.keys(byModel);
    const modelKeys = rawKeys.filter((k) => k !== "no_llm");
    const keys = modelKeys.length ? modelKeys : rawKeys;
    if (!keys.length) {
      const emptySvg = el("svg", { viewBox: "0 0 380 120", width: 380, height: 120, role: "img", "aria-label": "Model comparison" });
      emptySvg.appendChild(el("rect", { x: 10, y: 20, width: 360, height: 80, rx: 8, fill: "#131d31", stroke: "#1e293b" }));
      emptySvg.appendChild(el("text", { x: 190, y: 64, fill: "#94a3b8", "font-size": 12, "text-anchor": "middle" }, "No run data"));
      clearAndMount(container, emptySvg);
      return;
    }

    const displayNames = {};
    if (run && Array.isArray(run.models)) {
      run.models.forEach((m) => {
        if (m && m.model_id) displayNames[m.model_id] = m.display_name || m.model_id;
      });
    }
    const analysisRows = {};
    const analysis = run && (run.analysis_en || run.analysis_uk);
    if (analysis && Array.isArray(analysis.model_comparison)) {
      analysis.model_comparison.forEach((row) => {
        if (row && row.model_id) analysisRows[row.model_id] = row;
      });
    }

    const rowH = 32;
    const svgH = Math.max(120, 26 + keys.length * rowH + 8);
    const svg = el("svg", { viewBox: `0 0 380 ${svgH}`, width: 380, height: svgH, role: "img", "aria-label": "Model comparison" });

    // Compact legend
    svg.appendChild(el("rect", { x: 112, y: 6, width: 8, height: 8, rx: 2, fill: "#38bdf8" }));
    svg.appendChild(el("text", { x: 124, y: 13, fill: "#94a3b8", "font-size": 9 }, "pass"));
    svg.appendChild(el("rect", { x: 158, y: 6, width: 8, height: 8, rx: 2, fill: "#22c55e" }));
    svg.appendChild(el("text", { x: 170, y: 13, fill: "#94a3b8", "font-size": 9 }, "positive"));
    svg.appendChild(el("text", { x: 238, y: 13, fill: "#94a3b8", "font-size": 9 }, "pass/tot · lat · tok/s"));

    const maxTotal = Math.max(1, ...keys.map((k) => Number(byModel[k].total || 0)));
    const barW = 120;
    keys.forEach((k, idx) => {
      const m = byModel[k] || {};
      const mc = analysisRows[k] || {};
      const y = 24 + idx * rowH;
      const fullLabel = displayNames[k] || k;
      const shortLabel = fullLabel.length > 15 ? fullLabel.slice(0, 14) + "…" : fullLabel;
      const passed = Number(m.passed || 0);
      const total = Number(m.total || 0);
      const positive = Number(m.positive || 0);
      const lat = typeof m.avg_latency_sec === "number" ? m.avg_latency_sec : (typeof mc.avg_latency_sec === "number" ? mc.avg_latency_sec : null);
      const tps = typeof m.avg_throughput_tok_s === "number" ? m.avg_throughput_tok_s : (typeof mc.avg_throughput_tok_s === "number" ? mc.avg_throughput_tok_s : null);
      const latStr = lat !== null ? `${lat.toFixed(2)}s` : "—";
      const tpsStr = tps !== null ? `${tps.toFixed(1)} t/s` : "—";

      const g = el("g");
      g.appendChild(el("title", {}, `${fullLabel}: ${passed}/${total} passed, ${positive} positive, ${latStr}, ${tpsStr}`));
      g.appendChild(el("text", { x: 8, y: y + 12, fill: "#e2e8f0", "font-size": 10 }, shortLabel));
      g.appendChild(el("rect", { x: 112, y: y + 2, width: barW, height: 9, rx: 3, fill: "#1e293b" }));
      if (passed > 0) {
        const pW = Math.max(2, (passed / maxTotal) * barW);
        g.appendChild(el("rect", { x: 112, y: y + 2, width: pW.toFixed(1), height: 9, rx: 3, fill: "#38bdf8" }));
      }
      g.appendChild(el("rect", { x: 112, y: y + 13, width: barW, height: 6, rx: 2, fill: "#0f172a" }));
      if (positive > 0) {
        const posW = Math.max(2, (positive / maxTotal) * barW);
        g.appendChild(el("rect", { x: 112, y: y + 13, width: posW.toFixed(1), height: 6, rx: 2, fill: "#22c55e" }));
      }
      g.appendChild(el("text", { x: 238, y: y + 10, fill: "#cbd5e1", "font-size": 9.5 }, `${passed}/${total} · +${positive}`));
      g.appendChild(el("text", { x: 238, y: y + 21, fill: "#94a3b8", "font-size": 9 }, `${latStr} · ${tpsStr}`));
      svg.appendChild(g);
    });
    clearAndMount(container, svg);
  }

  function renderFamilyHeatmap(container, run) {
    const svg = el("svg", { viewBox: "0 0 380 120", width: 380, height: 120, role: "img" });
    const byFam = (run && run.summary && run.summary.by_family) || {};
    const fams = Object.keys(byFam);
    if (!fams.length) {
      svg.appendChild(el("rect", { x: 10, y: 20, width: 360, height: 80, rx: 8, fill: "#131d31", stroke: "#1e293b" }));
      svg.appendChild(el("text", { x: 190, y: 64, fill: "#94a3b8", "font-size": 12, "text-anchor": "middle" }, "No family data"));
      clearAndMount(container, svg);
      return;
    }
    const cols = Math.min(4, Math.max(1, fams.length));
    const cellW = Math.floor(356 / cols);
    fams.slice(0, 12).forEach((fam, idx) => {
      const f = byFam[fam];
      const r = Math.floor(idx / cols);
      const c = idx % cols;
      const x = 12 + c * cellW;
      const y = 14 + r * 34;
      const ratio = f.total > 0 ? f.passed / f.total : 0;
      const fill = ratio >= 0.8 ? "#065f46" : ratio >= 0.4 ? "#1e3a8a" : "#7f1d1d";
      svg.appendChild(el("rect", { x, y, width: cellW - 6, height: 28, rx: 6, fill, stroke: "#334155" }));
      svg.appendChild(el("text", { x: x + 8, y: y + 18, fill: "#f8fafc", "font-size": 10.5 }, `${fam}: ${f.passed}/${f.total}`));
    });
    clearAndMount(container, svg);
  }

  window.CGE_CHARTS = { renderVerdictStacked, renderComparisonBars, renderFamilyHeatmap };
})();
