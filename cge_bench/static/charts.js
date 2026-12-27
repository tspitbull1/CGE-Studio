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
    const svg = el("svg", { viewBox: "0 0 380 120", width: 380, height: 120, role: "img" });
    const byModel = (run && run.summary && run.summary.by_model) || {};
    const keys = Object.keys(byModel);
    if (!keys.length) {
      svg.appendChild(el("rect", { x: 10, y: 20, width: 360, height: 80, rx: 8, fill: "#131d31", stroke: "#1e293b" }));
      svg.appendChild(el("text", { x: 190, y: 64, fill: "#94a3b8", "font-size": 12, "text-anchor": "middle" }, "No run data"));
      clearAndMount(container, svg);
      return;
    }
    const maxTotal = Math.max(1, ...keys.map((k) => Number(byModel[k].total || 0)));
    const rowH = Math.min(28, 92 / keys.length);
    keys.slice(0, 4).forEach((k, idx) => {
      const m = byModel[k];
      const y = 16 + idx * (rowH + 6);
      const shortLabel = k.length > 18 ? k.slice(0, 17) + "…" : k;
      svg.appendChild(el("text", { x: 8, y: y + 12, fill: "#e2e8f0", "font-size": 10.5 }, shortLabel));
      const pW = Math.max(2, (Number(m.passed || 0) / maxTotal) * 200);
      const posW = Math.max(0, (Number(m.positive || 0) / maxTotal) * 200);
      svg.appendChild(el("rect", { x: 135, y: y + 2, width: 200, height: 10, rx: 3, fill: "#1e293b" }));
      svg.appendChild(el("rect", { x: 135, y: y + 2, width: pW.toFixed(1), height: 10, rx: 3, fill: "#38bdf8" }));
      if (posW > 0) svg.appendChild(el("rect", { x: 135, y: y + 13, width: posW.toFixed(1), height: 6, rx: 2, fill: "#22c55e" }));
      svg.appendChild(el("text", { x: 342, y: y + 11, fill: "#cbd5e1", "font-size": 10 }, `${m.passed}/${m.total}`));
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
