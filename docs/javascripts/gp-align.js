// Interactive panels of the page "How GPAlign works, visually".
// Plain DOM and SVG, no dependencies. Every curve is synthetic: a sum of
// cosines with fixed random phases whose amplitudes follow the Matern-3/2
// spectrum, so one set of random numbers serves every slider position.
(function () {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  const COMPONENTS = 300;
  const STEP = 1 / COMPONENTS; // Hz between components, which span 0 to 1 Hz

  function random(seed) {
    return function () {
      seed = (seed + 0x6d2b79f5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  const next = random(42);
  const FREQUENCY = [], PHASE = [];
  for (let k = 0; k < COMPONENTS; k++) {
    FREQUENCY.push((k + 0.5) * STEP);
    PHASE.push(2 * Math.PI * next());
  }

  const matern = (lag, ell) => {
    const d = (Math.sqrt(3) * Math.abs(lag)) / ell;
    return (1 + d) * Math.exp(-d);
  };
  const spectrum = (f, ell) => {
    const rate = Math.sqrt(3) / ell, w = 2 * Math.PI * f;
    return (4 * rate ** 3) / (rate * rate + w * w) ** 2;
  };
  // Squared amplitude of each cosine, scaled so that they sum to two: unit variance.
  function powers(ell) {
    const p = FREQUENCY.map((f) => spectrum(f, ell));
    const total = p.reduce((a, b) => a + b, 0);
    return p.map((v) => (2 * v) / total);
  }
  const range = (lo, hi, n) => Array.from({ length: n }, (_, i) => lo + ((hi - lo) * i) / (n - 1));

  function element(name, attributes, parent, text) {
    const node = document.createElementNS(NS, name);
    for (const key in attributes) node.setAttribute(key, attributes[key]);
    if (text !== undefined) node.textContent = text;
    if (parent) parent.appendChild(node);
    return node;
  }

  // One small chart. `spec.lines` is a list of {x, y, cls, dots}; `spec.marks` of {x, text}.
  function chart(svg, spec) {
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    const W = spec.width || 360, H = spec.height || 190;
    const m = { l: spec.yticks ? 44 : 10, r: 10, t: 24, b: 36 };
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const log = !!spec.log;
    const ty = (v) => (log ? Math.log10(v) : v);
    const [x0, x1] = spec.x, [y0, y1] = spec.y.map(ty);
    const px = (v) => m.l + ((v - x0) / (x1 - x0)) * (W - m.l - m.r);
    const py = (v) => H - m.b - ((ty(v) - y0) / (y1 - y0)) * (H - m.t - m.b);
    element("text", { x: m.l, y: 13, class: "gpa-title" }, svg, spec.title);
    for (const v of spec.yticks || []) {
      element("line", { x1: m.l, x2: W - m.r, y1: py(v), y2: py(v), class: "gpa-grid" }, svg);
      const shown = log ? "10" + superscript(Math.round(Math.log10(v))) : String(v);
      element("text", { x: m.l - 6, y: py(v) + 3.5, class: "gpa-tick", "text-anchor": "end" }, svg, shown);
    }
    element("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: "gpa-axis" }, svg);
    for (const v of spec.xticks) {
      element("line", { x1: px(v), x2: px(v), y1: H - m.b, y2: H - m.b + 4, class: "gpa-axis" }, svg);
      element("text", { x: px(v), y: H - m.b + 16, class: "gpa-tick", "text-anchor": "middle" }, svg, String(v));
    }
    element("text", { x: (m.l + W - m.r) / 2, y: H - 4, class: "gpa-label", "text-anchor": "middle" }, svg, spec.xlabel);
    for (const mark of spec.marks || []) {
      element("line", { x1: px(mark.x), x2: px(mark.x), y1: m.t, y2: H - m.b, class: "gpa-mark" }, svg);
      // At the foot of the line: the curve peaks at its head.
      if (mark.text) element("text", { x: px(mark.x) + 4, y: H - m.b - 6, class: "gpa-tick" }, svg, mark.text);
    }
    const clip = (v) => Math.max(m.t - 2, Math.min(H - m.b + 2, v));
    for (const line of spec.lines) {
      if (line.dots) {
        line.x.forEach((v, i) => element("circle", { cx: px(v), cy: clip(py(line.y[i])), r: 3.5, class: line.cls }, svg));
        continue;
      }
      const points = line.x.map((v, i) => `${px(v).toFixed(1)},${clip(py(line.y[i])).toFixed(1)}`);
      element("polyline", { points: points.join(" "), class: "gpa-line " + line.cls }, svg);
    }
  }
  const superscript = (n) => String(n).replace(/-/g, "⁻").replace(/\d/g, (d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[d]);

  function slider(parent, name, min, max, step, value, unit, update) {
    const label = document.createElement("label");
    label.className = "gpa-control";
    const text = document.createElement("span");
    text.textContent = name;
    const input = document.createElement("input");
    Object.assign(input, { type: "range", min, max, step, value });
    const output = document.createElement("output");
    const show = () => (output.textContent = `${Number(input.value)} ${unit}`);
    input.addEventListener("input", () => { show(); update(); });
    label.append(text, input, output);
    parent.appendChild(label);
    show();
    return input;
  }

  function scaffold(root, charts, legend) {
    root.textContent = "";
    const controls = document.createElement("div");
    controls.className = "gpa-controls";
    const key = document.createElement("div");
    key.className = "gpa-legend";
    for (const [cls, text] of legend) {
      const item = document.createElement("span");
      const swatch = document.createElement("i");
      swatch.className = cls;
      item.append(swatch, text);
      key.appendChild(item);
    }
    const grid = document.createElement("div");
    grid.className = "gpa-charts";
    const svgs = charts.map((wide) => {
      const svg = element("svg", { role: "img", class: wide ? "gpa-wide" : "" });
      grid.appendChild(svg);
      return svg;
    });
    const note = document.createElement("p");
    note.className = "gpa-note";
    note.setAttribute("aria-live", "polite");
    root.append(controls, key, grid, note);
    return { controls, svgs, note };
  }

  function lengthScale(root) {
    const ui = scaffold(root, [true, false, false], [["gpa-a", "latent time course"]]);
    const t = range(0, 120, 481), lags = range(0, 20, 161), f = range(0.002, 0.5, 200);
    const update = () => {
      const ell = Number(input.value), p = powers(ell);
      const draw = t.map((s) => FREQUENCY.reduce((sum, fk, k) => sum + Math.sqrt(p[k]) * Math.cos(2 * Math.PI * fk * s + PHASE[k]), 0));
      chart(ui.svgs[0], { width: 740, height: 170, title: "One draw (same random numbers at every setting)", x: [0, 120], y: [-3.4, 3.4], xticks: [0, 20, 40, 60, 80, 100, 120], xlabel: "Time (s)", lines: [{ x: t, y: draw, cls: "gpa-a" }] });
      chart(ui.svgs[1], { title: "Covariance", x: [0, 20], y: [0, 1.05], xticks: [0, 5, 10, 15, 20], yticks: [0, 0.5, 1], xlabel: "Time between two moments (s)", lines: [{ x: lags, y: lags.map((v) => matern(v, ell)), cls: "gpa-a" }] });
      chart(ui.svgs[2], { title: "Spectrum (variance per Hz)", log: true, x: [0, 0.5], y: [1e-4, 100], xticks: [0, 0.1, 0.2, 0.3, 0.4, 0.5], yticks: [1e-4, 1e-2, 1, 100], xlabel: "Frequency (Hz)", lines: [{ x: f, y: f.map((v) => Math.max(spectrum(v, ell), 1e-4)), cls: "gpa-a" }] });
      const half = lags.find((v) => matern(v, ell) <= 0.5);
      ui.note.textContent = `The covariance falls to one half for moments ${half.toFixed(1)} s apart.`;
    };
    const input = slider(ui.controls, "Length scale", 0.5, 12, 0.5, 3, "s", update);
    update();
  }

  function response(root) {
    const ui = scaffold(root, [true, false, false], [["gpa-a", "latent, seen directly"], ["gpa-b", "seen through the response"]]);
    const t = range(0, 90, 361), u = range(-4, 14, 181), lags = range(-10, 16, 209), p = powers(3);
    const update = () => {
      const lag = Number(shift.value), width = Number(spread.value);
      const gain = FREQUENCY.map((fk) => Math.exp(-2 * (Math.PI * width * fk) ** 2));
      const direct = t.map((s) => FREQUENCY.reduce((sum, fk, k) => sum + Math.sqrt(p[k]) * Math.cos(2 * Math.PI * fk * s + PHASE[k]), 0));
      const seen = t.map((s) => FREQUENCY.reduce((sum, fk, k) => sum + Math.sqrt(p[k]) * gain[k] * Math.cos(2 * Math.PI * fk * (s - lag) + PHASE[k]), 0));
      const kernel = u.map((v) => Math.exp(-0.5 * ((v - lag) / width) ** 2) / (width * Math.sqrt(2 * Math.PI)));
      const power = p.reduce((sum, v, k) => sum + (v / 2) * gain[k] ** 2, 0);
      const correlation = lags.map((v) => FREQUENCY.reduce((sum, fk, k) => sum + (p[k] / 2) * gain[k] * Math.cos(2 * Math.PI * fk * (v - lag)), 0) / Math.sqrt(power));
      chart(ui.svgs[0], { width: 740, height: 170, title: "The same signal before and after the response", x: [0, 90], y: [-3.4, 3.4], xticks: [0, 15, 30, 45, 60, 75, 90], xlabel: "Time (s)", lines: [{ x: t, y: direct, cls: "gpa-a" }, { x: t, y: seen, cls: "gpa-b" }] });
      chart(ui.svgs[1], { title: "Response", x: [-4, 14], y: [0, 1.4], xticks: [-4, 0, 4, 8, 12], yticks: [0, 0.5, 1], xlabel: "Response lag (s)", lines: [{ x: u, y: kernel, cls: "gpa-b" }] });
      chart(ui.svgs[2], { title: "Correlation between the two", x: [-10, 16], y: [-0.3, 1.05], xticks: [-10, -5, 0, 5, 10, 15], yticks: [0, 0.5, 1], xlabel: "Second series later by (s)", marks: [{ x: lag, text: "lag" }], lines: [{ x: lags, y: correlation, cls: "gpa-b" }] });
      const peak = Math.max(...correlation);
      ui.note.textContent = `The correlation peaks at ${lag} s, at ${peak.toFixed(2)}. A wider response removes fast variation, which lowers and broadens the peak.`;
    };
    const shift = slider(ui.controls, "Lag", 0, 8, 0.5, 2, "s", update);
    const spread = slider(ui.controls, "Width", 0.3, 3, 0.1, 1, "s", update);
    update();
  }

  function aliasing(root) {
    const ui = scaffold(root, [true], [["gpa-b", "the signal"], ["gpa-a", "the wave its samples match"], ["gpa-dot", "samples"]]);
    const t = range(0, 20, 801);
    const update = () => {
      const f = Number(frequency.value), dt = Number(interval.value);
      const apparent = Math.abs(f - Math.round(f * dt) / dt);
      const samples = range(0, 20 - (20 % dt), Math.floor(20 / dt) + 1);
      const lines = [{ x: t, y: t.map((s) => Math.cos(2 * Math.PI * f * s)), cls: "gpa-b gpa-thin" }];
      const folded = Math.abs(apparent - f) > 1e-9;
      if (folded) lines.push({ x: t, y: t.map((s) => Math.cos(2 * Math.PI * apparent * s)), cls: "gpa-a" });
      lines.push({ x: samples, y: samples.map((s) => Math.cos(2 * Math.PI * f * s)), cls: "gpa-dot", dots: true });
      chart(ui.svgs[0], { width: 740, height: 190, title: `A ${f.toFixed(2)} Hz wave sampled every ${dt} s`, x: [0, 20], y: [-1.15, 1.15], xticks: [0, 4, 8, 12, 16, 20], xlabel: "Time (s)", lines });
      const limit = (0.5 / dt).toFixed(3).replace(/0+$/, "").replace(/\.$/, "");
      ui.note.textContent = folded
        ? `This clock resolves up to ${limit} Hz. The samples are those of a ${apparent.toFixed(2)} Hz wave, so the two belong to one alias set.`
        : `This clock resolves up to ${limit} Hz, so the wave appears at its own frequency.`;
    };
    const frequency = slider(ui.controls, "Signal frequency", 0.02, 0.5, 0.01, 0.4, "Hz", update);
    const interval = slider(ui.controls, "Sampling interval", 1, 3, 1, 2, "s", update);
    update();
  }

  const WIDGETS = { "length-scale": lengthScale, response, aliasing };
  function mount() {
    document.querySelectorAll("[data-gp-align]").forEach((root) => {
      const build = WIDGETS[root.dataset.gpAlign];
      if (build && !root.dataset.mounted) {
        root.dataset.mounted = "true";
        build(root);
      }
    });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", mount);
  else mount();
  if (window.document$ && window.document$.subscribe) window.document$.subscribe(mount);
})();
