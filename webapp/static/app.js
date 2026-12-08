/* FloorPlan Segmentation: front end. No build step, no framework. */
(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
  const SVG_NS = "http://www.w3.org/2000/svg";

  // Vercel functions accept at most 4.5 MB per request; stay well below it.
  const MAX_UPLOAD_BYTES = 3.8 * 1024 * 1024;
  const MAX_SIDE = 2048;
  const CLASS_RGB = { 1: [255, 224, 140], 2: [40, 40, 40], 3: [220, 50, 50], 4: [40, 130, 230] };
  const CLASS_INFO = [
    { key: "room", label: "Room", color: "#FFE08C" },
    { key: "wall", label: "Wall", color: "#282828" },
    { key: "door", label: "Door", color: "#DC3232" },
    { key: "window", label: "Window", color: "#2882E6" },
    { key: "background", label: "Background", color: "#FFFFFF" },
  ];
  const SAMPLES = [
    { src: "/static/samples/plan-1.webp", name: "Plan A", file: "test_plan_A.webp", longSide: 952 },
    { src: "/static/samples/plan-2.webp", name: "Plan B", file: "test_plan_B.webp", longSide: 698 },
    { src: "/static/samples/plan-3.webp", name: "Plan C", file: "test_plan_C.webp", longSide: 709 },
  ];

  const state = {
    blob: null, fileName: "", imgW: 0, imgH: 0, imgURL: null,
    result: null, classIds: null, scale: null,
    view: "segmentation", layers: new Set([1, 2, 3, 4]), opacity: 0.6, detail: "rooms",
    busy: false,
  };

  const el = {
    form: $("#form"), file: $("#file"), dropzone: $("#dropzone"), fileName: $("#file-name"),
    samples: $("#samples"), longSide: $("#long-side"), longSideOut: $("#long-side-out"),
    doorWidth: $("#door-width"), run: $("#run"), runLabel: $("#run-label"),
    empty: $("#empty"), wrap: $("#canvas-wrap"), img: $("#plan-img"), canvas: $("#mask-canvas"),
    svg: $("#vector-svg"), loading: $("#loading"), loadingText: $("#loading-text"), error: $("#error"),
    opacity: $("#opacity"), opacityOut: $("#opacity-out"), dlImage: $("#dl-image"), dlJson: $("#dl-json"),
    results: $("#results"), resultsSub: $("#results-sub"), stats: $("#stats"),
    scaleState: $("#scale-state"), suggest: $("#suggest"), suggestText: $("#suggest-text"),
    useSuggest: $("#use-suggest"), mpp: $("#m-per-px"), applyScale: $("#apply-scale"), clearScale: $("#clear-scale"),
    coverageBar: $("#coverage-bar"), coverageLegend: $("#coverage-legend"), timing: $("#timing"),
    table: $("#detail-table"), status: $("#status"), statusText: $("#status-text"),
  };

  /* ---------------- formatting ---------------- */
  const nf = (v, d = 0) => Number(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
  const len = (px) => state.scale ? `${nf(px * state.scale, 2)} m` : `${nf(px)} px`;
  const area = (px2) => state.scale ? `${nf(px2 * state.scale ** 2, 2)} m²` : `${nf(px2)} px²`;
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const baseName = () => (state.fileName || "floorplan").replace(/\.[^.]+$/, "");

  /* ---------------- server status ---------------- */
  async function checkHealth() {
    try {
      const r = await fetch("/api/health");
      const j = await r.json();
      if (!j.model_file) throw new Error("missing");
      el.status.dataset.state = "ok";
      el.statusText.textContent = "Model ready";
    } catch {
      el.status.dataset.state = "error";
      el.statusText.textContent = "Model unavailable";
    }
  }

  /* ---------------- choosing an image ---------------- */
  function loadImage(src) {
    return new Promise((resolve, reject) => {
      const im = new Image();
      im.onload = () => resolve(im);
      im.onerror = () => reject(new Error("The file could not be opened as an image."));
      im.src = src;
    });
  }

  function canvasToBlob(canvas, type, quality) {
    return new Promise((resolve) => canvas.toBlob(resolve, type, quality));
  }

  /** Shrink big images in the browser so the upload fits Vercel's request limit. */
  async function prepareImage(file) {
    if (!/^image\/(png|jpeg|webp)$/.test(file.type)) {
      throw new Error("Use a PNG, JPG or WebP image. PDF plans can be exported to PNG first.");
    }
    if (file.size > 25 * 1024 * 1024) throw new Error("The image is larger than 25 MB.");
    const url = URL.createObjectURL(file);
    try {
      const im = await loadImage(url);
      let w = im.naturalWidth, h = im.naturalHeight;
      if (Math.min(w, h) < 32) throw new Error("The image is too small to be a floor plan.");
      const k = Math.min(1, MAX_SIDE / Math.max(w, h));
      if (k === 1 && file.size <= MAX_UPLOAD_BYTES) return { blob: file, w, h };
      w = Math.round(w * k); h = Math.round(h * k);
      const c = document.createElement("canvas");
      c.width = w; c.height = h;
      const ctx = c.getContext("2d");
      ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, w, h);
      ctx.drawImage(im, 0, 0, w, h);
      let blob = await canvasToBlob(c, "image/png");
      if (blob.size > MAX_UPLOAD_BYTES) blob = await canvasToBlob(c, "image/jpeg", 0.92);
      return { blob, w, h };
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  async function selectFile(file, { longSide = null, auto = false, sampleIndex = -1 } = {}) {
    hideError();
    try {
      const { blob, w, h } = await prepareImage(file);
      if (state.imgURL) URL.revokeObjectURL(state.imgURL);
      Object.assign(state, { blob, fileName: file.name || "floorplan.png", imgW: w, imgH: h,
        imgURL: URL.createObjectURL(blob), result: null, classIds: null, scale: null });
      el.img.src = state.imgURL;
      el.wrap.style.setProperty("--ratio", (w / h).toFixed(5));
      el.svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
      el.svg.replaceChildren();
      clearCanvas();
      el.empty.hidden = true;
      el.wrap.hidden = false;
      el.results.hidden = true;
      el.dlImage.disabled = el.dlJson.disabled = true;
      el.fileName.hidden = false;
      el.fileName.innerHTML = `<strong>${esc(state.fileName)}</strong> <span class="muted mono">${w} × ${h} px</span>`;
      setLongSide(longSide ?? 1200);
      $$(".sample", el.samples).forEach((b, i) => b.setAttribute("aria-pressed", String(i === sampleIndex)));
      el.run.disabled = false;
      setView(state.view === "original" ? "original" : state.view);
      if (auto) await analyze();
    } catch (e) {
      showError("This file can't be used", e.message);
    }
  }

  function setLongSide(v) {
    el.longSide.value = v;
    el.longSideOut.textContent = `${el.longSide.value} px`;
  }

  function buildSamples() {
    SAMPLES.forEach((s, i) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "sample";
      b.setAttribute("aria-pressed", "false");
      b.setAttribute("aria-label", `Analyze test ${s.name}`);
      b.innerHTML = `<img src="${s.src}" alt="" width="96" height="96" loading="lazy"><span>${esc(s.name)}</span>`;
      b.addEventListener("click", async () => {
        if (state.busy) return;
        const blob = await (await fetch(s.src)).blob();
        // Test plans are already at the training resolution, so keep their size.
        await selectFile(new File([blob], s.file, { type: "image/webp" }), { longSide: s.longSide, auto: true, sampleIndex: i });
      });
      el.samples.append(b);
    });
  }

  /* ---------------- running the model ---------------- */
  async function analyze() {
    if (!state.blob || state.busy) return;
    state.busy = true;
    hideError();
    el.run.disabled = true;
    el.runLabel.textContent = "Analyzing…";
    el.loading.hidden = false;
    const t0 = performance.now();
    const tick = setInterval(() => {
      const s = (performance.now() - t0) / 1000;
      el.loadingText.textContent = s < 6 ? "Running the U-Net…"
        : `Running the U-Net… ${s.toFixed(0)} s (the first request also loads the model)`;
    }, 500);

    const body = new FormData();
    body.append("file", state.blob, state.fileName);
    body.append("long_side", el.longSide.value);
    const dw = parseFloat(el.doorWidth.value);
    if (dw >= 0.5 && dw <= 1.5) body.append("door_width_m", String(dw));

    try {
      const r = await fetch("/api/analyze", { method: "POST", body });
      const text = await r.text();
      let j = null;
      try { j = JSON.parse(text); } catch { /* not JSON, e.g. a platform error page */ }
      if (!r.ok) {
        let msg = j && j.detail;
        if (Array.isArray(msg)) msg = msg.map((d) => d.msg).join("; ");
        if (!msg) msg = r.status === 413 ? "The image is too large for the server. Try a smaller image."
          : `The server answered with status ${r.status}. Try again in a moment.`;
        throw new Error(msg);
      }
      j.roundtrip_s = (performance.now() - t0) / 1000;
      await showResult(j);
    } catch (e) {
      const offline = e instanceof TypeError;
      showError("Analysis failed", offline ? "Could not reach the server. Check your connection and try again." : e.message, true);
    } finally {
      clearInterval(tick);
      state.busy = false;
      el.loading.hidden = true;
      el.run.disabled = false;
      el.runLabel.textContent = "Analyze plan";
    }
  }

  async function showResult(j) {
    state.result = j;
    state.scale = null;
    const maskImg = await loadImage(`data:image/png;base64,${j.mask_png}`);
    const [mw, mh] = j.work_size;
    const c = document.createElement("canvas");
    c.width = mw; c.height = mh;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(maskImg, 0, 0);
    const rgba = ctx.getImageData(0, 0, mw, mh).data;
    const ids = new Uint8Array(mw * mh);
    for (let i = 0; i < ids.length; i++) ids[i] = rgba[i * 4];
    state.classIds = ids;
    el.canvas.width = mw; el.canvas.height = mh;

    if (state.view === "original") setView("segmentation");
    renderOverlay();
    renderVector();
    renderResults();
    el.dlImage.disabled = el.dlJson.disabled = false;
    el.results.hidden = false;
  }

  /* ---------------- drawing ---------------- */
  function clearCanvas() {
    el.canvas.getContext("2d").clearRect(0, 0, el.canvas.width, el.canvas.height);
  }

  function renderOverlay() {
    if (!state.classIds) return;
    const { width: w, height: h } = el.canvas;
    const ctx = el.canvas.getContext("2d");
    const out = ctx.createImageData(w, h);
    const d = out.data, ids = state.classIds;
    const maskView = state.view === "mask";
    const a = maskView ? 255 : Math.round(state.opacity * 255);
    for (let i = 0; i < ids.length; i++) {
      const cls = ids[i], o = i * 4;
      if (cls > 0 && state.layers.has(cls)) {
        const rgb = CLASS_RGB[cls];
        d[o] = rgb[0]; d[o + 1] = rgb[1]; d[o + 2] = rgb[2]; d[o + 3] = a;
      } else if (maskView) {
        d[o] = d[o + 1] = d[o + 2] = 255; d[o + 3] = 255;
      }
    }
    ctx.putImageData(out, 0, 0);
  }

  const svgEl = (tag, attrs = {}) => {
    const n = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    return n;
  };

  function boxPoints(o) {
    const t = (o.angle_deg * Math.PI) / 180, c = Math.cos(t), s = Math.sin(t);
    const hw = o.width_px / 2, hd = o.depth_px / 2;
    return [[-hw, -hd], [hw, -hd], [hw, hd], [-hw, hd]]
      .map(([x, y]) => `${(o.cx + x * c - y * s).toFixed(1)},${(o.cy + x * s + y * c).toFixed(1)}`).join(" ");
  }

  function centroid(poly) {
    let a = 0, cx = 0, cy = 0;
    for (let i = 0; i < poly.length; i++) {
      const [x0, y0] = poly[i], [x1, y1] = poly[(i + 1) % poly.length];
      const f = x0 * y1 - x1 * y0;
      a += f; cx += (x0 + x1) * f; cy += (y0 + y1) * f;
    }
    if (Math.abs(a) < 1e-6) {
      const n = poly.length;
      return [poly.reduce((s, p) => s + p[0], 0) / n, poly.reduce((s, p) => s + p[1], 0) / n];
    }
    return [cx / (3 * a), cy / (3 * a)];
  }

  function renderVector() {
    const L = state.result && state.result.layout;
    el.svg.replaceChildren();
    if (!L) return;
    const g = svgEl("g", { class: "layout" });
    const rooms = svgEl("g", { "data-layer": "1" });
    const walls = svgEl("g", { "data-layer": "2" });
    const doors = svgEl("g", { "data-layer": "3" });
    const wins = svgEl("g", { "data-layer": "4" });
    const labels = svgEl("g", { "data-layer": "1" });
    const fs = Math.max(11, Math.round(Math.max(state.imgW, state.imgH) / 70));

    L.rooms.forEach((r, i) => {
      rooms.append(svgEl("polygon", { class: "room", points: r.polygon.map((p) => p.join(",")).join(" ") }));
      const [x, y] = centroid(r.polygon);
      const t = svgEl("text", { class: "label", x: x.toFixed(1), y: y.toFixed(1), "font-size": fs, "stroke-width": fs / 4 });
      t.textContent = state.scale ? `R${i + 1} · ${nf(r.area_px * state.scale ** 2, 1)} m²` : `R${i + 1}`;
      labels.append(t);
    });
    L.walls.forEach((w) => walls.append(svgEl("line", {
      class: "wall", x1: w.x1, y1: w.y1, x2: w.x2, y2: w.y2, "stroke-width": Math.max(1.5, w.thickness_px),
    })));
    L.doors.forEach((d) => doors.append(svgEl("polygon", { class: "door", points: boxPoints(d) })));
    L.windows.forEach((d) => wins.append(svgEl("polygon", { class: "window", points: boxPoints(d) })));
    g.append(rooms, walls, doors, wins, labels);
    el.svg.append(g, svgEl("g", { id: "hl" }));
    applyLayerVisibility();
  }

  function applyLayerVisibility() {
    $$("[data-layer]", el.svg).forEach((n) => { n.hidden = !state.layers.has(Number(n.dataset.layer)); });
  }

  function highlight(kind, i) {
    const hl = $("#hl", el.svg);
    if (!hl) return;
    hl.replaceChildren();
    if (kind == null) return;
    const L = state.result.layout;
    if (kind === "rooms") {
      hl.append(svgEl("polygon", { class: "hl", points: L.rooms[i].polygon.map((p) => p.join(",")).join(" ") }));
    } else if (kind === "walls") {
      const w = L.walls[i];
      hl.append(svgEl("line", { class: "hl-line", x1: w.x1, y1: w.y1, x2: w.x2, y2: w.y2,
        "stroke-width": Math.max(6, w.thickness_px + 6), "stroke-opacity": 0.75 }));
    } else {
      hl.append(svgEl("polygon", { class: "hl", points: boxPoints(L[kind][i]) }));
    }
  }

  function setView(v) {
    state.view = v;
    el.wrap.dataset.view = v;
    const r = $(`input[name="view"][value="${v}"]`);
    if (r) r.checked = true;
    renderOverlay();
  }

  /* ---------------- results ---------------- */
  function stat(label, value, unit = "", note = "") {
    return `<div class="panel stat"><p class="stat__label">${label}</p>
      <p class="stat__value">${value}${unit ? `<span class="stat__unit">${unit}</span>` : ""}</p>
      ${note ? `<p class="stat__note">${note}</p>` : ""}</div>`;
  }

  function renderResults() {
    const j = state.result, L = j.layout;
    el.resultsSub.innerHTML = `${esc(state.fileName)} · ${j.image_size[0]} × ${j.image_size[1]} px · analysed at ${j.work_size[0]} × ${j.work_size[1]} px`;
    const floor = L.rooms.reduce((s, r) => s + r.area_px, 0);
    const wallLen = L.walls.reduce((s, w) => s + w.length_px, 0);
    const [fa, fu] = state.scale ? [nf(floor * state.scale ** 2, 1), "m²"] : [nf(floor), "px²"];
    const [wl, wu] = state.scale ? [nf(wallLen * state.scale, 1), "m"] : [nf(wallLen), "px"];
    const scaleNote = state.scale ? "" : "set a scale for metres";
    el.stats.innerHTML = [
      stat("Rooms", j.counts.rooms),
      stat("Walls", j.counts.walls),
      stat("Doors", j.counts.doors),
      stat("Windows", j.counts.windows),
      stat("Floor area", fa, fu, scaleNote),
      stat("Wall length", wl, wu, scaleNote),
      stat("Model time", nf(j.timing_s.model, 2), "s", `${nf(j.roundtrip_s, 1)} s including upload`),
    ].join("");

    // scale
    const sug = j.suggested_m_per_px;
    el.scaleState.classList.toggle("is-set", !!state.scale);
    el.scaleState.innerHTML = state.scale
      ? `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>
         <span>Scale set: <strong class="mono">${state.scale.toPrecision(4)} m/px</strong>. Lengths and areas are in metres.</span>`
      : `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/></svg>
         <span>No scale yet: lengths and areas are in pixels.</span>`;
    el.suggest.hidden = !sug;
    if (sug) {
      el.suggestText.innerHTML = `Suggested from ${L.doors.length} detected doors, assuming ${nf(j.door_width_m, 2)} m doors: <strong class="mono">${sug.toPrecision(4)} m/px</strong>`;
    }

    // coverage
    const cov = j.coverage;
    const order = ["room", "wall", "door", "window", "background"];
    el.coverageBar.innerHTML = order.map((k) => {
      const c = CLASS_INFO.find((x) => x.key === k).color;
      return `<span style="--c:${c};width:${(cov[k] * 100).toFixed(2)}%"></span>`;
    }).join("");
    el.coverageBar.setAttribute("aria-label", "Share of pixels per class: " +
      order.map((k) => `${k} ${(cov[k] * 100).toFixed(1)}%`).join(", "));
    el.coverageLegend.innerHTML = order.map((k) => {
      const info = CLASS_INFO.find((x) => x.key === k);
      return `<li><span class="swatch" style="--c:${info.color}"></span>${info.label}<span class="mono">${(cov[k] * 100).toFixed(1)}%</span></li>`;
    }).join("");
    el.timing.textContent = `Resize ${nf(j.timing_s.resize, 2)} s · model ${nf(j.timing_s.model, 2)} s · vectorization ${nf(j.timing_s.vectorize, 2)} s on the server.`;

    for (const k of ["rooms", "walls", "doors", "windows"]) $(`#c-${k}`).textContent = L[k].length;
    renderTable();
  }

  function renderTable() {
    const L = state.result.layout, kind = state.detail, items = L[kind];
    const heads = {
      rooms: ["#", "Area", "Corners"],
      walls: ["#", "Direction", "Length", "Thickness"],
      doors: ["#", "Width", "Depth", "Angle"],
      windows: ["#", "Width", "Depth", "Angle"],
    }[kind];
    const row = (o, i) => {
      if (kind === "rooms") return [`R${i + 1}`, area(o.area_px), o.polygon.length];
      if (kind === "walls") return [`W${i + 1}`, o.orientation, len(o.length_px), len(o.thickness_px)];
      return [`${kind === "doors" ? "D" : "N"}${i + 1}`, len(o.width_px), len(o.depth_px), `${nf(o.angle_deg)}°`];
    };
    const caption = `<caption class="visually-hidden">Detected ${kind}</caption>`;
    const thead = `<thead><tr>${heads.map((h, i) => `<th scope="col" class="${i > 0 && h !== "Direction" ? "num" : ""}">${h}</th>`).join("")}</tr></thead>`;
    const body = items.length
      ? items.map((o, i) => `<tr tabindex="0" data-i="${i}">${row(o, i).map((c, k) =>
          `<td class="${k > 0 && heads[k] !== "Direction" ? "num" : ""}">${esc(c)}</td>`).join("")}</tr>`).join("")
      : `<tr><td colspan="${heads.length}" class="muted">No ${kind} were detected in this plan.</td></tr>`;
    el.table.innerHTML = caption + thead + `<tbody>${body}</tbody>`;
  }

  function setScale(v) {
    state.scale = v && v > 0 ? v : null;
    el.mpp.value = state.scale ? state.scale.toPrecision(4) : "";
    renderVector();
    renderResults();
  }

  /* ---------------- downloads ---------------- */
  function download(blob, name) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = name;
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  function scaledLayout() {
    const L = structuredClone(state.result.layout), s = state.scale;
    L.m_per_px = s;
    for (const w of L.walls) { w.length_m = s ? w.length_px * s : null; w.thickness_m = s ? w.thickness_px * s : null; }
    for (const d of [...L.doors, ...L.windows]) d.width_m = s ? d.width_px * s : null;
    for (const r of L.rooms) r.area_m2 = s ? r.area_px * s * s : null;
    return L;
  }

  function downloadJson() {
    const j = state.result;
    const out = {
      source_file: state.fileName,
      image_size: j.image_size,
      working_size: j.work_size,
      model: "ResNet-34 U-Net (ImageNet-pretrained), CubiCasa5K",
      m_per_px: state.scale,
      suggested_m_per_px: j.suggested_m_per_px,
      note: state.scale ? "Scale confirmed by the user." : "No scale: lengths and areas are in pixels of the image.",
      counts: j.counts,
      pixel_coverage: j.coverage,
      ...scaledLayout(),
    };
    download(new Blob([JSON.stringify(out, null, 2)], { type: "application/json" }), `${baseName()}_layout.json`);
  }

  async function downloadImage() {
    const { imgW: w, imgH: h } = state;
    const c = document.createElement("canvas");
    c.width = w; c.height = h;
    const ctx = c.getContext("2d");
    ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, w, h);
    if (state.view !== "mask") {
      ctx.globalAlpha = state.view === "vector" ? 0.3 : 1;
      ctx.drawImage(el.img, 0, 0, w, h);
      ctx.globalAlpha = 1;
    }
    if (state.view === "segmentation" || state.view === "mask") {
      ctx.imageSmoothingEnabled = state.view !== "mask";
      ctx.drawImage(el.canvas, 0, 0, w, h);
    }
    if (state.view === "vector") {
      const clone = el.svg.cloneNode(true);
      clone.setAttribute("xmlns", SVG_NS);
      clone.setAttribute("width", w); clone.setAttribute("height", h);
      $("#hl", clone)?.remove();
      $$("[hidden]", clone).forEach((n) => n.remove());
      const css = `.room{fill:#FFE08C;fill-opacity:.55;stroke:#C9A23A;stroke-width:1.5}.wall{stroke:#282828;stroke-linecap:square}
        .door{fill:#DC3232;fill-opacity:.25;stroke:#DC3232;stroke-width:2}.window{fill:#2882E6;fill-opacity:.25;stroke:#2882E6;stroke-width:2}
        .label{fill:#171717;font-family:Arial,sans-serif;font-weight:600;paint-order:stroke;stroke:#fff;text-anchor:middle;dominant-baseline:middle}`;
      const style = document.createElementNS(SVG_NS, "style");
      style.textContent = css;
      clone.prepend(style);
      const src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(new XMLSerializer().serializeToString(clone));
      ctx.drawImage(await loadImage(src), 0, 0, w, h);
    }
    download(await canvasToBlob(c, "image/png"), `${baseName()}_${state.view}.png`);
  }

  /* ---------------- errors ---------------- */
  function showError(title, msg, retry = false) {
    el.error.innerHTML = `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4"/><path d="M12 17h.01"/></svg>
      <div><strong>${esc(title)}</strong><p>${esc(msg)}</p></div>
      ${retry ? '<button class="btn btn--secondary" type="button" id="retry">Try again</button>' : ""}`;
    el.error.hidden = false;
    $("#retry")?.addEventListener("click", analyze);
  }
  function hideError() { el.error.hidden = true; }

  /* ---------------- model card ---------------- */
  async function loadModelCard() {
    try {
      const m = await (await fetch("/api/model")).json();
      const dep = m.test_results.find((r) => r.deployed);
      $("#model-sub").textContent = `${m.name}. ${m.task}. Trained and tested on ${m.dataset}.`;

      const target = (label, value, t) => `<div class="panel stat target">
          <p class="stat__label">${label}</p>
          <p class="stat__value">${nf(value, 3)}</p>
          ${t != null ? `<div class="meter" role="img" aria-label="${label} ${nf(value, 3)}, target ${nf(t, 2)}">
              <span class="meter__fill" style="width:${value * 100}%"></span><span class="meter__target" style="left:${t * 100}%"></span></div>
            <p class="stat__note">Target ≥ ${nf(t, 2)} <span class="badge badge--ok">${value >= t ? "Met" : "Not met"}</span></p>`
            : `<p class="stat__note">Test set</p>`}
        </div>`;
      $("#targets").innerHTML = [
        target("Wall F1", dep.wall_f1, m.targets.wall_f1),
        target("Room F1", dep.room_f1, m.targets.room_f1),
        target("Door F1", dep.door_f1), target("Window F1", dep.window_f1), target("Mean IoU", dep.miou),
      ].join("");

      const cols = [["miou", "mIoU"], ["wall_f1", "Wall F1"], ["room_f1", "Room F1"], ["door_f1", "Door F1"], ["window_f1", "Window F1"]];
      const several = m.test_results.length > 1;
      const best = Object.fromEntries(cols.map(([k]) => [k, Math.max(...m.test_results.map((r) => r[k]))]));
      $("#compare-table").innerHTML = `<caption class="visually-hidden">Test metrics of the model${several ? "s" : ""}</caption>
        <thead><tr><th scope="col">Model</th>${cols.map(([, l]) => `<th scope="col" class="num">${l}</th>`).join("")}<th scope="col" class="num">Best epoch</th></tr></thead>
        <tbody>${m.test_results.map((r) => `<tr class="${r.deployed ? "is-deployed" : ""}">
          <th scope="row">${esc(r.label)}${r.deployed ? '<span class="badge">In this app</span>' : ""}</th>
          ${cols.map(([k]) => `<td class="num ${several && r[k] === best[k] ? "best" : ""}">${nf(r[k], 3)}</td>`).join("")}
          <td class="num">${r.best_epoch}</td></tr>`).join("")}</tbody>`;
      $("#metric-notes").textContent = (several ? "Bold marks the best value in each column. " : "") +
        (m.test_floors ? `${m.test_floors} test floors, never seen in training. ` : "") +
        Object.entries(m.metric_notes).map(([k, v]) => `${(cols.find(([c]) => c === k) || [k, k])[1]}: ${v}`).join(" · ") + ".";

      $("#pipeline").innerHTML = m.pipeline.map((s) => `<li>${esc(s)}</li>`).join("");
      $("#classes").innerHTML = m.classes.map((c) => `<li><span class="swatch" style="--c:${c.color}"></span>${c.id} · ${esc(c.name)}</li>`).join("");
      const ex = m.export || {};
      $("#export-note").textContent = ex.placeholder
        ? "Warning: the server is using placeholder weights, not the trained model."
        : `Served with ONNX Runtime from ${ex.source || "the trained checkpoint"} (epoch ${ex.epoch ?? "?"}); ` +
          `matches the PyTorch model on ${nf((ex.onnx_vs_pytorch_pixel_agreement ?? 1) * 100, 3)}% of pixels.`;
    } catch {
      $("#model-sub").textContent = "The model card could not be loaded.";
    }
  }

  /* ---------------- events ---------------- */
  el.file.addEventListener("change", () => { if (el.file.files[0]) selectFile(el.file.files[0]); el.file.value = ""; });
  ["dragenter", "dragover"].forEach((t) => el.dropzone.addEventListener(t, (e) => { e.preventDefault(); el.dropzone.classList.add("is-over"); }));
  ["dragleave", "drop"].forEach((t) => el.dropzone.addEventListener(t, () => el.dropzone.classList.remove("is-over")));
  el.dropzone.addEventListener("drop", (e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) selectFile(f); });
  el.form.addEventListener("submit", (e) => { e.preventDefault(); analyze(); });
  el.longSide.addEventListener("input", () => setLongSide(el.longSide.value));
  $$('input[name="view"]').forEach((r) => r.addEventListener("change", () => setView(r.value)));
  $$("#layers input").forEach((c) => c.addEventListener("change", () => {
    const v = Number(c.value);
    c.checked ? state.layers.add(v) : state.layers.delete(v);
    renderOverlay();
    applyLayerVisibility();
  }));
  el.opacity.addEventListener("input", () => {
    state.opacity = el.opacity.value / 100;
    el.opacityOut.textContent = `${el.opacity.value}%`;
    if (state.view !== "segmentation") setView("segmentation"); else renderOverlay();
  });
  $$('input[name="detail"]').forEach((r) => r.addEventListener("change", () => { state.detail = r.value; renderTable(); }));
  const rowOf = (e) => e.target.closest("tr[data-i]");
  el.table.addEventListener("mouseover", (e) => { const tr = rowOf(e); if (tr) highlight(state.detail, Number(tr.dataset.i)); });
  el.table.addEventListener("mouseleave", () => highlight(null));
  el.table.addEventListener("focusin", (e) => { const tr = rowOf(e); if (tr) highlight(state.detail, Number(tr.dataset.i)); });
  el.table.addEventListener("focusout", () => highlight(null));
  el.useSuggest.addEventListener("click", () => setScale(state.result.suggested_m_per_px));
  el.applyScale.addEventListener("click", () => {
    const v = parseFloat(el.mpp.value);
    if (!(v > 0 && v < 1)) { el.mpp.setCustomValidity("Enter a number between 0 and 1."); el.mpp.reportValidity(); return; }
    el.mpp.setCustomValidity("");
    setScale(v);
  });
  el.mpp.addEventListener("input", () => el.mpp.setCustomValidity(""));
  el.mpp.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); el.applyScale.click(); } });
  el.clearScale.addEventListener("click", () => setScale(null));
  el.dlJson.addEventListener("click", downloadJson);
  el.dlImage.addEventListener("click", downloadImage);

  buildSamples();
  checkHealth();
  loadModelCard();
})();
