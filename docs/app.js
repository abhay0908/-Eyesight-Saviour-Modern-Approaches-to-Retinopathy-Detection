/* Eyesight Saviour: in-browser diabetic retinopathy grading with TensorFlow.js. */
(() => {
  "use strict";

  const MODEL_URL = "model/model.json";
  const META_URL = "model/meta.json";
  const GRADE_COLORS = ["--g0", "--g1", "--g2", "--g3", "--g4"];
  const FALLBACK_CLASSES = ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"];

  const $ = (sel) => document.querySelector(sel);
  const els = {
    status: $("#status"), statusText: $("#status-text"), statusNote: $("#status-note"),
    progress: $(".progress"), progressBar: $("#progress-bar"),
    dropzone: $("#dropzone"), fileInput: $("#file-input"), browseBtn: $("#browse-btn"),
    toolbar: $("#toolbar"), summary: $("#summary"), csvBtn: $("#csv-btn"), clearBtn: $("#clear-btn"),
    results: $("#results"), modelInfo: $("#model-info"), template: $("#card-template"), selftest: $("#selftest"),
  };

  const state = { model: null, meta: null, results: [], queue: Promise.resolve() };

  /* ---------- model loading ---------- */

  function setStatus(text, cls, note) {
    els.status.className = `status ${cls || ""}`.trim();
    els.statusText.textContent = text;
    els.statusNote.textContent = note || "";
  }

  async function loadModel() {
    try {
      const metaRes = await fetch(META_URL, { cache: "no-cache" });
      state.meta = metaRes.ok ? await metaRes.json() : {};
      state.meta.classes = state.meta.classes || FALLBACK_CLASSES;
      state.meta.imgSize = state.meta.imgSize || 224;

      state.model = await tf.loadGraphModel(MODEL_URL, {
        onProgress: (f) => { els.progressBar.style.width = `${Math.round(f * 100)}%`; },
      });

      // Warm up so the first real prediction is fast.
      const s = state.meta.imgSize;
      await tf.tidy(() => state.model.predict(tf.zeros([1, s, s, 3]))).data();

      els.progressBar.style.width = "100%";
      els.progress.classList.add("done");
      setStatus(`Model ready · ${tf.getBackend()} backend`, "ready", state.meta.note);
      els.modelInfo.textContent = `${state.meta.architecture || "EfficientNet"} · ${s}×${s} input` +
        (state.meta.exportedAt ? ` · exported ${state.meta.exportedAt.slice(0, 10)}` : "");
      els.dropzone.classList.remove("disabled");
      runSelfTestIfRequested();
    } catch (err) {
      console.error(err);
      setStatus("Could not load the model. Check that model/model.json is deployed next to this page.", "error");
      els.dropzone.classList.add("disabled");
    }
  }

  /* ---------- inference ---------- */

  function preprocess(img) {
    const s = state.meta.imgSize;
    return tf.tidy(() =>
      tf.browser.fromPixels(img)            // uint8 RGB, 0-255
        .resizeBilinear([s, s])
        .toFloat()                           // the model normalises internally
        .expandDims(0)
    );
  }

  async function predict(img) {
    const x = preprocess(img);
    try {
      const y = state.model.predict(x);
      const probs = Array.from(await y.data());
      y.dispose();
      const idx = probs.indexOf(Math.max(...probs));
      // Expected grade (probability-weighted) gives a smoother severity position.
      const expected = probs.reduce((acc, p, i) => acc + p * i, 0);
      return { probs, idx, expected };
    } finally {
      x.dispose();
    }
  }

  function loadImage(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("Could not decode image"));
      img.src = src;
    });
  }

  /* ---------- rendering ---------- */

  function cssVar(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }

  function makeCard(name, src) {
    const node = els.template.content.firstElementChild.cloneNode(true);
    node.classList.add("pending");
    node.querySelector("img").src = src;
    const fn = node.querySelector(".file-name");
    fn.textContent = name; fn.title = name;
    node.querySelector(".badge-grade").textContent = "…";
    node.querySelector(".badge-name").textContent = "Analysing";
    const list = node.querySelector(".probs");
    state.meta.classes.forEach((c, i) => {
      const li = document.createElement("li");
      li.innerHTML = `<span>${c}</span><span class="pct">–</span><div class="bar"><span></span></div>`;
      li.style.setProperty("--bar", `var(${GRADE_COLORS[i] || "--accent"})`);
      list.appendChild(li);
    });
    els.results.prepend(node);
    return node;
  }

  function fillCard(node, res) {
    const { probs, idx, expected } = res;
    const color = `var(${GRADE_COLORS[idx] || "--accent"})`;
    node.classList.remove("pending");
    node.style.setProperty("--grade", color);
    node.style.setProperty("--grade-soft", `color-mix(in srgb, ${color} 15%, transparent)`);
    node.querySelector(".badge-grade").textContent = idx;
    node.querySelector(".badge-name").textContent = state.meta.classes[idx];
    node.querySelector(".severity-marker").style.left = `${(expected / (probs.length - 1)) * 100}%`;
    node.querySelectorAll(".probs li").forEach((li, i) => {
      li.classList.toggle("top", i === idx);
      li.querySelector(".pct").textContent = `${(probs[i] * 100).toFixed(1)}%`;
      requestAnimationFrame(() => { li.querySelector(".bar > span").style.width = `${probs[i] * 100}%`; });
    });
    const conf = probs[idx];
    const hint = conf < 0.5 ? " · low confidence, consider a clearer photo" : "";
    node.querySelector(".confidence").textContent = `Confidence ${(conf * 100).toFixed(1)}%${hint}`;
  }

  function failCard(node, err) {
    node.classList.remove("pending"); node.classList.add("error");
    node.querySelector(".badge-grade").textContent = "!";
    node.querySelector(".badge-name").textContent = "Failed";
    node.querySelector(".confidence").textContent = err.message || String(err);
  }

  function renderSummary() {
    const done = state.results.filter((r) => r.result);
    if (!done.length) { els.toolbar.classList.add("hidden"); return; }
    els.toolbar.classList.remove("hidden");
    const counts = state.meta.classes.map((_, i) => done.filter((r) => r.result.idx === i).length);
    els.summary.innerHTML =
      `<strong>${done.length} image${done.length > 1 ? "s" : ""}</strong>` +
      counts.map((n, i) => n ? `<span class="pill"><span class="dot" style="background:var(${GRADE_COLORS[i]})"></span>${state.meta.classes[i]}: ${n}</span>` : "").join("");
  }

  /* ---------- input handling ---------- */

  function handleFiles(files) {
    if (!state.model) return;
    [...files].filter((f) => f.type.startsWith("image/")).forEach((file) => {
      const url = URL.createObjectURL(file);
      const node = makeCard(file.name, url);
      const entry = { name: file.name, result: null };
      state.results.push(entry);
      state.queue = state.queue.then(async () => {
        try {
          const img = await loadImage(url);
          entry.result = await predict(img);
          fillCard(node, entry.result);
        } catch (err) {
          console.error(err); failCard(node, err);
        } finally {
          renderSummary();
        }
      });
    });
  }

  function downloadCsv() {
    const cls = state.meta.classes;
    const rows = [["image", "predicted_grade", "predicted_class", "confidence", ...cls.map((c) => `p_${c}`)]];
    state.results.filter((r) => r.result).forEach(({ name, result: r }) => {
      rows.push([name, r.idx, cls[r.idx], r.probs[r.idx].toFixed(4), ...r.probs.map((p) => p.toFixed(4))]);
    });
    const csv = rows.map((r) => r.map((v) => `"${String(v).replace(/"/g, '""')}"`).join(",")).join("\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    a.download = "dr_predictions.csv";
    a.click();
    URL.revokeObjectURL(a.href);
  }

  function clearAll() {
    els.results.querySelectorAll("img").forEach((img) => URL.revokeObjectURL(img.src));
    els.results.innerHTML = "";
    state.results = [];
    renderSummary();
  }

  function wireEvents() {
    const dz = els.dropzone;
    dz.addEventListener("click", () => els.fileInput.click());
    dz.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); els.fileInput.click(); } });
    els.browseBtn.addEventListener("click", (e) => { e.stopPropagation(); els.fileInput.click(); });
    els.fileInput.addEventListener("change", () => { handleFiles(els.fileInput.files); els.fileInput.value = ""; });
    ["dragenter", "dragover"].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
    ["dragleave", "drop"].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
    dz.addEventListener("drop", (e) => handleFiles(e.dataTransfer.files));
    document.addEventListener("paste", (e) => {
      const files = [...(e.clipboardData?.items || [])].filter((i) => i.kind === "file").map((i) => i.getAsFile());
      if (files.length) handleFiles(files);
    });
    els.csvBtn.addEventListener("click", downloadCsv);
    els.clearBtn.addEventListener("click", clearAll);
  }

  /* ---------- headless self-test: ?selftest=<same-origin image url> ---------- */

  async function runSelfTestIfRequested() {
    const src = new URLSearchParams(location.search).get("selftest");
    if (!src) return;
    try {
      const img = await loadImage(src);
      const res = await predict(img);
      els.selftest.textContent = JSON.stringify({ ok: true, ...res });
    } catch (err) {
      els.selftest.textContent = JSON.stringify({ ok: false, error: String(err) });
    }
  }

  els.dropzone.classList.add("disabled");
  wireEvents();
  loadModel();
})();
