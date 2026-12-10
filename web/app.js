const PYODIDE_VERSION = "0.28.3";
const PYODIDE_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;
const PY_FILES = [
  "src/__init__.py", "src/text.py", "src/corpus.py", "src/bm25_lite.py",
  "src/retrieval.py", "src/local_embedder.py", "src/answer.py", "src/guard.py",
];
const DATA_FILES = ["data/catalog.json", "data/policies.json", "data/orders.json"];
const EXAMPLES = [
  "بكام أحمر الشفاه المطفي؟",
  "الشحن بكام لأسوان؟",
  "أقدر أرجّع ماسكارا مفتوحة؟",
  "حالة طلب SMP-10577 إيه؟",
  "بتقبلوا دفع بالكارت؟",
  "بتوظفوا حاليا؟",
];

const $ = (id) => document.getElementById(id);
const state = { pyodide: null, ready: false };

function setStatus(text, busy) {
  const el = $("status");
  el.textContent = text;
  el.classList.toggle("busy", !!busy);
  el.hidden = !text;
}

function escapeHtml(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function renderBody(text) {
  const safe = escapeHtml(text);
  const withBold = safe.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  return withBold.split(/\n{2,}/).map((p) => `<p>${p.replace(/\n/g, "<br>")}</p>`).join("");
}

function renderSources(sources, note) {
  if (!sources.length) {
    $("sources").innerHTML = note ? `<p class="muted">${escapeHtml(note)}</p>` : "";
    return;
  }
  const rows = sources.map((s) =>
    `<tr><td>${s.n}</td><td>${escapeHtml(s.label)}</td><td>${escapeHtml(s.type)}</td>` +
    `<td class="num">${s.confidence.toFixed(2)}</td></tr>`).join("");
  const head = note ? `<p class="muted">${escapeHtml(note)}</p>` : "";
  $("sources").innerHTML = head +
    `<table><thead><tr><th>#</th><th>المستند</th><th>النوع</th><th>درجة الثقة</th></tr></thead>` +
    `<tbody>${rows}</tbody></table>`;
}

// The runtime version lives in PYODIDE_VERSION only. Loading pyodide.js from a
// hard-coded tag in the page lets the glue and the wasm drift apart, which fails
// at WebAssembly.instantiate with an import mismatch.
function loadRuntime() {
  return new Promise((resolve, reject) => {
    if (window.loadPyodide) return resolve();
    const s = document.createElement("script");
    s.src = `${PYODIDE_URL}pyodide.js`;
    s.onload = () => resolve();
    s.onerror = () => reject(new Error(`could not load ${s.src}`));
    document.head.appendChild(s);
  });
}

async function boot() {
  setStatus("بيتجهز المساعد، ثواني...", true);
  await loadRuntime();
  const pyodide = await loadPyodide({ indexURL: PYODIDE_URL });
  await pyodide.loadPackage("numpy");

  const ROOT = "/home/pyodide/app";
  for (const dir of [`${ROOT}/src`, `${ROOT}/data`]) {
    try { pyodide.FS.mkdirTree(dir); } catch (e) { /* already there */ }
  }
  for (const path of [...PY_FILES, ...DATA_FILES]) {
    const res = await fetch(path);
    if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
    const text = await res.text();
    try {
      pyodide.FS.writeFile(`${ROOT}/${path}`, text);
    } catch (e) {
      throw new Error(`write ${path}: ${e && e.message ? e.message : e}`);
    }
  }
  const bridge = await (await fetch("web/bridge.py")).text();
  pyodide.FS.writeFile(`${ROOT}/bridge.py`, bridge);

  pyodide.runPython(
    `import os, sys\nos.chdir(${JSON.stringify(ROOT)})\nsys.path.insert(0, ${JSON.stringify(ROOT)})\nimport bridge`
  );
  state.pyodide = pyodide;
  state.ready = true;
  setStatus("");
}

function ask(question) {
  if (!state.ready) return;
  const out = state.pyodide.runPython(`bridge.ask(${JSON.stringify(question ?? "")})`);
  const data = JSON.parse(out);
  $("answer").innerHTML = renderBody(data.text);
  $("answer").hidden = false;
  $("answer").classList.toggle("refused", data.abstained);
  renderSources(data.sources, data.note);
  $("sourcesBox").open = true;
}

function init() {
  const chips = $("chips");
  EXAMPLES.forEach((text) => {
    const b = document.createElement("button");
    b.className = "chip";
    b.textContent = text;
    b.addEventListener("click", () => { $("q").value = text; ask(text); });
    chips.appendChild(b);
  });
  $("ask").addEventListener("click", () => ask($("q").value));
  $("clear").addEventListener("click", () => {
    $("q").value = "";
    $("answer").hidden = true;
    $("answer").innerHTML = "";
    $("sources").innerHTML = "";
    $("sourcesBox").open = false;
  });
  $("q").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask($("q").value); }
  });
  boot().catch((err) => {
    console.error("BOOT FAILED:", (err && err.message) || String(err), (err && err.stack) || "");
    setStatus("المساعد مش قادر يشتغل في المتصفح ده. جرّب تحديث الصفحة.", false);
  });
}

document.addEventListener("DOMContentLoaded", init);
