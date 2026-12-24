"use strict";
/* Local AI studio: hardware, model library, model configuration, runtimes, speech, benchmarks, knowledge and 3D.
 *
 * Same contract as the rest of the dashboard: every number is what the server
 * returned for this render, "estimated" and "measured" are never mixed, and
 * every control calls a route that performs (and audits) the action.
 */

const AI_TABS = [["hardware", "Hardware"], ["models", "Model library"], ["config", "Model configuration"], ["runtimes", "Runtimes"],
  ["speech", "Speech studio"], ["bench", "Benchmark studio"], ["knowledge", "Knowledge & 3D"]];
const aiUi = { tab: "hardware", filter: "", category: "", preview: null, ref: "@default", ask: "", sentence: "Guten Morgen. Jó reggelt. Good morning.", spoken: null, heard: null };
const mb = (v) => (v === null || v === undefined ? "–" : v >= 1024 ? `${(v / 1024).toFixed(1)} GB` : `${Math.round(v)} MB`);
const num = (v, d = 1) => (v === null || v === undefined ? "–" : Number(v).toFixed(d));
const mid = (o) => (o && typeof o === "object" ? o.p50 ?? o.mean : o);
const quiet = (p) => p.catch((e) => ({ unavailable: e.message }));
const b64 = (file) => new Promise((resolve, reject) => { const r = new FileReader(); r.onerror = reject;
  r.onload = () => resolve(String(r.result).split(",")[1]); r.readAsDataURL(file); });

VIEWS.splice(3, 0, ["ai", "Local AI"]);
LOADERS.ai = async () => {
  const tab = (location.hash.match(/^#\/ai\/(\w+)/) || [])[1];
  if (AI_TABS.some(([t]) => t === tab)) aiUi.tab = tab;
  const overview = await quiet(api("GET", "/api/ai"));
  if (overview.unavailable) return overview;
  const pages = {
    hardware: () => api("GET", "/api/ai/hardware"), models: () => api("GET", "/api/ai/models"), config: () => api("GET", "/api/ai/assignments"),
    runtimes: async () => ({ ...(await api("GET", "/api/ai/runtimes")), live: await api("GET", "/api/ai/inference") }),
    speech: async () => ({ ...(await api("GET", "/api/ai/speech")), speakers: await api("GET", "/api/ai/speakers") }), bench: () => api("GET", "/api/ai/benchmarks"), knowledge: () => api("GET", "/api/ai/graph"),
  };
  return { overview, page: await quiet(pages[aiUi.tab]()) };
};

// Offline-strict is visible on every view: it changes what the whole system may do.
const aiChrome = renderChrome;
renderChrome = function () {  // eslint-disable-line no-global-assign
  aiChrome();
  const ai = store.state && store.state.ai;
  const tab = [...$("#nav").children].find((b) => b.textContent.startsWith("Local AI"));
  if (tab && ai && ai.mode.offline_strict) tab.append(h("span", { class: "count offline", title: "Offline-strict is on" }, "offline"));
};

function meter(value, total, cls) {
  const share = total ? Math.min(1, Math.max(0, value / total)) : 0;
  return h("span", { class: `meter wide ${cls || ""}`, role: "img", "aria-label": `${Math.round(share * 100)}%` }, h("i", { width: `${(share * 100).toFixed(1)}%` }));
}
function spark(points, max, label, unit) {
  const W = 260, H = 44;
  if (points.length < 2) return h("div", { class: "dim small" }, `${label}: collecting samples…`);
  const x = (i) => (i / (points.length - 1)) * W, y = (v) => H - 3 - (Math.min(v, max) / (max || 1)) * (H - 6);
  const last = points[points.length - 1];
  return h("div", { class: "spark" }, h("div", { class: "row spread small" }, h("span", { class: "dim" }, label), h("span", { class: "mono" }, `${Math.round(last)} ${unit}`)),
    s("svg", { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none", role: "img", "aria-label": `${label}, last ${points.length} samples, now ${Math.round(last)} ${unit}` },
      s("title", {}, `${label}: min ${Math.round(Math.min(...points))}, max ${Math.round(Math.max(...points))} ${unit}`),
      s("line", { x1: 0, x2: W, y1: H - 3, y2: H - 3, class: "axis" }),
      s("polyline", { points: points.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" "), class: "trace", "vector-effect": "non-scaling-stroke" })));
}
function modeBar(o) {
  const m = o.mode, set = (changes, label) => act(label, () => api("POST", "/api/ai/settings", changes));
  const toggle = (key, on, label, warn) => h("button", { class: `btn small switch${on ? " on" : ""}${on && warn ? " warn" : ""}`, role: "switch", "aria-checked": String(on),
    onclick: () => { if (key !== "offline_strict" && !on && !confirm(`${label}: allow this? It lets data leave this machine.`)) return; set({ [key]: !on }, `${label} ${on ? "off" : "on"}`); } },
    h("i", {}), label);
  const profile = h("select", { "aria-label": "Routing profile", disabled: m.offline_strict, onchange: (e) => set({ profile: e.target.value }, "Routing profile changed") },
    o.profiles.filter((p) => p !== "offline_strict").map((p) => h("option", { value: p, selected: p === o.profile }, p.replace("_", " "))));
  const t = o.inference.totals, press = o.hardware.pressure;
  return h("div", { class: "modebar" },
    toggle("offline_strict", m.offline_strict, "Offline-strict"),
    toggle("allow_external", m.allow_external, "External runtimes", true), toggle("allow_downloads", m.allow_downloads, "Model acquisition", true),
    h("label", { class: "row small" }, h("span", { class: "dim" }, "Routing"), m.offline_strict ? chip("offline strict") : profile),
    h("span", { class: "grow" }),
    press.vram ? pill("vram pressure") : null, press.saturated ? pill("gpu saturated") : null, press.thermal ? pill("overheating") : null,
    h("span", { class: "dim small" }, `${o.models.total} models · ${o.resources.slots.length} loaded · ${o.inference.active.length} running · ${t.requests} requests, ${t.fallbacks} fallbacks, ${t.blocked} blocked`));
}

RENDER.ai = () => {
  const d = store.data;
  if (d.unavailable || !d.overview) return panel("Local AI", h("div", { class: "empty" }, d.unavailable || "Loading…"));
  const tabs = h("div", { class: "tabs", role: "tablist" }, AI_TABS.map(([id, title]) => h("button", { role: "tab", "aria-selected": String(id === aiUi.tab),
    onclick: () => { aiUi.tab = id; location.hash = `#/ai/${id}`; } }, title)));
  const body = d.page.unavailable ? panel("Unavailable", h("div", { class: "empty" }, d.page.unavailable)) : AI_PAGE[aiUi.tab](d.page, d.overview);
  return [modeBar(d.overview), tabs].concat(body);
};
const AI_PAGE = {};

// ----------------------------------------------------------------- hardware
AI_PAGE.hardware = (d, o) => {
  const slots = d.resources.slots;
  const cards = d.gpus.map((g, i) => {
    const hist = d.history.map((s) => s.gpus.find((x) => x.i === g.index)).filter(Boolean), prof = d.profiles[i] || {};
    const hot = g.temperature_c !== null && g.temperature_c >= d.thresholds.temperature_limit_c;
    return h("section", { class: "panel gpu" },
      h("header", {}, h("h2", {}, `GPU ${g.index}`), h("span", { class: "row" }, chip(`compute ${g.compute_capability || "?"}`), chip(g.uuid ? g.uuid.slice(0, 12) : "no uuid"))),
      h("h3", {}, g.name),
      h("div", { class: "measure" }, h("div", { class: "row spread" }, h("span", {}, "VRAM"), h("span", { class: "mono" }, `${mb(g.memory_used_mb)} of ${mb(g.memory_total_mb)}`)),
        meter(g.memory_used_mb, g.memory_total_mb, g.memory_used_mb / g.memory_total_mb >= d.thresholds.vram_critical ? "bad" : ""),
        h("div", { class: "dim small" }, `${mb(g.memory_free_mb)} free · ${mb(d.thresholds.vram_reserve_mb)} held in reserve · ${mb((d.resources.devices[i] || {}).budgetMB)} available to load models`)),
      h("div", { class: "measure" }, h("div", { class: "row spread" }, h("span", {}, "Utilisation"), h("span", { class: "mono" }, g.utilization === null ? "–" : `${Math.round(g.utilization * 100)}%`)),
        meter(g.utilization || 0, 1, (g.utilization || 0) >= d.thresholds.gpu_saturated ? "bad" : "")),
      kv([["Temperature", h("span", { class: hot ? "bad" : "" }, g.temperature_c === null ? "–" : `${g.temperature_c} °C${hot ? " — over the limit" : ""}`)],
        ["Power", g.power_w === null ? "–" : `${num(g.power_w, 0)} W${g.power_limit_w ? ` of ${num(g.power_limit_w, 0)} W` : ""}`],
        ["Precision", (prof.precisions || []).join(", ") || "–"],
        ["PCIe link", g.pcie ? h("span", { class: g.pcie.reduced ? "bad" : "" }, `gen ${g.pcie.generation || "?"} ×${g.pcie.width || "?"}${g.pcie.reduced ? ` — below what the card supports (gen ${g.pcie.generationMax} ×${g.pcie.widthMax}); models load more slowly` : ""}`) : "not reported"],
        ["Largest model that fits", prof.largestModelB ? Object.entries(prof.largestModelB).map(([q, b]) => `${q}: ~${b} B params`).join(" · ") : "–"]]),
      h("div", { class: "dim small" }, "“Largest model” is an estimate from free memory: weights plus KV cache and runtime overhead at a 4k context. A load confirms it."),
      h("div", { class: "grid cols-2 tight" }, spark(hist.map((x) => x.used), g.memory_total_mb, "VRAM used", "MB"), spark(hist.map((x) => (x.util || 0) * 100), 100, "Utilisation", "%")));
  });
  return [
    d.gpus.length ? h("div", { class: `grid ${d.gpus.length > 1 ? "cols-2" : ""}` }, cards)
      : panel("GPU", h("div", { class: "empty" }, `No NVIDIA GPU is observable on this machine (${d.error || "nvidia-smi and NVML were not found"}). Models still run wherever their runtime puts them, but memory is not managed and placement is not planned.`)),
    panel("Loaded models", table([
      { title: "Model", cell: (r) => h("span", { class: "mono" }, r.model) }, { title: "State", cell: (r) => pill(r.active ? "executing" : r.state) },
      { title: "Device", cell: (r) => (r.external ? "held by its runtime" : Object.keys(r.devices).map((k) => `GPU ${k}`).join(", ") || "unmanaged") },
      { title: "Planned", cell: (r) => (r.external ? "–" : mb(r.planMB)) }, { title: "Measured", cell: (r) => (r.measuredMB ? mb(r.measuredMB) : h("span", { class: "dim" }, "not yet")) },
      { title: "Running", cell: (r) => `${r.active}/${r.limit}${r.queued ? ` · ${r.queued} queued` : ""}` }, { title: "Uses", cell: (r) => r.uses },
      { title: "", cell: (r) => h("span", { class: "row" },
        h("button", { class: "btn small", onclick: () => act(r.pinned ? "Unpinned" : "Pinned", () => api("POST", `/api/ai/model/${r.pinned ? "unpin" : "pin"}`, { id: r.model })) }, r.pinned ? "Unpin" : "Pin"),
        h("button", { class: "btn small", disabled: r.active > 0, onclick: () => act("Unloaded", () => api("POST", "/api/ai/model/unload", { id: r.model })) }, "Unload")) }], slots),
      h("span", { class: "dim small" }, `${d.resources.stats.loads} loads · ${d.resources.stats.evictions} evictions · ${d.resources.stats.oom} out-of-memory recoveries · idle models unload after ${Math.round(d.resources.limits.idleUnloadS / 60)} min`)),
    h("div", { class: "grid cols-3" },
      panel("Driver", kv([["Source", d.source], ["Driver", d.cuda.driver], ["CUDA", d.cuda.version], ["Available", d.cuda.available ? "yes" : "no"]])),
      panel("System", kv([["CPU", d.cpu.model], ["Cores", d.cpu.cores], ["Architecture", d.cpu.arch], ["RAM", `${mb(d.ram.available_mb)} free of ${mb(d.ram.total_mb)}`]])),
      panel("Model storage", d.storage.length ? d.storage.map((p) => h("div", { class: "measure" }, h("div", { class: "row spread small" }, h("span", { class: "mono" }, short(p.path, 40)), h("span", {}, `${mb(p.free_mb)} free`)), meter(p.total_mb - p.free_mb, p.total_mb)))
        : h("div", { class: "empty" }, "No model directory exists yet."))),
  ];
};

// ------------------------------------------------------------ model library
function fitCell(m) {
  if (!m.fit.managed) return h("span", { class: "dim" }, "unmanaged");
  return h("span", { title: m.fit.reason || "" }, `${mb(m.fit.needMB)} `, h("span", { class: "dim small" }, m.fit.basis),
    m.fit.fits || ["loaded", "idle", "executing"].includes(m.status) ? null : h("div", { class: "small bad" }, "does not fit in free VRAM now"));
}
async function showModel(id) {
  const m = await api("GET", `/api/ai/model?id=${encodeURIComponent(id)}`), e = m.estimate, resident = ["loaded", "idle", "executing", "loading"].includes(m.status);
  const go = (verb, label, extra) => act(label, () => api("POST", `/api/ai/model/${verb}`, Object.assign({ id: m.id }, extra || {}))).then((r) => r && (verb === "remove" ? closeDrawer() : showModel(m.id)));
  const bm = m.benchmarks || {};
  openDrawer(m.name,
    h("div", { class: "row" }, pill(m.status), chip(m.category), chip(m.format), chip(m.backend), m.lifecycle.reason ? h("span", { class: "dim small" }, m.lifecycle.reason) : null),
    h("div", { class: "row" },
      resident ? h("button", { class: "btn small", onclick: () => go("unload", "Unloaded") }, "Unload") : h("button", { class: "btn small primary", disabled: m.status !== "available", onclick: () => go("load", "Loaded") }, "Load now"),
      h("button", { class: "btn small", onclick: () => go("validate", "Integrity checked") }, "Verify files"),
      m.status === "quarantined" ? h("button", { class: "btn small", onclick: () => go("release", "Released") }, "Release")
        : h("button", { class: "btn small danger", onclick: () => { const reason = prompt("Why quarantine this model?"); if (reason) go("quarantine", "Quarantined", { reason }); } }, "Quarantine"),
      ["failed", "unavailable", "deprecated"].includes(m.status) ? h("button", { class: "btn small", onclick: () => go("restore", "Restored") }, "Mark available") : null,
      h("button", { class: "btn small", onclick: () => { const alias = prompt("Alias for this model (letters, digits, - . _)"); if (alias) go("alias", "Alias saved", { alias }); } }, "Add alias"),
      h("button", { class: "btn small danger", disabled: resident, onclick: () => confirm(`Forget ${m.id}? The files are not deleted.`) && go("remove", "Removed") }, "Remove")),
    kv([["Id", h("span", { class: "mono" }, m.id)], ["Aliases", m.aliases.join(", ") || "–"], ["Provider", m.provider], ["Architecture", m.architecture], ["Version", m.version],
      ["Capabilities", h("span", { class: "chips" }, (m.capabilities || []).map(chip))], ["Tasks", (m.supportedTasks || []).join(", ")], ["Languages", (m.languages || []).join(", ") || "–"],
      ["Runtime", `${m.backend}${m.runtime.provider ? ` via ${m.runtime.provider}` : ""}${m.runtime.quantization ? ` · ${m.runtime.quantization}` : ""}`],
      ["Used by", m.assigned_to.join(", ") || "nothing"], ["License", (m.license || {}).name || "not recorded"], ["Source", (m.provenance || {}).source]]),
    h("h3", {}, "Memory"),
    kv([["Estimate", `${mb(e.totalMB)} = weights ${mb(e.weightsMB)} + KV cache ${mb(e.kvCacheMB)} + overhead ${mb(e.overheadMB)}`], ["Basis", e.basis], ["Context", `${e.context} tokens`],
      ["Measured", e.measuredMB ? `${mb(e.measuredMB)} (observed when loaded)` : "not loaded on a managed GPU yet"], ["Fits now", m.fit.managed ? (m.fit.fits ? "yes" : `no — ${m.fit.reason}`) : "no GPU is observable"]]),
    h("h3", {}, "Files and integrity"),
    kv([["Path", h("span", { class: "mono" }, (m.files || {}).path || "held by its runtime")], ["Size", m.files && m.files.sizeBytes ? mb(m.files.sizeBytes / 1048576) : "–"],
      ["SHA-256", m.files && m.files.sha256 ? hash(m.files.sha256) : "not pinned yet — verify files to pin it"], ["Security", (m.security || {}).classification || "internal"]]),
    Object.keys(bm).length ? [h("h3", {}, "Benchmarks (measured)"), kv(Object.entries(bm).map(([k, r]) => [k, typeof r === "object"
      ? [r.tokens_per_s && `${num(r.tokens_per_s)} tok/s`, mid(r.ttft_ms) && `first token ${ms(mid(r.ttft_ms))}`, r.rtf && `RTF ${num(r.rtf, 3)}`, r.texts_per_s && `${num(r.texts_per_s)} texts/s`, r.peak_vram_mb && `peak ${mb(r.peak_vram_mb)}`].filter(Boolean).join(" · ") || pretty(r) : String(r)]))] : null,
    h("h3", {}, "Revisions"),
    table([{ title: "Rev", cell: (v) => v.revision }, { title: "When", cell: (v) => clock(v.ts) }, { title: "By", cell: (v) => v.by }, { title: "Note", cell: (v) => v.note || "" },
      { title: "", cell: (v) => (v.revision === m.versions[0].revision ? h("span", { class: "dim" }, "current") : h("button", { class: "btn small", onclick: () => go("rollback", "Rolled back", { revision: v.revision }) }, "Restore")) }], m.versions),
    h("details", {}, h("summary", {}, "Manifest"), h("pre", {}, pretty(Object.fromEntries(Object.entries(m).filter(([k]) => !["versions", "benchmark_history", "estimate", "fit", "stats", "slot", "aliases", "assigned_to"].includes(k)))))));
}
AI_PAGE.models = (d, o) => {
  const want = aiUi.filter.toLowerCase();
  const rows = d.models.filter((m) => (!aiUi.category || m.category === aiUi.category) && (!want || `${m.id} ${m.name} ${m.format} ${m.backend}`.toLowerCase().includes(want)));
  const search = h("input", { class: "grow", placeholder: "Filter by name, format or runtime…", "aria-label": "Filter models", value: aiUi.filter, oninput: (e) => { aiUi.filter = e.target.value; redrawModels(); } });
  const kinds = h("select", { "aria-label": "Category", onchange: (e) => { aiUi.category = e.target.value; render(); } },
    h("option", { value: "" }, "All categories"), d.categories.filter((c) => d.models.some((m) => m.category === c)).map((c) => h("option", { value: c, selected: c === aiUi.category }, c)));
  const list = h("div", { id: "ai-models" });
  function redrawModels() {
    const w = aiUi.filter.toLowerCase();
    list.replaceChildren(modelTable(d.models.filter((m) => (!aiUi.category || m.category === aiUi.category) && (!w || `${m.id} ${m.name} ${m.format} ${m.backend}`.toLowerCase().includes(w)))));
  }
  const modelTable = (items) => table([
    { title: "Model", cell: (m) => h("span", {}, h("strong", {}, m.name), h("div", { class: "mono dim" }, m.id)) }, { title: "Category", cell: (m) => m.category },
    { title: "Format · runtime", cell: (m) => `${m.format} · ${m.backend}` }, { title: "State", cell: (m) => pill(m.status) },
    { title: "Memory need", cell: fitCell }, { title: "Speed", cell: (m) => { const g = (m.benchmarks || {}).generation; return g && g.tokens_per_s ? `${num(g.tokens_per_s)} tok/s` : h("span", { class: "dim" }, "not measured"); } },
    { title: "Requests", cell: (m) => (m.stats ? m.stats.requests : 0) }], items, (m) => showModel(m.id));
  list.append(modelTable(rows));
  const scan = d.last_scan;
  const acquire = h("form", { class: "inline", onsubmit: (e) => { e.preventDefault(); const f = e.target; act("Model acquired and registered",
    () => api("POST", "/api/ai/acquire", { url: f.url.value.trim(), sha256: f.sha.value.trim() })); } },
    h("input", { name: "url", class: "grow", placeholder: "https://approved-source/model.gguf", "aria-label": "Model URL", required: true }),
    h("input", { name: "sha", placeholder: "expected SHA-256", "aria-label": "Expected SHA-256", required: true, pattern: "[0-9a-fA-F]{64}" }),
    h("button", { class: "btn", disabled: !o.mode.allow_downloads }, "Acquire"));
  return [
    panel("Model library", h("div", { class: "stack" }, h("div", { class: "row" }, search, kinds), list),
      [h("button", { class: "btn", onclick: () => act("Scan finished", () => api("POST", "/api/ai/scan", {})) }, "Scan directories"),
        h("button", { class: "btn", onclick: () => openDrawer("Register a model", jsonForm({ label: "Model manifest (JSON)", submit: "Register",
          placeholder: '{ "id": "my-llm", "name": "my-llm", "category": "llm", "format": "served", "runtime": { "backend": "vllm", "provider": "vllm", "served_name": "my-llm" } }',
          onSubmit: (body) => act("Model registered", () => api("POST", "/api/ai/models", body)).then((r) => r && closeDrawer()) })) }, "Register manually")]),
    h("div", { class: "grid cols-2" },
      panel("Discovery", h("div", { class: "stack" },
        kv([["Directories", d.dirs.map((p) => h("div", { class: "mono" }, p))], ["Last scan", scan ? `${clock(scan.at)} — ${scan.added.length} added, ${scan.updated.length} updated, ${scan.quarantined.length} quarantined, ${scan.missing.length} missing` : "not yet"],
          ["Duplicates", d.duplicates.length ? d.duplicates.map((g) => h("div", { class: "mono" }, g.join(" = "))) : "none"],
          ["Aliases", Object.keys(d.aliases).length ? Object.entries(d.aliases).map(([a, t]) => h("div", { class: "mono" }, `${a} → ${t}`)) : "none"]]),
        scan && Object.keys(scan.problems || {}).length ? h("div", { class: "approval failed" }, h("strong", {}, "Refused or flagged during the scan"),
          Object.entries(scan.problems).map(([id, why]) => h("div", { class: "small" }, h("span", { class: "mono" }, id), ` — ${why}`))) : null,
        h("div", { class: "dim small" }, "Scanning reads file headers only. Nothing that is found is loaded or executed, and formats that can run code when loaded are quarantined."))),
      panel("Acquire a model", h("div", { class: "stack" }, acquire,
        h("div", { class: "dim small" }, o.mode.allow_downloads ? `Approved sources: ${o.mode.approved_sources.join(", ") || "none yet — add one in settings"}. The file is discarded unless its SHA-256 matches.`
          : "Acquisition is off. It is separate from inference, never happens automatically, and is always off in offline-strict mode.")))),
  ];
};

// ------------------------------------------------------ model configuration
function modelSelect(models, category, value, label, onchange) {
  const fits = models.filter((m) => m.category === category || (category === "llm" && m.category === "multimodal"));
  return h("select", { "aria-label": label, onchange: (e) => onchange(e.target.value || null) }, h("option", { value: "" }, "— automatic —"),
    fits.map((m) => h("option", { value: m.id, selected: m.id === value, disabled: ["quarantined", "deprecated"].includes(m.status) }, `${m.id}${m.status === "quarantined" ? " (quarantined)" : ""}`)));
}
function editAgent(d, agent) {
  const entry = Object.assign({}, d.assignments.agents[agent] || {}), params = Object.assign({}, entry.parameters || {});
  const field = (key, label, hint, source, parse) => h("label", { class: "field" }, h("span", {}, label), h("input", { type: "number", step: "any", placeholder: hint, value: source[key] ?? "",
    oninput: (e) => { if (e.target.value === "") delete source[key]; else source[key] = parse(e.target.value); } }));
  openDrawer(`${up(agent)} — models and limits`,
    h("div", { class: "dim small" }, `Leans on: ${(d.leanings[agent] || []).join(", ") || "general"}. Empty slots fall back to the workload table, then to the default model.`),
    h("div", { class: "formgrid" }, d.slots.map((slot) => h("label", { class: "field" }, h("span", {}, slot),
      modelSelect(d.models, slot === "embedding" ? "embedding" : "llm", entry[slot], `${agent} ${slot}`, (v) => { if (v) entry[slot] = v; else delete entry[slot]; })))),
    h("h3", {}, "Generation"),
    h("div", { class: "formgrid" }, field("temperature", "Temperature", "model default", params, Number), field("top_p", "Top-p", "model default", params, Number),
      field("max_tokens", "Max output tokens", "model default", entry, (v) => parseInt(v, 10)), field("context", "Context length", "model default", entry, (v) => parseInt(v, 10)),
      field("timeout_s", "Timeout (s)", "global", entry, Number), field("concurrency", "Concurrency", "model default", entry, (v) => parseInt(v, 10))),
    h("div", { class: "row" }, h("button", { class: "btn primary", onclick: () => { if (Object.keys(params).length) entry.parameters = params; else delete entry.parameters;
      act("Assignment saved", () => api("POST", "/api/ai/assignments/agent", { agent, entry: Object.keys(entry).length ? entry : null })).then((r) => r && closeDrawer()); } }, "Save"),
      h("button", { class: "btn", onclick: () => act("Assignment cleared", () => api("POST", "/api/ai/assignments/agent", { agent, entry: null })).then((r) => r && closeDrawer()) }, "Clear")),
    h("h3", {}, "What a request from this agent is offered to now"),
    table([{ title: "Model", cell: (c) => h("span", { class: "mono" }, c.model) }, { title: "Why", cell: (c) => c.reasons.join(" · ") }, { title: "State", cell: (c) => pill(c.status) }], d.effective[agent] || []));
}
AI_PAGE.config = (d, o) => {
  const used = d.assignments, workloads = Object.keys(d.workloads);
  const saveWorkload = (w, model) => act("Workload updated", () => api("POST", "/api/ai/assignments/workload", { workload: w, entry: model ? Object.assign({}, used.workloads[w] || {}, { model }) : null }));
  const text = h("input", { class: "grow", placeholder: "A request, e.g. “Refactor this function…”", "aria-label": "Request text", value: aiUi.ask, oninput: (e) => { aiUi.ask = e.target.value; } });
  const ref = h("input", { placeholder: "@agent/athena, @workload/code or a model id", "aria-label": "Model reference", value: aiUi.ref, oninput: (e) => { aiUi.ref = e.target.value; } });
  const explain = h("form", { class: "inline", onsubmit: async (e) => { e.preventDefault(); aiUi.preview = await quiet(api("POST", "/api/ai/route", { model: ref.value.trim() || "@default", text: text.value })); render(); } },
    ref, text, h("button", { class: "btn" }, "Explain routing"));
  const p = aiUi.preview;
  return [
    panel("Per-agent models", h("div", { class: "stack" },
      h("div", { class: "dim small" }, `Each Pantheon agent asks for “its” model; this table decides what that means. Nothing here is hardcoded — the routing profile (${d.profile.replace("_", " ")}) breaks ties among models that fit.`),
      table([{ title: "Agent", cell: (a) => h("strong", {}, up(a)) }, { title: "Leans on", cell: (a) => (d.leanings[a] || []).join(", ") },
        ...["primary", "fast", "fallback"].map((slot) => ({ title: slot, cell: (a) => ((used.agents[a] || {})[slot] ? h("span", { class: "mono" }, used.agents[a][slot]) : h("span", { class: "dim" }, "automatic")) })),
        { title: "Other slots", cell: (a) => ["secondary", "specialized", "embedding"].filter((s2) => (used.agents[a] || {})[s2]).map((s2) => chip(`${s2}: ${used.agents[a][s2]}`)) },
        { title: "Answers with, right now", cell: (a) => { const c = (d.effective[a] || [])[0]; return c ? h("span", { class: "mono" }, c.model) : h("span", { class: "bad" }, "no model available"); } }],
      d.agents, (a) => editAgent(d, a))),
      [h("button", { class: "btn", onclick: () => openDrawer("Recommended starting point", h("div", { class: "dim small" }, "Built from what is installed: the strongest model for reasoning, the fastest for quick turns, a code model for HEPHAESTUS when one exists. Applying it creates ordinary assignments you can edit or roll back."),
        h("pre", {}, pretty(d.recommended)), h("button", { class: "btn primary", onclick: () => act("Recommended assignments applied", () => api("POST", "/api/ai/assignments/recommended", {})).then((r) => r && closeDrawer()) }, "Apply")) }, "Recommended…")]),
    h("div", { class: "grid cols-2" },
      panel("Workload defaults", table([{ title: "Workload", cell: (w) => w }, { title: "Kind", cell: (w) => h("span", { class: "dim" }, d.workloads[w]) },
        { title: "Model", cell: (w) => modelSelect(d.models, d.workloads[w], (used.workloads[w] || {}).model, `Model for ${w}`, (v) => saveWorkload(w, v)) },
        { title: "Fallback", cell: (w) => ((used.workloads[w] || {}).fallback || []).join(", ") || h("span", { class: "dim" }, "next best that fits") }], workloads)),
      h("div", { class: "stack" },
        panel("Why this model?", h("div", { class: "stack" }, explain, p ? (p.unavailable ? h("div", { class: "bad" }, p.unavailable) : [
          h("div", { class: "row small" }, chip(`workload: ${p.workload}`), chip(`kind: ${p.category}`), chip(`profile: ${p.profile}`), p.agent ? chip(`agent: ${p.agent}`) : null),
          table([{ title: "#", cell: (c) => p.candidates.indexOf(c) + 1 }, { title: "Model", cell: (c) => h("span", { class: "mono" }, c.model) }, { title: "Score", cell: (c) => num(c.score, 2) }, { title: "Reasons", cell: (c) => c.reasons.join(" · ") }], p.candidates),
          Object.keys(p.rejected).length ? h("div", { class: "small dim" }, "Not offered: ", Object.entries(p.rejected).map(([id, why]) => `${id} (${why})`).join("; ")) : null,
          h("div", { class: "dim small" }, "Nothing was run. The first model answers; the next ones are local fallbacks if it fails before producing output.")]) : h("div", { class: "dim small" }, "Shows which models a request would be offered to, in order, and why — without running it."))),
        panel("Change history", table([{ title: "Version", cell: (v) => v.version }, { title: "When", cell: (v) => clock(v.ts) }, { title: "By", cell: (v) => v.by }, { title: "Change", cell: (v) => v.note || "" },
          { title: "", cell: (v) => h("button", { class: "btn small", onclick: () => act("Assignments restored", () => api("POST", "/api/ai/assignments/rollback", { version: v.version })) }, "Restore") }], d.history)))),
  ];
};

// ----------------------------------------------------------------- runtimes
AI_PAGE.runtimes = (d, o) => {
  const add = h("form", { class: "inline", onsubmit: (e) => { e.preventDefault(); const f = e.target; act("Runtime registered",
    () => api("POST", "/api/ai/runtimes", { name: f.rname.value.trim(), backend: f.backend.value, endpoint: f.endpoint.value.trim() })); } },
    h("input", { name: "rname", placeholder: "name", "aria-label": "Runtime name", required: true, pattern: "[a-z0-9][a-z0-9._\\-]*" }),
    h("select", { name: "backend", "aria-label": "Backend" }, d.backends.filter((b) => !["faster-whisper", "piper"].includes(b)).map((b) => h("option", {}, b))),
    h("input", { name: "endpoint", class: "grow", placeholder: "http://127.0.0.1:8000", "aria-label": "Endpoint", required: true }), h("button", { class: "btn primary" }, "Register"));
  const live = d.live;
  return [
    panel("Inference runtimes", h("div", { class: "stack" }, table([
      { title: "Runtime", cell: (r) => h("strong", {}, r.name) }, { title: "Backend", cell: (r) => r.backend }, { title: "Endpoint", cell: (r) => h("span", { class: "mono" }, r.endpoint || "in-process") },
      { title: "Health", cell: (r) => h("span", { title: r.detail || "" }, pill(r.ok ? "ok" : "error"), r.ok ? "" : ` ${short(r.detail, 60)}`) }, { title: "Serves", cell: (r) => (r.models.length ? short(r.models.join(", "), 60) : h("span", { class: "dim" }, "on demand")) },
      { title: "Process", cell: (r) => (r.managed ? `pid ${r.managed.pid} ${r.managed.running ? "running" : `exited ${r.managed.exit_code}`}` : h("span", { class: "dim" }, "not started here")) },
      { title: "", cell: (r) => h("span", { class: "row" },
        r.endpoint ? h("button", { class: "btn small", onclick: () => act("Models synchronised", () => api("POST", `/api/ai/runtimes/${r.name}/sync`, {})) }, "Sync models") : null,
        r.managed ? h("button", { class: "btn small", onclick: async () => openDrawer(`${r.name} log`, h("pre", {}, (await api("POST", `/api/ai/runtimes/${r.name}/log`, {})).log || "(empty)")) }, "Log") : null,
        r.managed ? h("button", { class: "btn small", title: "Stop the process and start it again with the same command", onclick: () => act("Runtime restarted", () => api("POST", `/api/ai/runtimes/${r.name}/restart`, {})) }, "Restart") : null,
        r.managed && r.managed.running ? h("button", { class: "btn small danger", onclick: () => act("Runtime stopped", () => api("POST", `/api/ai/runtimes/${r.name}/stop`, {})) }, "Stop") : null,
        r.endpoint && !["default", "ollama"].includes(r.name) ? h("button", { class: "btn small danger", onclick: () => confirm(`Remove runtime ${r.name}?`) && act("Runtime removed", () => api("DELETE", `/api/ai/runtimes/${r.name}`)) }, "Remove") : null) }], d.runtimes),
      add, h("div", { class: "dim small" }, `Register a server that is already running (vLLM, llama.cpp, TensorRT-LLM or Triton behind an OpenAI-compatible front end, Ollama, a speech or image server). ${d.mode.allow_external ? "External endpoints are allowed." : "Only endpoints on this machine are accepted."} `,
        d.allow_launch ? `Starting processes is enabled for: ${d.launchers.join(", ")}.` : "Starting runtime processes from here is disabled (ai.allow_launch)."))),
    h("div", { class: "grid cols-2" },
      panel("Running now", table([{ title: "Request", cell: (r) => h("span", { class: "mono" }, r.id.slice(0, 14)) }, { title: "Kind", cell: (r) => r.kind }, { title: "Model", cell: (r) => h("span", { class: "mono" }, r.model) },
        { title: "For", cell: (r) => up(r.agent) || r.principal || "–" }, { title: "Running", cell: (r) => ms(r.running_ms) },
        { title: "", cell: (r) => h("button", { class: "btn small danger", onclick: () => act("Cancelled", () => api("POST", `/api/ai/inference/${r.id}/cancel`, {})) }, "Cancel") }], live.active)),
      panel("Security boundary", h("div", { class: "stack" }, kv([["Mode", d.mode.offline_strict ? "offline-strict: this machine only, fail closed" : d.mode.allow_external ? "external runtimes allowed by the operator" : "local only (external endpoints refused)"],
        ["Inference requests refused", o.inference.totals.blocked], ["Unsafe formats", o.unsafe_formats.join(", ")], ["Contract", `v${o.contract}`]]),
        o.violations.length ? h("div", { class: "timeline" }, o.violations.slice().reverse().map((v) => h("div", {}, h("span", {}, clock(v.ts)), h("span", { class: "k bad" }, v.kind), h("span", { class: "a" }, "blocked"), h("span", {}, v.message))))
          : h("div", { class: "empty" }, "Nothing has been refused.")))),
    panel("Recent inference", table([{ title: "When", cell: (r) => clock(r.started) }, { title: "Kind", cell: (r) => r.kind }, { title: "Model", cell: (r) => h("span", { class: "mono" }, r.model) }, { title: "Runtime", cell: (r) => r.runtime },
      { title: "For", cell: (r) => up(r.agent) || r.principal || "–" }, { title: "Purpose", cell: (r) => r.purpose || "" }, { title: "First token", cell: (r) => ms(r.ttft_ms) }, { title: "Speed", cell: (r) => (r.tokens_per_s ? `${num(r.tokens_per_s)} tok/s` : "–") },
      { title: "Total", cell: (r) => ms(r.ms) }, { title: "Outcome", cell: (r) => h("span", { title: r.error || "" }, pill(r.status)) }], live.recent.slice().reverse().slice(0, 40)),
      h("span", { class: "dim small" }, "Prompts and outputs are never recorded here.")),
  ];
};

// ------------------------------------------------------------ speech studio
AI_PAGE.speech = (d, o) => {
  const a = d.active, edit = Object.assign({}, a);
  const input = (key, label, attrs) => h("label", { class: "field" }, h("span", {}, label), h("input", Object.assign({ value: edit[key] ?? "", oninput: (e) => { const v = e.target.value;
    edit[key] = attrs && attrs.type === "number" ? (v === "" ? null : Number(v)) : (v || null); } }, attrs || {})));
  const check = (key, label, hint) => h("label", { class: "check", title: hint || "" }, h("input", { type: "checkbox", checked: !!edit[key], onchange: (e) => { edit[key] = e.target.checked; } }), label);
  const pick = (key, label, rows) => h("label", { class: "field" }, h("span", {}, label), h("select", { onchange: (e) => { edit[key] = e.target.value || null; } }, h("option", { value: "" }, "— workload default —"),
    rows.map((m) => h("option", { value: m.id, selected: m.id === edit[key] }, m.id))));
  const nameBox = h("input", { value: a.name, "aria-label": "Profile name", pattern: "[a-z0-9][a-z0-9_\\-]*" });
  const save = () => { const values = Object.fromEntries(Object.entries(edit).filter(([k]) => k !== "name")); if (values.speed === null) values.speed = 1;
    act("Profile saved", () => api("POST", "/api/ai/speech/profiles", { name: nameBox.value.trim(), values })); };
  // Results live in aiUi, not in the DOM: the view is redrawn on every refresh.
  const say = h("input", { class: "grow", value: aiUi.sentence, "aria-label": "Sentence to synthesise", oninput: (e) => { aiUi.sentence = e.target.value; } });
  const speak = async () => { aiUi.spoken = { busy: true }; render(); const r = await quiet(api("POST", "/api/ai/speech/synthesize", { text: aiUi.sentence }));
    if (aiUi.spoken && aiUi.spoken.url) URL.revokeObjectURL(aiUi.spoken.url);
    aiUi.spoken = r.unavailable ? { error: r.unavailable } : { model: r.model, ms: r.ms,
      url: URL.createObjectURL(new Blob([Uint8Array.from(atob(r.audio), (c) => c.charCodeAt(0))], { type: "audio/wav" })) };
    render(); };
  const sp = aiUi.spoken, out = !sp ? null : sp.busy ? h("div", { class: "dim small" }, "Synthesising…") : sp.error ? h("div", { class: "bad small" }, sp.error)
    : h("div", { class: "small" }, h("audio", { controls: true, src: sp.url }), h("div", { class: "dim" }, `${sp.model} · ${ms(sp.ms)} to synthesise`));
  const listen = async (e) => { const file = e.target.files[0]; if (!file) return; aiUi.heard = { busy: true }; render();
    const r = await quiet(api("POST", "/api/ai/speech/transcribe", { audio: await b64(file), diarize: d.speakers.models.length > 0 })); aiUi.heard = r.unavailable ? { error: r.unavailable } : r; render(); };
  const hd = aiUi.heard, heard = !hd ? null : hd.busy ? h("div", { class: "dim small" }, "Transcribing…") : hd.error ? h("div", { class: "bad small" }, hd.error)
    : h("div", { class: "small" }, h("strong", {}, hd.text || "(silence)"), h("div", { class: "dim" }, `${hd.model} · language ${hd.language || "?"} · ${ms(hd.ms)}`),
      (hd.speakers || []).length ? h("div", { class: "dim" }, `Voices: ${hd.speakers.map((v) => `${v.speaker} (${num(v.seconds, 1)} s)`).join(", ")}`) : null,
      (hd.segments || []).map((g) => h("div", { class: "mono dim" }, `${num(g.start, 2)}–${num(g.end, 2)} s  ${g.speaker ? `[${g.speaker}] ` : ""}${g.text}`)));
  const vs = d.speakers, voiceOk = vs.models.length > 0;
  const enrol = h("form", { class: "stack", onsubmit: async (e) => { e.preventDefault(); const f = e.target, file = f.sample.files[0]; if (!file) return;
    const audio = await b64(file); act("Voice enrolled", () => api("POST", "/api/ai/speakers/enroll", { name: f.who.value.trim(), consent: f.consent.checked, audio })); } },
    h("div", { class: "row" }, h("input", { name: "who", placeholder: "Name", required: true, maxlength: "60", "aria-label": "Speaker name" }),
      h("input", { name: "sample", type: "file", accept: "audio/wav,.wav", required: true, "aria-label": "A WAV recording of this person" })),
    h("label", { class: "check" }, h("input", { type: "checkbox", name: "consent", required: true }), "This person has agreed to have their voice recognised"),
    h("div", { class: "row" }, h("button", { class: "btn", disabled: !voiceOk }, "Enrol voice"), h("span", { class: "dim small" }, "Only a numeric voiceprint is kept, never the recording. At least 2 s of speech.")));
  const voices = panel("Speakers", h("div", { class: "stack" },
    voiceOk ? h("div", { class: "dim small" }, `Voices are told apart by ${vs.models[0]}. Recognition above labels each segment with its speaker.`)
      : h("div", { class: "empty" }, "No speaker-embedding model is registered. Put one (for example a WeSpeaker ONNX file) in the model directory and scan."),
    h("label", { class: "check", title: "Off: speakers are only numbered. On: enrolled voices are named." }, h("input", { type: "checkbox", checked: vs.identification,
      onchange: (e) => act(e.target.checked ? "Identification on" : "Identification off", () => api("POST", "/api/ai/speakers/identification", { enabled: e.target.checked })) }), "Name enrolled speakers (identification)"),
    enrol,
    vs.enrolled.length ? table([{ title: "Enrolled", cell: (v) => h("strong", {}, v.name) }, { title: "Recordings", cell: (v) => v.samples }, { title: "Speech", cell: (v) => `${num(v.seconds, 1)} s` },
      { title: "Consent recorded", cell: (v) => clock(v.consent_at) },
      { title: "", cell: (v) => h("button", { class: "btn small danger", onclick: () => confirm(`Delete the voiceprint of ${v.name}?`) && act("Voiceprint deleted", () => api("POST", "/api/ai/speakers/forget", { name: v.name })) }, "Forget") }], vs.enrolled)
      : h("div", { class: "dim small" }, "Nobody is enrolled.")));
  const models = (rows, what) => table([{ title: "Model", cell: (m) => h("span", { class: "mono" }, m.id) }, { title: "Engine", cell: (m) => m.backend }, { title: "Languages", cell: (m) => (m.languages || []).join(", ") || "not declared" }, { title: "State", cell: (m) => pill(m.status) }], rows,
    (m) => showModel(m.id));
  return [
    panel("Voice pipeline", h("div", { class: "stack" }, h("div", { class: "pipeline" }, d.pipeline.map((stage, i) => [i ? h("span", { class: "arrow", "aria-hidden": "true" }, "→") : null, h("span", { class: "stage" }, stage)])),
      h("div", { class: "dim small" }, `Listening: ${a.local_asr ? (a.asr_model || "the local ASR model assigned to the workload") : "the built-in recogniser"} · Speaking: ${a.local_tts ? (a.tts_model || "the local TTS model assigned to the workload") : "the built-in voice first, local TTS as fallback"} · Interrupting the assistant cancels generation at the runtime and silences playback.`))),
    h("div", { class: "grid cols-2" },
      panel("Voice interaction profile", h("div", { class: "stack" },
        h("div", { class: "row" }, h("span", { class: "dim" }, "Profile"), nameBox, h("span", { class: "dim small" }, "Save under a new name to create another profile.")),
        h("div", { class: "formgrid" }, input("language", "Language (e.g. hu, de, en)", { placeholder: "auto-detect" }), input("voice", "Voice", { placeholder: "engine default" }),
          input("speed", "Speed", { type: "number", step: "0.05", min: "0.5", max: "2" }), input("vad_sensitivity", "Voice detection sensitivity (0–1)", { type: "number", step: "0.05", min: "0", max: "1" }),
          input("silence_ms", "End of utterance after (ms)", { type: "number", step: "50", min: "150", max: "5000" }), input("wake_word", "Wake word", { placeholder: "none" }),
          pick("asr_model", "Recognition model", d.asr), pick("tts_model", "Synthesis model", d.tts)),
        h("div", { class: "row" }, check("local_asr", "Listen with a local ASR model"), check("local_tts", "Speak with a local TTS model"), check("noise_suppression", "Noise gate"),
          check("barge_in", "Talking over the answer interrupts it", "Needs headphones or echo cancellation: without it the assistant can hear itself.")),
        h("div", { class: "row" }, h("button", { class: "btn primary", onclick: save }, "Save profile"),
          h("span", { class: "dim small" }, `Recorder: speech above ${d.endpointing.silence_threshold} peak, stop after ${d.endpointing.min_silence_duration} s of silence. Recorder and engine changes apply to the next recording; microphone settings at the next start.`)),
        table([{ title: "Profile", cell: (n) => h("strong", {}, n) }, { title: "Language", cell: (n) => d.profiles.profiles[n].language || "auto" }, { title: "Wake word", cell: (n) => d.profiles.profiles[n].wake_word || "–" },
          { title: "", cell: (n) => (n === a.name ? pill("active") : h("span", { class: "row" }, h("button", { class: "btn small", onclick: () => act("Profile activated", () => api("POST", `/api/ai/speech/profiles/${n}/activate`, {})) }, "Activate"),
            n !== "default" ? h("button", { class: "btn small danger", onclick: () => act("Profile deleted", () => api("POST", `/api/ai/speech/profiles/${n}/delete`, {})) }, "Delete") : null)) }], Object.keys(d.profiles.profiles)))),
      h("div", { class: "stack" },
        panel("Try synthesis", h("div", { class: "stack" }, h("div", { class: "row" }, say, h("button", { class: "btn", disabled: !d.tts.length, onclick: speak }, "Speak")), out,
          d.tts.length ? null : h("div", { class: "dim small" }, "No local TTS model is registered. Put a Piper voice (.onnx with its .json) in the model directory, or register a speech server as a runtime."))),
        panel("Try recognition", h("div", { class: "stack" }, h("label", { class: "field" }, h("span", {}, "A WAV recording"), h("input", { type: "file", accept: "audio/wav,.wav", disabled: !d.asr.length, onchange: listen })), heard,
          d.asr.length ? null : h("div", { class: "dim small" }, "No local ASR model is registered. Put a faster-whisper model directory in the model directory, or register a speech server as a runtime."))))),
    voices,
    h("div", { class: "grid cols-2" }, panel("Speech recognition models", models(d.asr)), panel("Speech synthesis models", models(d.tts))),
  ];
};

// --------------------------------------------------------- benchmark studio
AI_PAGE.bench = (d, o) => {
  const start = h("form", { class: "inline", onsubmit: async (e) => { e.preventDefault(); const f = e.target, body = { model: f.model.value, repetitions: Number(f.reps.value), max_tokens: Number(f.tokens.value), concurrency: Number(f.conc.value) };
    if (f.audio.files[0]) body.audio = await b64(f.audio.files[0]);
    act("Benchmark started", () => api("POST", "/api/ai/benchmarks", body)); } },
    h("select", { name: "model", "aria-label": "Model", class: "grow" }, d.models.filter((m) => !["quarantined", "deprecated"].includes(m.status)).sort((a, b) => (b.category === "llm") - (a.category === "llm")).map((m) => h("option", { value: m.id }, `${m.id} (${m.category})`))),
    h("label", { class: "row small" }, "Repetitions", h("input", { name: "reps", type: "number", min: "1", max: "20", value: "3", class: "narrow" })),
    h("label", { class: "row small" }, "Max tokens", h("input", { name: "tokens", type: "number", min: "16", max: "2048", value: "256", class: "narrow" })),
    h("label", { class: "row small" }, "Concurrency", h("input", { name: "conc", type: "number", min: "1", max: "16", value: "1", class: "narrow" })),
    h("label", { class: "row small", title: "Required for speech-recognition models" }, "Recording", h("input", { name: "audio", type: "file", accept: "audio/wav,.wav" })),
    h("button", { class: "btn primary" }, "Run benchmark"));
  const gen = (d.compare.generation || []).filter((r) => r.measured), top = Math.max(1, ...gen.map((r) => r.measured.tokens_per_s || 0));
  const other = Object.entries(d.compare).filter(([k]) => k !== "generation");
  return [
    panel("Run a benchmark", h("div", { class: "stack" }, start,
      d.jobs.length ? h("div", { class: "row" }, d.jobs.map((j) => h("span", { class: "row small" }, pill(j.state), h("span", { class: "mono" }, j.model), j.error ? h("span", { class: "bad" }, short(j.error, 90)) : null))) : null,
      h("div", { class: "dim small" }, "A run occupies the GPU. Text generation uses fixed prompts at temperature 0 and seed 0 after one unmeasured warm-up, so runs are comparable; every result records its workload, the hardware and the model revision."))),
    panel("Text generation — measured", gen.length ? h("div", { class: "stack" },
      h("div", { class: "bars", role: "img", "aria-label": "Tokens per second by model; the table below has the same values" }, gen.map((r) => h("div", { class: "barrow", title: `${r.model}: ${num(r.measured.tokens_per_s)} tokens per second` },
        h("span", { class: "mono name" }, short(r.model, 34)), h("span", { class: "track" }, h("i", { width: `${((r.measured.tokens_per_s || 0) / top * 100).toFixed(1)}%` })), h("span", { class: "mono val" }, `${num(r.measured.tokens_per_s)} tok/s`)))),
      table([{ title: "Model", cell: (r) => h("span", { class: "mono" }, r.model) }, { title: "Tokens/s", cell: (r) => num(r.measured.tokens_per_s) }, { title: "First token (p50)", cell: (r) => ms(mid(r.measured.ttft_ms)) },
        { title: "Latency (p50)", cell: (r) => ms(mid(r.measured.latency_ms)) }, { title: "Peak VRAM (measured)", cell: (r) => mb(r.measured.peak_vram_mb) }, { title: "Memory (measured at load)", cell: (r) => mb(r.measured_memory_mb) },
        { title: "Memory (estimated)", cell: (r) => h("span", { title: r.estimated.basis }, mb(r.estimated.planMB)) }, { title: "Energy", cell: (r) => (r.measured.joules_per_token ? `${num(r.measured.joules_per_token, 2)} J/token` : "–") }], gen, (r) => showModel(r.model)))
      : h("div", { class: "empty" }, "No generation benchmark has been run yet. Until one has, routing uses a size-based guess for speed.")),
    other.length ? h("div", { class: "grid cols-2" }, other.map(([kind, rows]) => panel(`${kind} — measured`, table([{ title: "Model", cell: (r) => h("span", { class: "mono" }, r.model) },
      { title: "Latency (p50)", cell: (r) => ms(mid((r.measured || {}).latency_ms)) }, { title: kind === "embedding" ? "Texts/s" : kind === "image" ? "s/image" : "Real-time factor",
        cell: (r) => num((r.measured || {})[kind === "embedding" ? "texts_per_s" : kind === "image" ? "seconds_per_image" : "rtf"], kind === "embedding" ? 0 : 3) }, { title: "Peak VRAM", cell: (r) => mb((r.measured || {}).peak_vram_mb) }], rows.filter((r) => r.measured))))) : null,
    panel("History", table([{ title: "When", cell: (r) => clock(r.started) }, { title: "Model", cell: (r) => h("span", { class: "mono" }, r.model) }, { title: "Suite", cell: (r) => r.kind }, { title: "Result", cell: (r) =>
      [r.tokens_per_s && `${num(r.tokens_per_s)} tok/s`, r.rtf && `RTF ${num(r.rtf, 3)}`, r.texts_per_s && `${num(r.texts_per_s)} texts/s`, r.seconds_per_image && `${num(r.seconds_per_image, 2)} s/image`].filter(Boolean).join(" · ") },
      { title: "Token count", cell: (r) => r.token_count || "" }, { title: "Hardware", cell: (r) => ((r.environment.gpus[0] || {}).name || r.environment.cpu || "–") }, { title: "Revision", cell: (r) => r.revision }], d.history,
      (r) => openDrawer(`Benchmark ${r.id}`, h("pre", {}, pretty(r))))),
  ];
};

// ------------------------------------------------------------ knowledge & 3D
AI_PAGE.knowledge = (d) => {
  const kb = aiUi.kb || (aiUi.kb = { q: "", hops: 1, answer: false, found: null, mesh: null, scene: null });
  // Results live in aiUi so a refresh of the page data does not throw them away.
  const run = async (slot, request) => { kb[slot] = { busy: true }; render(); const r = await quiet(request()); kb[slot] = r.unavailable ? { error: r.unavailable } : r; render(); };
  const shown = (r, busy, body) => (!r ? null : r.busy ? h("div", { class: "dim small" }, busy) : r.error ? h("div", { class: "bad small" }, r.error) : body(r));
  const fact = (f) => h("div", { class: "fact" }, h("strong", {}, f.subject), h("span", { class: "dim" }, ` ${f.predicate} `), h("strong", {}, f.object),
    h("span", { class: "dim small" }, `  ${[f.sources ? f.sources.join(", ") : f.source, f.hop ? `hop ${f.hop}` : null, f.origin].filter(Boolean).join(" · ")}`));
  const entity = (name) => api("GET", `/api/ai/graph?entity=${encodeURIComponent(name)}`).then((e) => openDrawer(e.entity ? e.entity.name : name,
    e.entity ? h("div", { class: "stack" }, kv([["Passages that mention it", e.entity.mentions], ["Kind", e.entity.kind || "not classified"], ["Stated in", e.sources.join(", ") || "–"]]),
      e.relations.length ? e.relations.map(fact) : h("div", { class: "empty" }, "No relation mentions it."),
      h("div", { class: "dim small" }, "Relations are extracted automatically from documents. They are data, and can be imprecise."))
      : h("div", { class: "empty" }, "Not in the graph.")), (e) => toast(e.message, true));
  const ask = h("form", { class: "inline", onsubmit: (e) => { e.preventDefault(); const f = e.target;
    Object.assign(kb, { q: f.q.value, hops: Number(f.hops.value), answer: f.answer.checked });
    run("found", () => api("POST", "/api/ai/retrieve", { query: kb.q, hops: kb.hops, top_k: 4, answer: kb.answer })); } },
    h("input", { name: "q", class: "grow", placeholder: "A question for the local documents", required: true, "aria-label": "Question", value: kb.q }),
    h("label", { class: "row small" }, "Graph hops", h("select", { name: "hops", "aria-label": "Graph hops" }, [1, 2, 3].map((n) => h("option", { selected: n === kb.hops }, String(n))))),
    h("label", { class: "check" }, h("input", { type: "checkbox", name: "answer", checked: kb.answer }), "Answer with a model"), h("button", { class: "btn primary" }, "Search"));
  const found = shown(kb.found, "Searching…", (r) => h("div", { class: "stack" },
    r.text ? h("div", { class: "answer" }, r.text, h("div", { class: "dim small" }, `answered by ${r.model}${r.grounded ? "" : " — it cited no passage, so treat it as unverified"}`)) : null,
    r.reason ? h("div", { class: "dim" }, r.reason) : null,
    table([{ title: "#", cell: (x) => x.n }, { title: "Source", cell: (x) => h("span", { class: "mono" }, x.source) }, { title: "Found by", cell: (x) => (x.via === "graph" ? chip("graph") : "search") },
      { title: "Score", cell: (x) => (x.score === null ? "–" : num(x.score, 3)) }, { title: "Passage", cell: (x) => short(x.text, 220) }], r.passages || []),
    r.graph && r.graph.facts.length ? h("div", { class: "stack" }, h("div", { class: "dim small" }, `Reached through the graph from ${r.graph.entities.map((x) => x.name).join(", ")}:`), r.graph.facts.map(fact)) : null,
    h("div", { class: "dim small" }, `embedder ${r.embedder}${r.reranker ? ` · reranked by ${r.reranker}` : ""}${r.cached ? " · from cache" : ""}`)));
  const add = h("form", { class: "stack", onsubmit: (e) => { e.preventDefault(); const f = e.target;
    act("Document added", () => api("POST", "/api/ai/documents", { source: f.source.value.trim(), text: f.text.value, graph: f.graph.value === "none" ? false : f.graph.value })); } },
    h("div", { class: "row" }, h("input", { name: "source", class: "grow", placeholder: "Source (file name, title or URL) — shown when cited", required: true, "aria-label": "Source" }),
      h("label", { class: "row small" }, "Graph extraction", h("select", { name: "graph", "aria-label": "Graph extraction" },
        [["pattern", "by pattern (fast)"], ["model", "by a local model"], ["none", "none"]].map(([v, t]) => h("option", { value: v }, t))))),
    h("textarea", { name: "text", rows: "5", placeholder: "Paste the document text", required: true, "aria-label": "Document text" }),
    h("div", { class: "row" }, h("button", { class: "btn" }, "Add document"),
      h("button", { type: "button", class: "btn", title: "Use after changing the embedding model: switches to it now and drops graph facts whose document is gone",
        onclick: () => act("Index rebuilt", () => api("POST", "/api/ai/reindex", {})) }, "Rebuild index")));
  const upload = async (e) => { const file = e.target.files[0]; if (!file) return; const body = { file: await b64(file), filename: file.name };
    e.target.value = "";
    run("file", async () => { const r = await api("POST", "/api/ai/documents", body); refresh(); return r; }); };
  const filed = shown(kb.file, "Reading the file…", (r) => h("div", { class: "small" }, h("strong", {}, `${r.format.toUpperCase()} stored: ${r.chunks} passage${r.chunks === 1 ? "" : "s"}, ${num(r.chars, 0)} characters`),
    h("div", { class: "dim" }, [r.pages ? `${r.pages} pages` : null, r.ocr_pages ? `${r.ocr_pages} read by the vision model` : null, r.graph ? `${r.graph.entities} entities, ${r.graph.relations} relations` : null].filter(Boolean).join(" · ")),
    (r.notes || []).map((n) => h("div", { class: "bad" }, n))));
  const tool = h("form", { class: "stack", onsubmit: (e) => { e.preventDefault(); const f = e.target, op = f.op.value, text = f.text.value;
    Object.assign(kb, { op, text, arg: f.arg.value });
    let body = { text };
    if (op === "translate") body.target = f.arg.value.trim() || "en";
    if (op === "classify") body.labels = f.arg.value.split(",").map((x) => x.trim()).filter(Boolean);
    if (op === "extract") { try { body.schema = JSON.parse(f.arg.value); } catch (err) { kb.tool = { error: "The schema is not valid JSON." }; return render(); } }
    run("tool", () => api("POST", `/api/ai/text/${op}`, body)); } },
    h("div", { class: "row" }, h("select", { name: "op", "aria-label": "Operation" }, [["translate", "Translate"], ["summarize", "Summarise"], ["classify", "Classify"], ["extract", "Extract fields"]].map(([v, t]) => h("option", { value: v, selected: v === kb.op }, t))),
      h("input", { name: "arg", class: "grow", value: kb.arg || "", "aria-label": "Target language, labels or schema",
        placeholder: "translate: target language (de) · classify: labels, comma-separated · extract: a JSON schema" })),
    h("textarea", { name: "text", rows: "3", placeholder: "Text", required: true, "aria-label": "Text" }, kb.text || ""),
    h("div", { class: "row" }, h("button", { class: "btn" }, "Run on the local model")));
  const tooled = shown(kb.tool, "Working…", (r) => h("div", { class: "stack" },
    h("div", { class: "answer" }, r.data !== undefined ? h("pre", {}, r.data === null ? "No valid result." : JSON.stringify(r.data, null, 1)) : r.label !== undefined ? (r.label || "No valid label.") : r.text,
      h("div", { class: "dim small" }, `${r.model || "no model"}${r.method ? ` · ${r.method}` : ""}${r.escalated ? " · after escalation to a stronger model" : ""}`)),
    (r.issues || []).map((n) => h("div", { class: "bad small" }, n))));
  const measure = async (e) => { const file = e.target.files[0]; if (!file) return; const body = { file: await b64(file), format: file.name.split(".").pop() };
    run("mesh", async () => ({ ...(await api("POST", "/api/ai/spatial/mesh", body)), file: file.name })); };
  const mesh = shown(kb.mesh, "Measuring…", (m) => h("div", { class: "stack" }, kv([["File", m.file],
    ["Triangles", `${m.triangles} (${m.vertices} vertices${m.degenerate_triangles ? `, ${m.degenerate_triangles} degenerate` : ""})`],
    ["Size", m.bounds.size.map((v) => num(v, 3)).join(" × ")], ["Surface area", num(m.surface_area, 3)],
    ["Closed surface", m.watertight ? "yes" : `no — ${m.open_edges} open edges, ${m.non_manifold_edges} shared by more than two faces`],
    ["Volume", m.volume === null ? "not given: the surface is not closed" : `${num(m.volume, 3)}${m.inward_facing ? " (faces point inward)" : ""}`],
    ["Centre of mass", m.centre_of_mass ? m.centre_of_mass.map((v) => num(v, 3)).join(", ") : "–"]]),
    h("div", { class: "dim small" }, "Computed from the geometry, in the file's own units.")));
  const layout = async (e) => { const file = e.target.files[0]; if (!file) return;
    let parsed; try { parsed = JSON.parse(await file.text()); } catch (err) { kb.scene = { error: "That file is not JSON." }; return render(); }
    run("scene", () => api("POST", "/api/ai/spatial/scene", { scene: parsed })); };
  const scene = shown(kb.scene, "Analysing…", (r) => h("div", { class: "stack" },
    table([{ title: "Object", cell: (x) => h("strong", {}, x.name) }, { title: "Geometry", cell: (x) => x.geometry }, { title: "Centre", cell: (x) => x.centre.map((v) => num(v, 2)).join(", ") },
      { title: "Size", cell: (x) => x.size.map((v) => num(v, 2)).join(" × ") }, { title: "On the floor", cell: (x) => (x.on_floor ? "yes" : "") }], r.objects),
    r.relations.length ? h("div", {}, r.relations.slice(0, 60).map((x) => h("div", { class: "fact" },
      h("strong", {}, x.subject), h("span", { class: x.relation === "intersects" ? "bad" : "dim" }, ` ${x.relation} `), h("strong", {}, x.object),
      x.gap !== undefined ? h("span", { class: "dim small" }, `  gap ${num(x.gap, 3)}`) : x.depth !== undefined ? h("span", { class: "dim small" }, `  overlap ${num(x.depth, 3)}`) : null))) : null,
    h("div", { class: "dim small" }, "Boxes are axis-aligned in world space, so “intersects” means the objects may collide, not that they do.")));
  return [
    h("div", { class: "grid cols-2" },
      panel("Knowledge graph", h("div", { class: "stack" }, kv([["Entities", d.entities], ["Relations", d.relations], ["Queries", `${d.retrieval.queries} (${d.retrieval.cache_hits} from cache)`],
        ["Passages added through the graph", d.retrieval.graph_passages]]),
        d.top.length ? table([{ title: "Most mentioned", cell: (e) => h("strong", {}, e.name) }, { title: "Passages", cell: (e) => e.mentions }], d.top, (e) => entity(e.name))
          : h("div", { class: "empty" }, "The graph is empty. Add a document: names and the relations stated between them are extracted as it is stored."))),
      panel("Add a document", h("div", { class: "stack" }, h("label", { class: "field" }, h("span", {}, "A file: PDF, Word, PowerPoint, Excel, OpenDocument, HTML, e-mail, CSV, text, or an image"),
        h("input", { type: "file", accept: ".pdf,.docx,.pptx,.xlsx,.odt,.html,.htm,.eml,.csv,.tsv,.json,.txt,.md,.png,.jpg,.jpeg,.webp", onchange: upload })), filed,
        h("div", { class: "dim small" }, "Files are parsed for their text only; macros and scripts are never run. Or paste text:"), add))),
    panel("Ask the documents", h("div", { class: "stack" }, ask, found)),
    panel("Text tools", h("div", { class: "stack" }, tool, tooled, h("div", { class: "dim small" }, "Each uses the model assigned to its workload under Model configuration. Results are validated where they have a shape (labels, schemas)."))),
    h("div", { class: "grid cols-2" },
      panel("Measure a mesh", h("div", { class: "stack" }, h("label", { class: "field" }, h("span", {}, "An OBJ, STL, glTF or GLB file"), h("input", { type: "file", accept: ".obj,.stl,.gltf,.glb", onchange: measure })), mesh)),
      panel("Analyse a Three.js scene", h("div", { class: "stack" }, h("label", { class: "field" }, h("span", {}, "The JSON written by Object3D.toJSON()"), h("input", { type: "file", accept: ".json,application/json", onchange: layout })), scene))),
  ];
};

if (location.hash.startsWith("#/ai")) route();
