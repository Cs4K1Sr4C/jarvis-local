/* JARVIS operations dashboard.
 *
 * No framework and no build step: the page is served straight from the Python
 * package. Everything shown comes from the control API; the event stream only
 * tells the page *when* to re-read, so what is on screen is the server's
 * state, never a local guess. All dynamic text is set through textContent.
 */
"use strict";

// ---------------------------------------------------------------- utilities
const $ = (sel, root = document) => root.querySelector(sel);

function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") el.className = value;
    else if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else if (key === "width") el.style.width = value;
    else if (key === "left") el.style.left = value;
    else if (value === true) el.setAttribute(key, "");
    else el.setAttribute(key, value);
  }
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    el.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return el;
}

const pill = (state) => h("span", { class: `pill ${String(state).replace(/[^a-z_]/gi, "")}` }, state);
const chip = (text) => h("span", { class: "chip" }, text);
const ms = (v) => (v === null || v === undefined ? "–" : v >= 1000 ? `${(v / 1000).toFixed(1)} s` : `${Math.round(v)} ms`);
const clock = (ts) => (ts ? new Date(ts * 1000).toLocaleTimeString([], { hour12: false }) : "–");
const short = (text, n = 90) => { const s = String(text ?? ""); return s.length > n ? s.slice(0, n - 1) + "…" : s; };
const pretty = (value) => JSON.stringify(value, null, 2);

function kv(pairs) {
  return h("dl", { class: "kv" }, pairs.filter(Boolean).map(([k, v]) => [h("dt", {}, k), h("dd", {}, v ?? "–")]));
}
function panel(title, body, actions) {
  return h("section", { class: "panel" }, h("header", {}, h("h2", {}, title), actions ? h("div", { class: "row" }, actions) : null), body);
}
function table(columns, rows, onClick) {
  if (!rows.length) return h("div", { class: "empty" }, "Nothing here yet.");
  return h("div", { class: "scroll" }, h("table", {},
    h("thead", {}, h("tr", {}, columns.map((c) => h("th", {}, c.title)))),
    h("tbody", {}, rows.map((row) => h("tr", onClick ? { class: "click", tabindex: "0", onclick: () => onClick(row),
      onkeydown: (e) => { if (e.key === "Enter") onClick(row); } } : {},
      columns.map((c) => h("td", { class: c.clip ? "clip" : null }, c.cell(row))))))));
}
function toast(message, bad) {
  const el = h("div", { class: `toast${bad ? " bad" : ""}` }, message);
  $("#toasts").append(el);
  setTimeout(() => el.remove(), bad ? 7000 : 3500);
}
function parseJSON(text, what) {
  try { return text.trim() ? JSON.parse(text) : {}; } catch (e) { throw new Error(`${what} is not valid JSON: ${e.message}`); }
}

// ---------------------------------------------------------------------- API
const token = (() => {
  const match = location.hash.match(/token=([\w-]+)/);
  if (match) {
    sessionStorage.setItem("jarvis-ops-token", match[1]);
    history.replaceState(null, "", location.pathname + "#/overview");  // drop the token from the address bar
  }
  return sessionStorage.getItem("jarvis-ops-token") || "";
})();

async function api(method, path, body) {
  const response = await fetch(path, {
    method, headers: Object.assign({ Authorization: `Bearer ${token}` }, body ? { "Content-Type": "application/json" } : {}),
    body: body ? JSON.stringify(body) : undefined,
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error((payload.error && payload.error.message) || `request failed (${response.status})`);
  return payload;
}
/** Run an operator action, report the outcome, then re-read the server's state. */
async function act(label, fn) {
  try { const out = await fn(); toast(label); await refresh(true); return out; }
  catch (e) { toast(`${label} failed: ${e.message}`, true); return null; }
}
const control = (action, level, id, params) =>
  api("POST", "/api/control", { action, target: { level, id }, params: params || {} });

// -------------------------------------------------------------------- state
const store = { state: null, feed: [], view: "overview", data: {}, chat: [], connected: false };
const VIEWS = [
  ["overview", "Overview"], ["agents", "Agents"], ["tasks", "Tasks"], ["tools", "Tools"], ["forge", "Forge"],
  ["mcp", "MCP"], ["workflows", "Workflows"], ["memory", "Memory"], ["speech", "Speech"], ["traces", "Traces"],
  ["approvals", "Approvals"],
];
const LOADERS = {
  agents: async () => ({ templates: (await api("GET", "/api/templates")).templates }),
  tasks: async () => api("GET", "/api/tasks?limit=100"),
  tools: async () => ({ ...(await api("GET", "/api/tools")), ...(await api("GET", "/api/invocations?limit=60")) }),
  forge: async () => api("GET", "/api/forge"),
  mcp: async () => api("GET", "/api/mcp"),
  workflows: async () => api("GET", "/api/workflows"),
  memory: async () => api("GET", "/api/memory").catch((e) => ({ unavailable: e.message })),
  speech: async () => api("GET", "/api/speech"),
  traces: async () => api("GET", "/api/traces?limit=60"),
  approvals: async () => api("GET", "/api/approvals"),
  overview: async () => api("GET", "/api/invocations?limit=24"),
};

let refreshTimer = null, refreshing = false, again = false;
function scheduleRefresh() { if (!refreshTimer) refreshTimer = setTimeout(() => { refreshTimer = null; refresh(); }, 180); }
async function refresh(force) {
  if (refreshing) { again = true; return; }
  refreshing = true;
  try {
    store.state = await api("GET", "/api/state");
    store.data = await (LOADERS[store.view] || (async () => ({})))();
    if (force || !document.activeElement || !["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) render();
    else renderChrome();  // do not rebuild a form someone is typing in
  } catch (e) {
    if (!token) $("#view").replaceChildren(h("div", { class: "panel" }, "Open the dashboard through the link JARVIS printed at start-up (it carries the access token)."));
  } finally {
    refreshing = false;
    if (again) { again = false; scheduleRefresh(); }
  }
}

// ------------------------------------------------------------- event stream
async function stream() {
  for (;;) {
    try {
      const response = await fetch("/api/stream", { headers: { Authorization: `Bearer ${token}` } });
      if (!response.ok) throw new Error(String(response.status));
      setConnected(true);
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let cut;
        while ((cut = buffer.indexOf("\n\n")) >= 0) {
          const frame = buffer.slice(0, cut); buffer = buffer.slice(cut + 2);
          const line = frame.split("\n").find((l) => l.startsWith("data: "));
          if (line) onEvent(JSON.parse(line.slice(6)));
        }
      }
    } catch (e) { /* fall through to reconnect */ }
    setConnected(false);
    await new Promise((r) => setTimeout(r, 2000));
  }
}
function setConnected(on) {
  store.connected = on;
  const el = $("#conn");
  el.className = `pill ${on ? "on" : "off"}`;
  el.textContent = on ? "live" : "offline";
  if (on) refresh(true);
}
const QUIET = /^(span\.|llm\.|batch\.|tool\.start|task\.(status|text|tool_calls|tool_result|plan|verification|state)|speech\.(synth|chunk|emotion)|memory\.(retrieve|write)|turn\.|nudge)/;
function onEvent(event) {
  if (!QUIET.test(event.type)) {
    store.feed.unshift(event);
    store.feed.length = Math.min(store.feed.length, 250);
    const feed = $("#feed");
    if (feed) { feed.prepend(feedItem(event, true)); while (feed.children.length > 120) feed.lastChild.remove(); }
  }
  if (event.type === "approval.requested") toast(`Approval needed: ${short(event.data.summary, 80)}`);
  if (!/^(span\.start|llm\.|speech\.chunk$)/.test(event.type)) scheduleRefresh();
}
function describe(event) {
  const d = event.data || {};
  if (d.tool) return `${d.tool}${d.status ? " → " + d.status : ""}${d.duration_ms ? " · " + ms(d.duration_ms) : ""}`;
  if (event.type === "agent.state") return `${d.name}: ${d.from} → ${d.to}`;
  if (event.type === "agent.delegated") return `${d.from_name} → ${d.to_name}: ${short(d.goal, 70)}`;
  if (event.type === "agent.message") return `${d.from_name} → ${d.to_name}: ${short(d.content, 70)}`;
  if (event.type.startsWith("task.")) return `${d.agent_name || ""} ${d.status || ""} ${short(d.goal || (d.summary && d.summary.text) || "", 70)}`;
  if (event.type.startsWith("workflow.")) return `${d.workflow || d.name || ""} ${d.step || ""} ${d.status || ""}`;
  if (event.type === "control.action") return `${d.by} ${d.action} ${d.level} ${d.id || ""}`;
  return short(d.summary || d.name || d.input || d.reason || d.goal || JSON.stringify(d), 110);
}
function feedItem(event, fresh) {
  const tone = /fail|error|denied|threat|blocked/.test(event.type + (event.data.status || "")) ? "bad"
    : /approval|suspend|degraded/.test(event.type) ? "warn" : /finished|completed|published|resolved/.test(event.type) ? "good" : "";
  return h("div", { class: `item${fresh ? " new" : ""}` }, h("span", { class: "t" }, clock(event.ts)),
    h("span", { class: `k ${tone}` }, event.type), h("span", { class: "d", title: describe(event) }, describe(event)));
}

// ------------------------------------------------------------------- chrome
function renderChrome() {
  const pending = store.state ? store.state.approvals.length : 0;
  $("#nav").replaceChildren(...VIEWS.map(([id, label]) => h("button", {
    "aria-current": store.view === id ? "page" : null, onclick: () => { location.hash = `#/${id}`; },
  }, label, id === "approvals" && pending ? h("span", { class: "count" }, pending) : null)));
  const banner = $("#banner");
  banner.hidden = !pending;
  if (pending) {
    const first = store.state.approvals[0];
    banner.replaceChildren(h("strong", {}, `${pending} action${pending > 1 ? "s" : ""} waiting for approval`),
      h("span", {}, short(first.summary, 120)), approvalButtons(first));
  }
}
function approvalButtons(request) {
  const answer = (approved, remember) => act(approved ? "Approved" : "Denied",
    () => api("POST", `/api/approvals/${request.id}`, { approved, remember }));
  return h("span", { class: "row" },
    h("button", { class: "btn primary small", onclick: () => answer(true, false) }, "Approve"),
    h("button", { class: "btn small", onclick: () => answer(true, true), title: "Approve this and identical requests for the rest of the session" }, "Always"),
    h("button", { class: "btn danger small", onclick: () => answer(false, false) }, "Deny"));
}
function render() {
  renderChrome();
  const view = (RENDER[store.view] || RENDER.overview)();
  $("#view").replaceChildren(...[].concat(view));
}
function openDrawer(title, ...content) {
  const drawer = $("#drawer");
  drawer.replaceChildren(h("div", { class: "row spread" }, h("h3", {}, title),
    h("button", { class: "btn small", onclick: closeDrawer, "aria-label": "Close details" }, "Close")),
    ...content.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false));
  drawer.hidden = false;
}
function closeDrawer() { $("#drawer").hidden = true; }
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeDrawer(); });

// ------------------------------------------------------------ shared pieces
function controlButtons(level, id, status) {
  const allowed = (store.state.controls[level] || []);
  const running = ["running", "pending"].includes(status), parked = status === "suspended";
  const button = (action, label, enabled, cls) => allowed.includes(action) ? h("button", {
    class: `btn small ${cls || ""}`, disabled: !enabled,
    onclick: (e) => { e.stopPropagation(); act(`${label}: ${id || level}`, () => control(action, level, id)); },
  }, label) : null;
  return h("span", { class: "row" },
    button("suspend", "Suspend", running), button("resume", "Resume", parked),
    button("stop", "Stop", running || parked, "danger"),
    button("retry", "Retry", !running && !parked && status !== undefined && status !== "idle"));
}
function meshTree(nodes, tasksByAgent) {
  const item = (node) => {
    const task = tasksByAgent[node.id];
    return h("li", { class: node.state === "running" && node.parent_id ? "flow" : null },
      h("button", { class: `node ${node.state}`, onclick: () => showAgent(node.id) },
        pill(node.state), h("span", { class: "who" }, node.name), h("span", { class: "chip" }, node.template),
        h("span", { class: "what" }, task ? short(task.goal, 80) : node.description)),
      node.children && node.children.length ? h("ul", {}, node.children.map(item)) : null);
  };
  return h("ul", { class: "tree" }, nodes.map(item));
}
/** Recent tool calls on a shared time axis: overlapping bars are calls that really ran in parallel. */
function lanes(invocations) {
  const items = invocations.filter((i) => i.started).slice(-16);
  if (!items.length) return h("div", { class: "empty" }, "No tool calls yet.");
  const now = store.state.now;
  const start = Math.min(...items.map((i) => i.started));
  const end = Math.max(now - 0, ...items.map((i) => i.ended || (i.status === "running" ? now : i.started)));
  const span = Math.max(end - start, 0.05);
  // Older finished batches would squash the axis: keep the window to the last 60 s of activity.
  const from = Math.max(start, end - 60), width = Math.max(end - from, 0.05);
  return h("div", { class: "lanes" }, items.filter((i) => (i.ended || now) >= from).map((i) => {
    const s = Math.max(i.started, from), e = i.status === "running" ? now : (i.ended || i.started);
    return h("div", { class: "lane", title: `${i.principal} · ${i.status}` },
      h("span", { class: "name" }, i.tool),
      h("span", { class: "track" }, h("span", { class: `bar ${i.status}`, left: `${((s - from) / width) * 100}%`,
        width: `${Math.max(((e - s) / width) * 100, 0.6)}%` })),
      h("span", { class: "ms" }, i.status === "running" ? ms((now - i.started) * 1000) : ms(i.duration_ms)));
  }));
}
function waterfall(tree) {
  const flat = [];
  const walk = (node, depth) => { flat.push([node, depth]); (node.children || []).forEach((c) => walk(c, depth + 1)); };
  tree.forEach((n) => walk(n, 0));
  if (!flat.length) return h("div", { class: "empty" }, "No spans recorded.");
  const t0 = Math.min(...flat.map(([n]) => n.start)), t1 = Math.max(...flat.map(([n]) => n.end || n.start));
  const total = Math.max(t1 - t0, 0.001);
  return h("div", { class: "wf" }, flat.map(([n, depth]) => h("div", { class: `line kind-${n.kind} ${n.status === "error" ? "error" : ""}`, title: n.error || "" },
    h("span", { class: "label" }, "  ".repeat(depth) + n.name),
    h("span", { class: "track" }, h("span", { class: "bar", left: `${((n.start - t0) / total) * 100}%`,
      width: `${Math.max((((n.end || n.start) - n.start) / total) * 100, 0.5)}%` })),
    h("span", { class: "ms" }, ms(n.duration_ms)))));
}
function jsonForm({ label, placeholder, submit, onSubmit, value }) {
  const area = h("textarea", { placeholder: placeholder || "{ }", spellcheck: "false", "aria-label": label }, value || "");
  return h("form", { class: "stack", onsubmit: (e) => {
    e.preventDefault();
    try { onSubmit(parseJSON(area.value, label)); } catch (err) { toast(err.message, true); }
  } }, h("label", {}, label, area), h("div", {}, h("button", { class: "btn primary" }, submit)));
}

// ----------------------------------------------------------------- overview
const RENDER = {};
RENDER.overview = () => {
  const s = store.state, c = s.counts;
  const tasks = Object.fromEntries(s.active_tasks.map((t) => [t.agent_id, t]));
  const stat = (value, label, cls) => h("div", { class: `stat ${cls || ""}` }, h("b", {}, value), h("span", {}, label));
  const log = h("div", { class: "log" }, store.chat.map((m) => h("div", { class: `msg ${m.role}` }, m.text)));
  const input = h("input", { placeholder: "Ask JARVIS…", "aria-label": "Message", required: true });
  const chat = h("form", { class: "chat", onsubmit: async (e) => {
    e.preventDefault();
    const text = input.value.trim(); if (!text) return;
    store.chat.push({ role: "user", text }); input.value = ""; render();
    try { const out = await api("POST", "/api/chat", { text }); store.chat.push({ role: "jarvis", text: out.text || `(${out.stop_reason})` }); }
    catch (err) { store.chat.push({ role: "jarvis", text: `⚠ ${err.message}` }); }
    render();
  } }, log, h("div", { class: "row" }, input, h("button", { class: "btn primary" }, "Send")));
  return [
    h("div", { class: "stats" },
      stat(c.agents, `agents (max ${c.max_agents})`), stat(c.active_tasks, "active tasks", c.active_tasks ? "live" : ""),
      stat(c.running_invocations, `tools running (limit ${s.scheduler.max_concurrency})`, c.running_invocations ? "live" : ""),
      stat(s.scheduler.peak_parallel, "peak parallel tools"), stat(c.pending_approvals, "pending approvals", c.pending_approvals ? "alert" : ""),
      stat(c.tools, "tools"), stat(c.mcp_servers, "MCP servers"), stat(s.memory ? s.memory.total ?? s.memory.entries ?? "on" : "off", "memory entries")),
    h("div", { class: "grid cols-2" },
      panel("Agent mesh", meshTree(s.tree, tasks), h("button", { class: "btn small", onclick: () => { location.hash = "#/agents"; } }, "Manage")),
      panel("Live activity", h("div", { class: "feed", id: "feed" }, store.feed.slice(0, 120).map((e) => feedItem(e))))),
    h("div", { class: "grid cols-2" },
      panel("Tool execution (shared time axis)", lanes(store.data.invocations || [])),
      panel("Talk to the assistant", chat)),
  ];
};

// ------------------------------------------------------------------- agents
async function showAgent(id) {
  try {
    const d = await api("GET", `/api/agents/${id}`);
    const a = d.agent, grant = d.grant || {};
    const message = h("input", { placeholder: "Message for this agent", "aria-label": "Message" });
    const goal = h("input", { placeholder: "Task for this agent", "aria-label": "Task" });
    openDrawer(`${a.name} · ${a.template}`,
      h("div", { class: "row" }, pill(a.state), controlButtons("agent", a.id, a.state === "idle" ? "idle" : a.state),
        a.id !== "jarvis" ? h("button", { class: "btn small danger", onclick: () => act("Agent terminated",
          () => api("DELETE", `/api/agents/${a.id}`)).then(closeDrawer) }, "Terminate") : null),
      kv([["Id", h("code", {}, a.id)], ["Role", a.description], ["Model", a.model], ["Strategy", a.strategy],
        ["Parent", a.parent_id || "— (root)"], ["Group", a.group], ["Depth", a.depth],
        ["Budget", `${a.budget.max_iterations} turns · ${a.budget.max_tool_calls} tool calls · ${a.budget.token_budget} tokens · ${Math.round(a.budget.deadline_s)} s`],
        ["Usage", `${a.tasks_run} tasks · ${a.tokens_used} tokens · ${a.tool_calls} tool calls`],
        ["Memory scopes", h("span", { class: "chips" }, a.memory_scopes.map(chip))], a.last_error ? ["Last error", a.last_error] : null]),
      h("h2", {}, "Permissions (granted, never inherited)"),
      kv([["Tools", h("span", { class: "chips" }, (grant.tools || []).map(chip))],
        ["Capabilities", h("span", { class: "chips" }, (grant.capabilities || []).map(chip))], ["Granted by", grant.parent || "configuration"]]),
      d.current_task ? [h("h2", {}, "Current task"), kv([["Goal", d.current_task.goal], ["Status", pill(d.current_task.status)]])] : null,
      a.id !== "jarvis" ? h("form", { class: "inline", onsubmit: (e) => { e.preventDefault(); act("Task assigned",
        () => api("POST", `/api/agents/${a.id}/tasks`, { goal: goal.value })).then(() => showAgent(id)); } }, h("label", {}, "Assign a task", goal), h("button", { class: "btn primary" }, "Assign")) : null,
      h("form", { class: "inline", onsubmit: (e) => { e.preventDefault(); act("Message delivered",
        () => api("POST", `/api/agents/${a.id}/messages`, { content: message.value })); } }, h("label", {}, "Send a message (read at its next step)", message), h("button", { class: "btn" }, "Send")),
      h("h2", {}, "Recent tasks"),
      table([{ title: "Status", cell: (t) => pill(t.status) }, { title: "Goal", cell: (t) => short(t.goal, 70), clip: true },
        { title: "Took", cell: (t) => ms(t.duration_ms) }], d.recent_tasks, (t) => showTask(t.id)));
  } catch (e) { toast(e.message, true); }
}
RENDER.agents = () => {
  const s = store.state, tasks = Object.fromEntries(s.active_tasks.map((t) => [t.agent_id, t]));
  const templates = store.data.templates || [];
  const flat = []; const walk = (n) => { flat.push(n); (n.children || []).forEach(walk); }; s.tree.forEach(walk);
  const template = h("select", { "aria-label": "Template" }, templates.map((t) => h("option", { value: t.name }, `${t.name} — ${short(t.description, 50)}`)));
  const name = h("input", { placeholder: "optional" }), group = h("input", { placeholder: "optional team" });
  const parent = h("select", {}, h("option", { value: "" }, "— none (top level)"), flat.filter((a) => a.id !== "jarvis").map((a) => h("option", { value: a.id }, a.name)));
  const spawn = h("form", { class: "inline", onsubmit: (e) => { e.preventDefault(); act("Agent created", () => api("POST", "/api/agents",
    { template: template.value, name: name.value, group: group.value, parent_id: parent.value })); } },
    h("label", {}, "Template", template), h("label", {}, "Name", name), h("label", {}, "Team", group), h("label", {}, "Parent", parent),
    h("button", { class: "btn primary" }, "Create agent"));
  return [
    h("div", { class: "grid cols-2" },
      panel("Hierarchy", meshTree(s.tree, tasks), [controlButtons("mesh", null, s.counts.active_tasks ? "running" : undefined)]),
      panel("Create an agent", [spawn, h("p", { class: "dim" }, "A new agent receives only what its template allows, narrowed by its parent's own permissions.")])),
    panel("Templates", table([{ title: "Name", cell: (t) => h("code", {}, t.name) }, { title: "Purpose", cell: (t) => t.description },
      { title: "Strategy", cell: (t) => t.strategy }, { title: "Tools", cell: (t) => h("span", { class: "chips" }, t.tools.map(chip)) },
      { title: "Capabilities", cell: (t) => h("span", { class: "chips" }, t.capabilities.map(chip)) },
      { title: "Delegates", cell: (t) => (t.can_delegate ? "yes" : "no") }, { title: "", cell: (t) => (t.builtin ? h("span", { class: "dim" }, "built-in")
        : h("button", { class: "btn small danger", onclick: () => act("Template deleted", () => api("DELETE", `/api/templates/${t.name}`)) }, "Delete")) }], templates)),
    panel("New template", jsonForm({ label: "Template definition (JSON)", submit: "Save template",
      placeholder: '{"name": "summariser", "role": "summariser", "description": "Summarises text.", "system_prompt": "Summarise in three lines.", "tools": ["calculate"]}',
      onSubmit: (body) => act("Template saved", () => api("POST", "/api/templates", body)) })),
  ];
};

// -------------------------------------------------------------------- tasks
async function showTask(id) {
  try {
    const d = await api("GET", `/api/tasks/${id}`);
    const t = d.task, a = d.analysis, result = t.result || {};
    const distilled = h("pre", {});
    openDrawer(`Task · ${t.agent_name}`,
      h("div", { class: "row" }, pill(t.status), controlButtons("task", t.id, t.status),
        h("button", { class: "btn small", onclick: async () => { try { const out = await control("distill", "task", t.id, { max_chars: 400 });
          distilled.textContent = `Distilled (${out.chars}/${out.original_chars} chars, ${out.method}):\n${out.text}`; } catch (e) { toast(e.message, true); } } }, "Distill"),
        h("button", { class: "btn small", onclick: async () => { try { const out = await control("fuse", "task", t.id);
          distilled.textContent = `Fused across ${out.aggregate.totals.tasks} task(s):\n${out.aggregate.fused.summary}`; } catch (e) { toast(e.message, true); } } }, "Fuse subtree")),
      kv([["Goal", t.goal], ["Agent", `${t.agent_name} (${t.template})`], ["Stop reason", t.stop_reason], ["Took", ms(t.duration_ms)],
        ["Model turns", a.iterations], ["Tokens", a.tokens], ["Tool calls", `${a.tool_calls ?? 0} ${JSON.stringify(a.tools_by_status)}`],
        ["Delegations", t.delegations], t.retry_of ? ["Retry of", h("code", {}, t.retry_of)] : null, t.error ? ["Error", t.error] : null,
        a.findings.length ? ["Findings", a.findings.join(" · ")] : null]),
      h("h2", {}, "Result"), h("pre", {}, result.text || "—"), distilled,
      d.children.length ? [h("h2", {}, "Delegated"), table([{ title: "Status", cell: (c) => pill(c.status) }, { title: "Agent", cell: (c) => c.agent_name },
        { title: "Goal", cell: (c) => short(c.goal, 60), clip: true }], d.children, (c) => showTask(c.id))] : null,
      h("h2", {}, "Execution trace"), waterfall(d.trace || []));
  } catch (e) { toast(e.message, true); }
}
RENDER.tasks = () => panel("Tasks", table([
  { title: "Status", cell: (t) => pill(t.status) }, { title: "Agent", cell: (t) => t.agent_name },
  { title: "Goal", cell: (t) => short(t.goal, 80), clip: true }, { title: "Result", cell: (t) => short(t.summary.text, 70), clip: true },
  { title: "Started", cell: (t) => clock(t.started_at) }, { title: "Took", cell: (t) => ms(t.duration_ms) },
  { title: "Tokens", cell: (t) => t.summary.tokens ?? "–" }, { title: "", cell: (t) => controlButtons("task", t.id, t.status) },
], store.data.tasks || [], (t) => showTask(t.id)));

// -------------------------------------------------------------------- tools
RENDER.tools = () => {
  const d = store.data;
  const showCall = (i) => openDrawer(`Call · ${i.tool}`, h("div", { class: "row" }, pill(i.status), controlButtons("invocation", i.call_id, i.status)),
    kv([["Call id", h("code", {}, i.call_id)], ["Caller", i.principal], ["Attempts", i.attempts], ["Took", ms(i.duration_ms)],
      ["Batch", i.group], i.error ? ["Error", i.error.message] : null]), h("h2", {}, "Arguments"), h("pre", {}, pretty(i.args)),
    h("h2", {}, "Provenance"), h("pre", {}, pretty(i.provenance)));
  return [
    panel("Parallel execution", [lanes(d.invocations || []), h("p", { class: "dim" },
      `Scheduler: ${store.state.scheduler.active} running, ${store.state.scheduler.waiting} queued, limit ${store.state.scheduler.max_concurrency}, peak ${store.state.scheduler.peak_parallel}.`)]),
    panel("Recent calls", table([{ title: "Status", cell: (i) => pill(i.status) }, { title: "Tool", cell: (i) => h("code", {}, i.tool) },
      { title: "Caller", cell: (i) => i.principal }, { title: "Started", cell: (i) => clock(i.started) }, { title: "Took", cell: (i) => ms(i.duration_ms) },
      { title: "Error", cell: (i) => (i.error ? short(i.error.message, 60) : ""), clip: true }], (d.invocations || []).slice().reverse(), showCall)),
    panel("Registry", table([{ title: "Tool", cell: (t) => h("code", {}, t.name) }, { title: "Source", cell: (t) => chip(t.source) },
      { title: "Effects", cell: (t) => t.side_effects }, { title: "Approval", cell: (t) => (t.needs_approval ? "required" : "—") },
      { title: "Capabilities", cell: (t) => h("span", { class: "chips" }, t.capabilities.map(chip)) },
      { title: "Assistant", cell: (t) => (t.assistant_can_use ? "allowed" : h("span", { class: "dim" }, "not granted")) },
      { title: "Description", cell: (t) => short(t.description, 90), clip: true }], d.tools || [])),
  ];
};

// -------------------------------------------------------------------- forge
RENDER.forge = () => {
  const d = store.data;
  const show = async (row) => {
    try {
      const info = await api("GET", `/api/forge/${row.name}`);
      const run = (verb, label, body) => act(label, () => api("POST", `/api/forge/${row.name}/${verb}`, body || {})).then(() => show(row));
      openDrawer(`Tool · ${row.name}`,
        h("div", { class: "row" }, h("button", { class: "btn small", onclick: () => run("test", "Tests run (simulated)") }, "Run tests"),
          h("button", { class: "btn small primary", onclick: () => run("publish", "Published") }, "Publish"),
          h("button", { class: "btn small danger", onclick: () => run("deactivate", "Deactivated") }, "Deactivate")),
        table([{ title: "Version", cell: (v) => `v${v.version}` }, { title: "Status", cell: (v) => pill(v.status) }, { title: "By", cell: (v) => v.created_by },
          { title: "Tests", cell: (v) => (v.test_report ? v.test_report.summary : "not run") },
          { title: "", cell: (v) => h("button", { class: "btn small", onclick: () => run("rollback", `Rolled back to v${v.version}`, { version: v.version }) }, "Roll back to") }], info.versions),
        h("h2", {}, "Definition (latest)"), h("pre", {}, pretty(info.definition)));
    } catch (e) { toast(e.message, true); }
  };
  const instruction = h("input", { placeholder: "e.g. convert a temperature from Celsius to Fahrenheit", "aria-label": "Instruction" });
  return [
    panel("Tool catalog", table([{ title: "Tool", cell: (t) => h("code", {}, t.name) }, { title: "Status", cell: (t) => pill(t.status) },
      { title: "Kind", cell: (t) => chip(t.kind) }, { title: "Version", cell: (t) => `v${t.version}` }, { title: "Tests", cell: (t) => t.tests || "not run" },
      { title: "Description", cell: (t) => short(t.description, 80), clip: true }], d.catalog || [], show)),
    h("div", { class: "grid cols-2" },
      panel("Describe a tool", [h("form", { class: "inline", onsubmit: (e) => { e.preventDefault(); act("Draft created from instruction",
        () => api("POST", "/api/forge", { instruction: instruction.value })); } }, h("label", {}, "The model drafts a definition; it is validated, then waits for tests and your approval", instruction),
        h("button", { class: "btn primary" }, "Draft")),
        h("p", { class: "dim" }, "Templates: " + (d.templates || []).map((t) => `${t.name} (${t.summary})`).join(" · "))]),
      panel("Write a definition", jsonForm({ label: "Definition, or {\"template\": …, \"params\": …}", submit: "Save draft",
        placeholder: '{"name": "double_it", "description": "Double a number.", "kind": "composite",\n "input_schema": {"type": "object", "required": ["n"], "properties": {"n": {"type": "number"}}},\n "config": {"steps": [{"id": "s", "tool": "calculate", "args": {"expression": "{{input.n}} * 2"}}], "output": {"$ref": "s.value"}},\n "tests": [{"args": {"n": 2}, "expect": {"equals": 4}}]}',
        onSubmit: (body) => act("Draft saved", () => api("POST", "/api/forge", body.template ? body : { definition: body })) }))),
  ];
};

// ---------------------------------------------------------------------- MCP
RENDER.mcp = () => {
  const d = store.data;
  const run = (name, verb, label) => act(label, () => api("POST", `/api/mcp/${name}/${verb}`, {}));
  return [
    panel("Servers", table([{ title: "Server", cell: (s) => h("code", {}, s.name) }, { title: "State", cell: (s) => pill(s.state) },
      { title: "Transport", cell: (s) => s.definition.transport }, { title: "Latency", cell: (s) => ms(s.latency_ms) },
      { title: "Tools", cell: (s) => s.tools.length }, { title: "Needs capability", cell: (s) => chip(s.capability) },
      { title: "Last error", cell: (s) => short(s.last_error || "", 50), clip: true },
      { title: "", cell: (s) => h("span", { class: "row" },
        s.enabled ? h("button", { class: "btn small", onclick: () => run(s.name, "disable", "Disabled") }, "Disable")
          : h("button", { class: "btn small primary", onclick: () => run(s.name, "enable", "Enabled and approved") }, "Enable"),
        h("button", { class: "btn small", onclick: () => run(s.name, "test", "Connection tested") }, "Test"),
        h("button", { class: "btn small", onclick: () => run(s.name, "restart", "Restarted") }, "Restart"),
        h("button", { class: "btn small danger", onclick: () => act("Removed", () => api("DELETE", `/api/mcp/${s.name}`)) }, "Remove")) }], d.servers || [])),
    h("div", { class: "grid cols-2" },
      panel("Discovered capabilities", table([{ title: "Tool", cell: (c) => h("code", {}, c.tool || c.name) }, { title: "Server", cell: (c) => c.server },
        { title: "Description", cell: (c) => short(c.description, 80), clip: true }], d.capabilities || [])),
      panel("Register a server", [jsonForm({ label: "Server definition (JSON)", submit: "Register (disabled until you enable it)",
        placeholder: '{"name": "files", "transport": "stdio", "command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "."]}',
        onSubmit: (body) => act("Server registered", () => api("POST", "/api/mcp", body)) }),
        h("p", { class: "dim" }, `Commands allowed for stdio servers: ${(d.allowed_commands || []).join(", ") || "none configured"}.`)])),
  ];
};

// ---------------------------------------------------------------- workflows
function runSteps(run, levels) {
  const order = levels || [Object.keys(run.steps)];
  return h("div", { class: "levels" }, order.map((level) => h("div", { class: "level" }, level.map((id) => {
    const s = run.steps[id] || { status: "pending" };
    return h("div", { class: `step ${s.status}` }, h("div", { class: "row spread" }, h("code", {}, id), pill(s.status)),
      h("div", { class: "dim" }, `${s.kind || ""} ${s.target || ""} ${s.duration_ms ? "· " + ms(s.duration_ms) : ""}`), s.error ? h("div", {}, short(s.error, 60)) : null);
  }))));
}
RENDER.workflows = () => {
  const d = store.data, byName = Object.fromEntries((d.workflows || []).map((w) => [w.name, w]));
  const live = store.state.workflows;
  const start = (w, dry) => {
    const raw = prompt(`Inputs for "${w.name}" as JSON`, "{}"); if (raw === null) return;
    try { const inputs = parseJSON(raw, "Inputs"); act(dry ? "Simulation started" : "Workflow started", () => api("POST", `/api/workflows/${w.name}/run`, { inputs, dry_run: dry })); }
    catch (e) { toast(e.message, true); }
  };
  return [
    live.length ? panel("Running now", live.map((r) => h("div", { class: "grid" }, h("div", { class: "row" }, h("strong", {}, r.name), pill(r.status), controlButtons("process", r.id, r.status)),
      runSteps(r, (byName[r.name] || {}).levels)))) : null,
    panel("Workflows", table([{ title: "Name", cell: (w) => h("code", {}, w.name) }, { title: "Version", cell: (w) => `v${w.version}` },
      { title: "Steps (by wave)", cell: (w) => w.levels.map((l) => l.join(" ‖ ")).join("  →  ") }, { title: "Description", cell: (w) => w.definition.description },
      { title: "", cell: (w) => h("span", { class: "row" }, h("button", { class: "btn small primary", onclick: () => start(w, false) }, "Run"),
        h("button", { class: "btn small", onclick: () => start(w, true) }, "Simulate"),
        h("button", { class: "btn small danger", onclick: () => act("Deleted", () => api("DELETE", `/api/workflows/${w.name}`)) }, "Delete")) }], d.workflows || [])),
    h("div", { class: "grid cols-2" },
      panel("Recent runs", table([{ title: "Status", cell: (r) => pill(r.status) }, { title: "Workflow", cell: (r) => r.name },
        { title: "Started", cell: (r) => clock(r.started_at) }, { title: "Steps", cell: (r) => Object.values(r.steps).map((s) => s.status).join(" ") },
        { title: "", cell: (r) => (r.dry_run ? chip("simulated") : controlButtons("process", r.id, r.status)) }], d.runs || [],
        (r) => openDrawer(`Run · ${r.name}`, pill(r.status), runSteps(r, (byName[r.name] || {}).levels), h("h2", {}, "Outputs"), h("pre", {}, pretty(r.outputs)), r.error ? h("pre", {}, r.error) : null))),
      panel("Define a workflow", jsonForm({ label: "Workflow (JSON)", submit: "Save workflow",
        placeholder: '{"name": "brief", "steps": [\n  {"id": "w", "tool": "get_weather_report", "args": {"city": "{{inputs.city}}"}},\n  {"id": "s", "agent": "analyst", "goal": "Summarise: {{w}}"}],\n "inputs": {"type": "object", "properties": {"city": {"type": "string"}}}}',
        onSubmit: (body) => act("Workflow saved", () => api("POST", "/api/workflows", body)) }))),
  ];
};

// ------------------------------------------------------------------- memory
RENDER.memory = () => {
  const d = store.data;
  if (d.unavailable) return panel("Memory", h("div", { class: "empty" }, d.unavailable));
  const results = h("div", {});
  const query = h("input", { placeholder: "Search memory…", "aria-label": "Query", required: true });
  const search = h("form", { class: "inline", onsubmit: async (e) => {
    e.preventDefault();
    try {
      const out = await api("POST", "/api/memory/search", { query: query.value, limit: 10 });
      results.replaceChildren(table([{ title: "Score", cell: (x) => x.score.toFixed(2) }, { title: "Kind", cell: (x) => chip(x.entry.kind) },
        { title: "Scope", cell: (x) => chip(x.entry.scope) }, { title: "Content", cell: (x) => short(x.entry.content, 140) },
        { title: "Why", cell: (x) => Object.entries(x.breakdown).map(([k, v]) => `${k} ${Number(v).toFixed(2)}`).join(" · ") }], out.hits, (x) => showEntry(x.entry.id)));
    } catch (err) { toast(err.message, true); }
  } }, h("label", {}, "Hybrid search (similarity + keywords + recency + importance)", query), h("button", { class: "btn primary" }, "Search"));
  const note = h("input", { placeholder: "A fact or note to keep", "aria-label": "Note", required: true });
  const showEntry = async (id) => { try { const e = await api("GET", `/api/memory/entries/${id}`);
    openDrawer("Memory entry", kv([["Kind", e.entry.kind], ["Scope", e.entry.scope], ["Importance", e.entry.importance], ["Created", clock(e.entry.created_at)], ["Version", e.entry.version]]),
      h("pre", {}, e.entry.content), h("h2", {}, "Provenance"), h("pre", {}, pretty(e.entry.provenance)), h("h2", {}, "History"), h("pre", {}, pretty(e.history)),
      h("button", { class: "btn danger", onclick: () => act("Entry deleted", () => api("DELETE", `/api/memory/entries/${id}`)).then(closeDrawer) }, "Delete permanently")); } catch (err) { toast(err.message, true); } };
  const showThread = async (t) => { try { const tree = await api("GET", `/api/memory/threads/${encodeURIComponent(t.thread_id)}`);
    const node = (n) => h("li", {}, h("div", { class: "node" }, chip(n.kind === "summary" ? `summary L${n.level}` : n.role || n.kind), h("span", { class: "what" }, short(n.content, 150))),
      n.children && n.children.length ? h("ul", {}, n.children.map(node)) : null);
    openDrawer(`Thread · ${t.thread_id}`, h("h2", {}, "Rolling summaries → their sources"), tree.summaries.length ? h("ul", { class: "tree" }, tree.summaries.map(node)) : h("div", { class: "empty" }, "Not compacted yet."),
      h("h2", {}, "Pinned decisions, constraints, tasks"), h("pre", {}, tree.pinned.map((p) => `(${p.kind}) ${p.content}`).join("\n") || "—"),
      h("h2", {}, "Verbatim window"), h("ul", { class: "tree" }, tree.recent.map(node)),
      h("button", { class: "btn danger", onclick: () => act("Thread forgotten", () => api("DELETE", `/api/memory/threads/${encodeURIComponent(t.thread_id)}`)).then(closeDrawer) }, "Forget this conversation")); } catch (err) { toast(err.message, true); } };
  return [
    panel("Search", [search, results]),
    h("div", { class: "grid cols-2" },
      panel("Conversations", table([{ title: "Thread", cell: (t) => h("code", {}, t.thread_id) }, { title: "Messages", cell: (t) => `${t.active_messages} live / ${t.messages}` },
        { title: "Summaries", cell: (t) => `${t.active_summaries} (L${t.max_level})` }, { title: "Tokens", cell: (t) => t.tokens }, { title: "Last", cell: (t) => clock(t.last_at) }], d.threads || [], showThread)),
      panel("Store & access", [h("form", { class: "inline", onsubmit: (e) => { e.preventDefault(); act("Remembered", () => api("POST", "/api/memory/entries", { content: note.value, kind: "note" })); } },
        h("label", {}, "Add to global memory", note), h("button", { class: "btn" }, "Remember")),
        h("h2", {}, "Scopes"), h("div", { class: "chips" }, (d.scopes || []).map(chip)),
        h("h2", {}, "Who may read what"), h("pre", {}, Object.entries(d.access || {}).map(([p, g]) => `${p}: ${g.read.join(", ")}`).join("\n")),
        h("h2", {}, "Index"), h("pre", {}, pretty(d.stats))])),
  ];
};

// ------------------------------------------------------------------- speech
RENDER.speech = () => {
  const d = store.data, out = h("div", {});
  const text = h("textarea", { "aria-label": "Text" }, "Warning! The reactor is overheating. I recommend we evacuate immediately. Shall I sound the alarm?");
  const bar = (label, value) => h("div", { class: "row" }, h("span", { class: "dim", width: "90px" }, label),
    h("span", { class: "meter", width: "120px" }, h("i", { width: `${Math.round(Math.min(1, Math.max(0, value)) * 100)}%` })), h("span", { class: "mono" }, Number(value).toFixed(2)));
  const analyze = h("form", { class: "stack", onsubmit: async (e) => {
    e.preventDefault();
    try {
      const a = await api("POST", "/api/speech/analyze", { text: text.value });
      out.replaceChildren(h("p", { class: "dim" }, a.note), ...a.chunks.map((c) => h("div", { class: "panel" },
        h("div", { class: "row spread" }, h("strong", {}, c.chunk.display_text), h("span", { class: "chips" }, chip(c.chunk.boundary), chip(c.emotion.style))),
        h("div", { class: "grid cols-3" },
          h("div", {}, bar("certainty", c.emotion.certainty), bar("urgency", c.emotion.urgency), ...Object.entries(c.emotion.tones).slice(0, 3).map(([k, v]) => bar(k, v))),
          kv([["Rate", `×${c.plan.rate}`], ["Pitch", `${c.plan.pitch_semitones} st`], ["Gain", `${c.plan.gain_db} dB`]]),
          kv([["Pause after", `${c.plan.pause_after_ms} ms`], ["Contour", c.plan.contour], ["Emphasis", c.emotion.emphasis.map((x) => x.word).join(", ") || "—"]])))));
    } catch (err) { toast(err.message, true); }
  } }, h("label", {}, "Preview how a reply would be chunked, read for tone and planned (nothing is spoken)", text), h("div", {}, h("button", { class: "btn primary" }, "Analyze")));
  const live = d.running ? [
    panel("Pipeline", table([{ title: "Stage", cell: (s) => h("code", {}, s.name) }, { title: "Kind", cell: (s) => s.kind }, { title: "What it does", cell: (s) => s.description },
      { title: "", cell: (s) => h("button", { class: "btn small", onclick: () => act(`${s.name} ${s.enabled ? "disabled" : "enabled"}`,
        () => api("POST", `/api/speech/stages/${s.name}`, { enabled: !s.enabled })) }, s.enabled ? "Disable" : "Enable") }], d.pipeline.stages),
      h("button", { class: "btn danger small", onclick: () => act("Speech interrupted", () => api("POST", "/api/speech/interrupt", {})) }, "Stop speaking")),
    h("div", { class: "grid cols-2" },
      panel("Now", kv([["Provider", d.stats.provider], ["Queue", `${d.stats.queue_depth}/${d.stats.queue_capacity}`], ["Awaiting playback", d.stats.awaiting_playback],
        ["Chunks spoken", d.stats.chunks_spoken], ["Interrupts", d.stats.interrupts], ["Errors", d.stats.errors], ["Time to first audio", ms(d.stats.time_to_first_audio_ms)]])),
      panel("Providers & profiles", [h("pre", {}, pretty(d.pipeline.providers)), h("div", { class: "chips" }, d.profiles.map((p) => chip(`${p.name} v${p.version}`)))])),
  ] : [panel("Voice output", h("div", { class: "empty" }, "Voice output is not running in this session (start JARVIS with --output voice). The preview below still works."))];
  return [...live, panel("Expressive preview", [analyze, out])];
};

// ------------------------------------------------------------------- traces
RENDER.traces = () => panel("Execution traces", table([
  { title: "Status", cell: (t) => pill(t.status) }, { title: "Root", cell: (t) => h("code", {}, t.name) }, { title: "Started", cell: (t) => clock(t.start) },
  { title: "Took", cell: (t) => ms(t.duration_ms) }, { title: "Spans", cell: (t) => t.span_count }, { title: "Errors", cell: (t) => t.error_count || "" },
], store.data.traces || [], async (t) => {
  try { const d = await api("GET", `/api/traces/${t.trace_id}`);
    openDrawer(`Trace · ${t.name}`, h("code", {}, t.trace_id), waterfall(d.tree), h("h2", {}, "Events"),
      h("div", { class: "feed" }, d.events.filter((e) => !QUIET.test(e.type)).map((e) => feedItem(e)))); } catch (e) { toast(e.message, true); }
}));

// ---------------------------------------------------------------- approvals
RENDER.approvals = () => {
  const d = store.data;
  return [
    panel(`Waiting for you (mode: ${d.mode})`, (d.pending || []).length ? d.pending.map((r) => h("div", { class: "approval" },
      h("div", { class: "row spread" }, h("strong", {}, r.summary), approvalButtons(r)),
      kv([["Requested by", r.principal], ["Action", r.action]]), h("pre", {}, pretty(r.detail)))) : h("div", { class: "empty" }, "Nothing is waiting for approval.")),
    panel("History", table([{ title: "Outcome", cell: (r) => pill(r.status) }, { title: "Request", cell: (r) => short(r.summary, 100), clip: true },
      { title: "By", cell: (r) => r.principal }, { title: "Resolved by", cell: (r) => r.resolved_by || "" }, { title: "Reason", cell: (r) => r.reason || "" }], (d.history || []).slice().reverse())),
  ];
};

// --------------------------------------------------------------------- boot
function route() {
  const id = (location.hash.match(/^#\/(\w+)/) || [])[1];  // a view may use further segments (#/ai/models)
  store.view = VIEWS.some(([v]) => v === id) ? id : "overview";
  closeDrawer();
  refresh(true);
}
window.addEventListener("hashchange", route);
$("#stop-all").addEventListener("click", () => { if (confirm("Stop every running task and workflow?")) act("Everything stopped", () => control("stop", "mesh", null)); });
setInterval(() => { if (store.state && (store.state.counts.running_invocations || store.state.counts.active_tasks)) scheduleRefresh(); }, 1000);
route();
stream();
