"use strict";
/* Pantheon Control Center.
 *
 * Same contract as the rest of the dashboard: nothing here invents state. The
 * mesh, the missions, the message log and the governance console are drawn
 * from what the server returned for this render, and every button calls a
 * route that performs (and audits) the action on the server.
 */

const SVG = "http://www.w3.org/2000/svg";
function s(tag, attrs, ...children) {
  const el = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else el.setAttribute(key, value);
  }
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    el.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return el;
}
const riskTag = (level) => h("span", { class: `risk ${level || "low"}` }, level || "low");
const up = (id) => String(id || "").toUpperCase();
const hash = (value) => h("span", { class: "hash", title: value }, String(value || "").slice(0, 12));
const TERMINAL = ["completed", "failed", "cancelled"];
const STAGE_LABELS = { objective: "Objective", council: "Council", plan: "Plan", execute: "Execute", merge: "Merge", govern: "Govern", synthesis: "Synthesis" };

VIEWS.splice(1, 0, ["pantheon", "Pantheon"], ["governance", "Governance"]);
LOADERS.pantheon = async () => ({ ...(await api("GET", "/api/pantheon").catch((e) => ({ unavailable: e.message }))),
  log: await api("GET", "/api/pantheon/messages?limit=40").catch(() => ({ messages: [], dead: [] })) });
LOADERS.governance = async () => ({ ...(await api("GET", "/api/pantheon/governance").catch((e) => ({ unavailable: e.message }))),
  audit: await api("GET", "/api/pantheon/ledger?limit=60").catch(() => ({ records: [], integrity: {} })) });

// Approval requests from the governance fabric show in the navigation and the banner on every view.
const baseChrome = renderChrome;
renderChrome = function () {  // eslint-disable-line no-global-assign
  baseChrome();
  const pending = (store.state && store.state.pantheon && store.state.pantheon.hitl) || [];
  const tab = [...$("#nav").children].find((b) => b.textContent.startsWith("Governance"));
  if (tab && pending.length) tab.append(h("span", { class: "count" }, pending.length));
  if (pending.length && !store.state.approvals.length) {
    const banner = $("#banner");
    banner.hidden = false;
    banner.replaceChildren(h("strong", {}, `${pending.length} decision${pending.length > 1 ? "s" : ""} waiting for you`),
      riskTag(pending[0].risk), h("span", {}, short(pending[0].summary, 120)), hitlButtons(pending[0]));
  }
};

function decide(request, decision, extra) {
  return act(`Decision recorded: ${decision.replace("_", " ")}`,
    () => api("POST", `/api/pantheon/hitl/${request.id}`, Object.assign({ decision }, extra || {})));
}
function hitlButtons(request) {
  return h("span", { class: "row" },
    h("button", { class: "btn primary small", onclick: () => decide(request, "approve") }, "Approve"),
    h("button", { class: "btn danger small", onclick: () => { const note = prompt("Reason for rejecting (optional)") ?? null; if (note !== null) decide(request, "reject", { note }); } }, "Reject"),
    h("button", { class: "btn small", onclick: () => { const question = prompt("What do you need to know first?"); if (question) decide(request, "request_info", { question }); } }, "Ask"),
    h("button", { class: "btn small", title: "Change the inputs, then approve the changed operation",
      onclick: () => { const text = prompt("Changed inputs as JSON", JSON.stringify((request.contract.inputs) || {})); if (text) { try { decide(request, "modify", { changes: JSON.parse(text) }); } catch (e) { toast("Not valid JSON", true); } } } }, "Modify"),
    h("button", { class: "btn small", onclick: () => decide(request, "pause") }, "Pause"));
}

// ---------------------------------------------------------------- live mesh
function meshDiagram(d) {
  const W = 920, H = 540, cx = W / 2, cy = H / 2, R = 205, r = 40;
  const zeus = d.agents.find((a) => a.id === "zeus") || d.agents[0];
  const ring = d.agents.filter((a) => a !== zeus);
  const active = d.missions.filter((m) => !TERMINAL.includes(m.status));
  const council = new Set(active.flatMap((m) => m.participants));
  const pos = new Map([[zeus.id, [cx, cy]]]);
  ring.forEach((a, i) => {
    const angle = -Math.PI / 2 + (2 * Math.PI * i) / ring.length;
    pos.set(a.id, [cx + R * 1.55 * Math.cos(angle), cy + R * Math.sin(angle)]);
  });
  // Edges between agents whose branches depend on each other in a running mission.
  const flows = [];
  for (const m of active) for (const [from, to] of m.plan.edges) {
    const a = m.tasks[from] && m.tasks[from].agent, b = m.tasks[to] && m.tasks[to].agent;
    if (a && b && a !== b && pos.has(a) && pos.has(b)) flows.push([a, b, ["running", "retrying"].includes(m.tasks[to].status)]);
  }
  const stateOf = (a) => [a.layer && `layer-${a.layer}`, a.instantiated && "instantiated", council.has(a.id) && "council",
    a.working.length && "working", a.health.status !== "active" && a.health.status, a.health.quarantined && "quarantined"].filter(Boolean).join(" ");
  const node = (a) => {
    const [x, y] = pos.get(a.id);
    const size = a === zeus ? r + 8 : r;
    const label = `${a.name}, ${a.domain}, ${a.health.quarantined ? "quarantined" : a.health.status}${a.working.length ? `, working on ${a.working.length} branch(es)` : ""}`;
    return s("g", { class: `agent ${stateOf(a)}`, tabindex: "0", role: "button", "aria-label": label,
      onclick: () => showPantheonAgent(a.id), onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); showPantheonAgent(a.id); } } },
      s("title", {}, label),
      s("circle", { class: "halo", cx: x, cy: y, r: size }), s("circle", { class: "body", cx: x, cy: y, r: size }),
      s("text", { class: "name", x, y: y + 1 }, a.name),
      s("text", { class: "domain", x, y: y + 14 }, a.domain.split(" & ")[0]),
      a.working.length ? s("text", { class: "badge", x: x + size - 4, y: y - size + 8 }, `×${a.working.length}`) : null);
  };
  return s("svg", { class: "mesh", viewBox: `0 0 ${W} ${H}`, role: "group", "aria-label": "Pantheon agent mesh" },
    ring.map((a) => { const [x, y] = pos.get(a.id);
      return s("line", { class: `edge${a.working.length ? " live" : council.has(a.id) ? " council" : ""}`, x1: cx, y1: cy, x2: x, y2: y }); }),
    flows.map(([a, b, live]) => { const [x1, y1] = pos.get(a), [x2, y2] = pos.get(b);
      return s("path", { class: `edge${live ? " live" : " council"}`, d: `M${x1},${y1} Q${cx},${cy} ${x2},${y2}` }); }),
    d.agents.map(node));
}
function stageBar(mission, stages, wide) {
  const at = stages.indexOf(mission.stage);
  const done = mission.status === "completed";
  return h("span", { class: `stages${wide ? " wide" : ""}`, role: "img", "aria-label": `stage: ${mission.stage}, ${mission.status}` }, stages.map((st, i) =>
    h("i", { class: done || i < at ? "done" : i === at ? (TERMINAL.includes(mission.status) ? mission.status : "now") : null, title: STAGE_LABELS[st] })));
}

RENDER.pantheon = () => {
  const d = store.data;
  if (d.unavailable || !d.agents) return panel("Pantheon", h("div", { class: "empty" }, d.unavailable || "Loading…"));
  const input = h("input", { class: "grow", placeholder: "Give the Pantheon an objective…", "aria-label": "Mission objective" });
  const launch = h("form", { class: "inline", onsubmit: (e) => { e.preventDefault(); if (input.value.trim()) act("Mission started",
    () => api("POST", "/api/pantheon/missions", { intent: input.value.trim() })).then((m) => m && showMission(m.missionId)); } },
    input, h("button", { class: "btn primary" }, "Start mission"),
    h("button", { class: "btn", type: "button", onclick: () => input.value.trim() && showRelevance(input.value.trim()) }, "Who would handle this?"));
  const c = d.communication, cap = d.capacity, working = d.agents.filter((a) => a.working.length).length;
  const active = d.missions.filter((m) => !TERMINAL.includes(m.status));
  return [
    h("div", { class: "stats" },
      h("div", { class: `stat${active.length ? " live" : ""}` }, h("b", {}, active.length), h("span", {}, "missions in flight")),
      h("div", { class: `stat${working ? " live" : ""}` }, h("b", {}, `${working}/${d.agents.length}`), h("span", {}, "agents working")),
      h("div", { class: "stat" }, h("b", {}, `${cap.running}/${cap.max_branches}`), h("span", {}, `branches (peak ${cap.peak})`)),
      h("div", { class: "stat" }, h("b", {}, c.delivered), h("span", {}, `messages delivered · ${c.retries} retries`)),
      h("div", { class: `stat${c.dead ? " alert" : ""}` }, h("b", {}, c.dead), h("span", {}, "dead letters")),
      h("div", { class: `stat${d.governance.hitl.length ? " alert" : ""}` }, h("b", {}, d.governance.hitl.length), h("span", {}, "decisions waiting")),
      h("div", { class: `stat${d.governance.quarantine.length ? " alert" : ""}` }, h("b", {}, d.governance.quarantine.length), h("span", {}, "in quarantine"))),
    panel("New mission", h("div", { class: "stack" }, launch,
      h("div", { class: "dim" }, `Voice and chat turns are routed “${d.routing}”: the relevance engine sends simple turns to the assistant and complex ones here.`))),
    h("div", { class: "grid cols-2" },
      panel("Agent mesh", h("div", {}, meshDiagram(d), h("div", { class: "legend" },
        h("span", {}, h("i", { class: "sw working" }), "working"), h("span", {}, h("i", { class: "sw council" }), "in a council"),
        h("span", {}, h("i", { class: "sw degraded" }), "degraded"), h("span", {}, h("i", { class: "sw quarantined" }), "quarantined"),
        h("span", {}, h("i", { class: "sw dormant" }), "dormant / disabled")))),
      panel("Missions", table([
        { title: "Status", cell: (m) => pill(m.status) }, { title: "Stage", cell: (m) => stageBar(m, d.stages) },
        { title: "Objective", cell: (m) => h("span", { title: m.intent }, short(m.intent, 34)) },
        { title: "Council", cell: (m) => m.participants.map(up).join(" ") },
        { title: "Risk", cell: (m) => riskTag(m.risk) }, { title: "Conf.", cell: (m) => (m.confidence ?? "–") },
      ], d.missions, (m) => showMission(m.missionId)))),
    panel("Communication", h("div", { class: "stack" },
      h("div", { class: "chips" }, chip(`published ${c.published}`), chip(`delivered ${c.delivered}`), chip(`duplicates dropped ${c.duplicates}`),
        chip(`retries ${c.retries}`), chip(`expired ${c.expired}`), chip(`rejected ${c.rejected}`), chip(`queued ${c.queued}`),
        Object.entries(c.breakers).map(([k, v]) => chip(`breaker ${k}: ${v}`))),
      table([
        { title: "Status", cell: (m) => pill(m.status) }, { title: "Type", cell: (m) => h("code", {}, m.envelope.type) },
        { title: "From → to", cell: (m) => `${up(m.envelope.source.agentId)} → ${up(m.consumer)}` },
        { title: "Mission", cell: (m) => (m.envelope.missionId ? hash(m.envelope.missionId.replace("mission_", "")) : "") },
        { title: "Tries", cell: (m) => m.attempts }, { title: "Trust", cell: (m) => m.envelope.security.trustLevel },
        { title: "Note", cell: (m) => short(m.error || "", 50), clip: true },
      ], d.log.messages, showMessage))),
    panel("Guardian mechanisms", h("div", { class: "guardians" }, Object.entries(d.guardians).map(([name, text]) =>
      h("div", { class: "guardian" }, h("b", {}, name), text)))),
  ];
};

async function showRelevance(objective) {
  try {
    const sel = await api("POST", "/api/pantheon/relevance", { objective });
    openDrawer("Relevance", h("div", { class: "row" }, chip(`pattern: ${sel.pattern}`), chip(`type: ${sel.missionType || "general"}`)),
      kv([["Objective", objective], ["Mandatory", sel.mandatory.map(up).join(", ") || "–"], ["Optional", sel.optional.map(up).join(", ") || "–"],
        ["Gaps", sel.gaps.join(", ") || "none"], ["Excluded", Object.entries(sel.excluded).map(([k, v]) => `${up(k)}: ${v}`).join("; ") || "none"]]),
      h("h2", {}, "Why"), h("ul", {}, sel.explanation.map((line) => h("li", {}, line))),
      h("h2", {}, "Scores"), table([
        { title: "Agent", cell: (r) => up(r.agent) }, { title: "Final", cell: (r) => r.finalScore.toFixed(3) },
        { title: "Capability", cell: (r) => r.capabilityMatch }, { title: "Semantic", cell: (r) => r.semanticRelevance },
        { title: "Reliability", cell: (r) => r.historicalReliability }, { title: "Availability", cell: (r) => r.availability },
        { title: "Signal", cell: (r) => short(r.reason, 48), clip: true }], sel.scores));
  } catch (e) { toast(e.message, true); }
}

async function showPantheonAgent(id) {
  let a;
  try { a = await api("GET", `/api/pantheon/agents/${id}`); } catch (e) { return toast(e.message, true); }
  const action = (verb, label, tone, ask) => h("button", { class: `btn small ${tone || ""}`, onclick: () => {
    const reason = ask ? prompt(`${label} ${a.name} — reason?`) : "";
    if (reason !== null) act(`${a.name}: ${label.toLowerCase()}`, () => api("POST", `/api/pantheon/agents/${a.id}/${verb}`, { reason })).then(() => showPantheonAgent(a.id));
  } }, label);
  openDrawer(`${a.name} · ${a.domain}`,
    h("div", { class: "row" }, pill(a.health.quarantined ? "quarantined" : a.health.status), chip(a.layer), chip(a.state),
      action("enable", "Enable"), action("degrade", "Mark degraded", "", true), action("disable", "Disable", "danger", true),
      a.health.quarantined ? action("pardon", "Lift sanction") : action("quarantine", "Quarantine", "danger", true)),
    h("p", {}, a.description),
    h("div", { class: "flowline", "aria-label": "Flow" }, a.flow.map((step, i) => [i ? h("b", {}, "→") : null, h("span", {}, step)])),
    kv([["Reliability", `${a.health.reliability} (${a.health.runs} runs, ${a.health.failures} failures)`], ["Average run", ms(a.health.avg_ms)],
      ["Working on", a.working.length ? a.working.map((w) => w.task).join(", ") : "nothing"], ["Concurrency", `${a.health.active} of ${a.execution.maxConcurrency}`],
      ["Strategy", a.modelProfile.strategy], ["Last error", a.health.last_error || "–"], ["Memory scopes", a.memoryScopes.join(", ")],
      ["Permissions", a.permissions.join(", ") || "none"], ["Version", a.lifecycle.version]]),
    h("h2", {}, "Toolsets"), h("div", { class: "chips" }, a.toolsets.map(chip)),
    h("h2", {}, "Capabilities"), h("div", { class: "chips" }, a.capabilities.map(chip)),
    h("h2", {}, "Tools it can call now"), h("div", { class: "chips" }, a.resolved_tools.length ? a.resolved_tools.map(chip) : h("span", { class: "dim" }, "none registered")),
    h("h2", {}, "Rules"), h("ul", {}, a.rules.map((rule) => h("li", {}, rule))),
    h("h2", {}, "Recent missions"), table([{ title: "Status", cell: (m) => pill(m.status) }, { title: "Objective", cell: (m) => short(m.intent, 60), clip: true },
      { title: "Tasks", cell: (m) => m.tasks.map((t) => `${t.id}: ${t.status}`).join(", ") }], a.missions, (m) => showMission(m.missionId)),
    a.violations.length ? [h("h2", {}, "Violations"), h("ul", {}, a.violations.map((v) => h("li", {}, `${clock(v.ts)} ${v.kind}: ${v.detail}`)))] : null,
    h("h2", {}, "Audit trail"), table([{ title: "When", cell: (r) => clock(r.ts) }, { title: "Record", cell: (r) => h("code", {}, r.kind) },
      { title: "Detail", cell: (r) => short(r.data.operation ? `${r.data.operation} ${r.data.resource || ""} · ${r.data.risk || ""}` : JSON.stringify(r.data), 70), clip: true }], a.ledger));
}

function planView(m) {
  if (!m.plan) return h("div", { class: "empty" }, "No plan yet.");
  const byId = Object.fromEntries(m.plan.nodes.map((n) => [n.id, n]));
  return h("div", { class: "levels plan" }, m.plan.levels.map((layer) => h("div", { class: "level" }, layer.map((id) => {
    const node = byId[id], task = m.tasks[id] || { status: "created" };
    return h("div", { class: `step ${task.status}`, title: node.goal },
      h("div", { class: "row spread" }, h("strong", {}, id), pill(task.status)),
      h("div", { class: "dim" }, `${up(task.agent || node.agent || node.capability)} · ${node.mode}${node.replicas > 1 ? ` ×${node.replicas}` : ""}`),
      m.plan.criticalPath.includes(id) ? h("div", { class: "dim" }, "critical path") : null,
      task.error ? h("div", { class: "err" }, short(task.error, 80)) : null,
      task.confidence !== undefined ? h("div", { class: "dim" }, `confidence ${Number(task.confidence).toFixed(2)}${task.reassigned ? " · reassigned" : ""}${task.resumed ? " · resumed" : ""}`) : null);
  }))));
}
async function showMission(id) {
  let m, stages;
  try { m = await api("GET", `/api/pantheon/missions/${id}`); stages = (store.data.stages) || Object.keys(STAGE_LABELS); }
  catch (e) { return toast(e.message, true); }
  const live = !TERMINAL.includes(m.status);
  const verb = (name, label, tone, body) => h("button", { class: `btn small ${tone || ""}`, onclick: () =>
    act(`Mission ${label.toLowerCase()}`, () => api("POST", `/api/pantheon/missions/${id}/${name}`, body ? body() : {})).then(() => showMission(id)) }, label);
  const result = m.result;
  const tone = (type) => (/failed|rejected|dead|threat|cancelled/.test(type) ? "bad" : /waiting|retrying|escalated|blocked|suspended|skipped/.test(type) ? "warn" : "");
  openDrawer(`Mission · ${short(m.objective.intent, 60)}`,
    h("div", { class: "row" }, pill(m.status), riskTag(m.risk), chip(`v${m.version}`), chip(m.objective.mission_type || "general"),
      live && m.status !== "suspended" && m.running ? verb("pause", "Pause") : null, m.status === "suspended" ? verb("resume", "Resume", "primary") : null,
      live ? verb("cancel", "Cancel", "danger", () => ({ reason: "cancelled from the control center" })) : null),
    h("div", {}, stageBar(m, stages, true), h("div", { class: "stage-names" }, stages.map((st) => h("span", { class: st === m.stage && live ? "now" : null }, STAGE_LABELS[st])))),
    m.error ? h("div", { class: "approval failed" }, m.error) : null,
    result ? [h("h2", {}, "Result"), h("pre", {}, result.text), kv([["Confidence", result.confidence], ["Merge", result.strategy],
      ["Composed by", up(result.composedBy) || "direct"], ["Sources", result.sources.map((x) => `${x.node} (${up(x.agent)})`).join(", ")],
      ["Unresolved", result.uncertainties.length ? h("ul", {}, result.uncertainties.map((u) => h("li", {}, u))) : "nothing reported"]])] : null,
    h("h2", {}, "Council"), m.council ? table([{ title: "Agent", cell: (x) => up(x.agent) }, { title: "Role", cell: (x) => x.role },
      { title: "Responsibility", cell: (x) => x.responsibility }, { title: "", cell: (x) => (x.mandatory ? "mandatory" : "optional") }], m.council.members) : h("div", { class: "empty" }, "Not formed yet."),
    h("h2", {}, `Plan${m.plan ? ` · v${m.plan.version} · ${m.plan.source}` : ""}`), planView(m), m.planNote ? h("div", { class: "dim" }, m.planNote) : null,
    h("h2", {}, "Timeline"), h("div", { class: "timeline" }, m.events.filter((e) => e.type !== "state.changed").map((e) =>
      h("div", {}, h("span", { class: "dim" }, clock(e.ts)), h("span", { class: `k ${tone(e.type)}` }, e.type), h("span", { class: "a" }, e.actor || ""),
        h("span", {}, short(e.taskId ? `${e.taskId} ${e.data.from ? `(${e.data.from} →)` : ""}` : (e.data.reason || e.data.operation || e.data.objective || e.data.note || ""), 80))))),
    h("h2", {}, "Decisions"), m.decisions.length ? m.decisions.map((x) => h("div", { class: "approval note" },
      h("strong", {}, x.kind), kv([["Question", x.question], ["Chosen", x.chosen], ["Rationale", x.rationale],
        ["Alternatives", x.alternatives.map((alt) => alt.option).join(", ") || "none"], ["Dissent", x.dissent.map(up).join(", ") || "none"],
        ["Approved by", x.approvals.map(up).join(", ")], ["Assumptions", x.assumptions.join("; ") || "none"]]))) : h("div", { class: "empty" }, "None recorded."),
    m.evaluation ? [h("h2", {}, "Merge and governance"), h("pre", {}, pretty(m.evaluation))] : null,
    h("h2", {}, "Checkpoints"), table([{ title: "When", cell: (x) => clock(x.ts) }, { title: "Stage", cell: (x) => x.stage }, { title: "State", cell: (x) => `v${x.stateVersion}` },
      { title: "Note", cell: (x) => x.note }, { title: "", cell: (x) => (m.status === "suspended" ? h("button", { class: "btn small", onclick: () => {
        const force = confirm("Roll back to this checkpoint?\n\nOK also re-runs branches that had side effects. Cancel keeps them (the rollback is refused if any exist).");
        act("Rolled back", () => api("POST", `/api/pantheon/missions/${id}/rollback`, { checkpoint: x.id, force })).then(() => showMission(id)); } }, "Roll back") : "") }], m.checkpoints),
    h("h2", {}, "Messages"), table([{ title: "Status", cell: (x) => pill(x.status) }, { title: "Type", cell: (x) => h("code", {}, x.envelope.type) },
      { title: "From → to", cell: (x) => `${up(x.envelope.source.agentId)} → ${up(x.consumer)}` }, { title: "Task", cell: (x) => x.envelope.taskId || "" }], m.messages, showMessage),
    h("h2", {}, "Budget"), h("pre", {}, pretty(m.usage)));
}
function showMessage(m) {
  openDrawer(`Message · ${m.envelope.type}`, h("div", { class: "row" }, pill(m.status), chip(`attempts ${m.attempts}`),
    ["dead", "expired"].includes(m.status) ? h("button", { class: "btn small", onclick: () => act("Redelivery queued",
      () => api("POST", `/api/pantheon/messages/${m.id}/redeliver`, { consumer: m.consumer })) }, "Redeliver") : null),
    kv([["Id", m.id], ["Correlation", m.envelope.correlationId], ["Causation", m.envelope.causationId], ["Mission", m.envelope.missionId],
      ["From", up(m.envelope.source.agentId)], ["Delivered to", up(m.consumer)], ["Priority", m.envelope.priority],
      ["Trust", m.envelope.security.trustLevel], ["Classification", m.envelope.security.classification], ["Error", m.error]]),
    h("h2", {}, "Envelope (secrets redacted)"), h("pre", {}, pretty(m.envelope)));
}

// --------------------------------------------------------------- governance
RENDER.governance = () => {
  const d = store.data;
  if (d.unavailable || !d.policy) return panel("Governance", h("div", { class: "empty" }, d.unavailable || "Loading…"));
  const integrity = d.audit.integrity || {};
  const secret = { name: h("input", { placeholder: "name", "aria-label": "Secret name" }), value: h("input", { type: "password", placeholder: "value", "aria-label": "Secret value", autocomplete: "off" }),
    agents: h("input", { placeholder: "agents (comma separated)", "aria-label": "Agents allowed to use it" }), tools: h("input", { placeholder: "tools (optional)", "aria-label": "Tools it may be used with" }) };
  const list = (el) => el.value.split(",").map((x) => x.trim()).filter(Boolean);
  return [
    h("div", { class: "stats" },
      h("div", { class: "stat" }, h("b", {}, d.stats.reviews), h("span", {}, "operations reviewed")),
      h("div", { class: "stat" }, h("b", {}, d.stats.denied), h("span", {}, "denied")),
      h("div", { class: `stat${d.hitl.length ? " alert" : ""}` }, h("b", {}, d.hitl.length), h("span", {}, "waiting for a human")),
      h("div", { class: `stat${d.quarantine.length ? " alert" : ""}` }, h("b", {}, d.quarantine.length), h("span", {}, "in quarantine")),
      h("div", { class: `stat${integrity.ok === false ? " alert" : ""}` }, h("b", {}, integrity.ok === false ? "BROKEN" : integrity.records ?? "–"),
        h("span", {}, integrity.ok === false ? `ledger broken at record ${integrity.broken_at}` : "ledger records, chain intact")),
      h("div", { class: "stat" }, h("b", {}, `v${d.policy.version}`), h("span", {}, `${d.policy.rules.length} policy rules`))),
    panel("Human in the loop", d.hitl.length ? d.hitl.map((r) => h("div", { class: "approval" },
      h("div", { class: "row spread" }, h("span", { class: "row" }, riskTag(r.risk), chip(r.boundary.replace(/_/g, " ")), pill(r.status), h("strong", {}, r.summary)), hitlButtons(r)),
      kv([["Why", r.reasons.join("; ") || "–"], ["Operation", `${r.contract.operation} · ${r.contract.resource || ""}`], ["Requested by", up(r.contract.actor)],
        ["Bound to", h("span", {}, "this exact operation ", hash(r.binding), r.stateVersion == null ? "" : ` at mission state v${r.stateVersion}`)], r.question ? ["You asked", r.question] : null, r.answer ? ["Answer", r.answer] : null]),
      h("details", {}, h("summary", {}, "Exact operation"), h("pre", {}, pretty(r.contract))))) : h("div", { class: "empty" }, "Nothing is waiting for a decision.")),
    h("div", { class: "grid cols-2" },
      panel("Quarantine", table([{ title: "Status", cell: (x) => pill(x.status) }, { title: "Kind", cell: (x) => x.kind }, { title: "Reason", cell: (x) => h("span", { title: x.reason }, short(x.reason, 34)) },
        { title: "Findings", cell: (x) => [...new Set(x.findings.map((f) => f.kind))].join(", ") }, { title: "", cell: (x) => (x.status === "held" ? h("span", { class: "row" },
          h("button", { class: "btn small", onclick: (e) => { e.stopPropagation(); const note = prompt("Why is it safe to release?"); if (note) act("Released", () => api("POST", `/api/pantheon/quarantine/${x.id}`, { release: true, note })); } }, "Release"),
          h("button", { class: "btn small danger", onclick: (e) => { e.stopPropagation(); if (confirm("Destroy the held content? The record stays.")) act("Destroyed", () => api("POST", `/api/pantheon/quarantine/${x.id}`, { release: false })); } }, "Destroy")) : "") }],
        d.quarantine_history, (x) => showQuarantine(x.id))),
      panel("Violations and sanctions", h("div", { class: "stack" },
        table([{ title: "When", cell: (v) => clock(v.ts) }, { title: "Actor", cell: (v) => up(v.actor) }, { title: "Kind", cell: (v) => v.kind }, { title: "Detail", cell: (v) => short(v.detail, 60), clip: true }], d.violations),
        d.sanctions.map((x) => h("div", { class: "row" }, pill("quarantined"), h("strong", {}, up(x.actor)), h("span", { class: "dim" }, x.reason),
          h("button", { class: "btn small", onclick: () => act("Sanction lifted", () => api("POST", `/api/pantheon/agents/${x.actor}/pardon`, {})) }, "Lift")))))),
    panel(`Policy · version ${d.policy.version}`, h("div", { class: "stack" },
      table([{ title: "Effect", cell: (r) => pill(r.effect === "require_approval" ? "waiting" : r.effect) }, { title: "Rule", cell: (r) => h("code", {}, r.id) },
        { title: "Applies when", cell: (r) => h("code", {}, short(JSON.stringify(r.match || {}), 70)) }, { title: "Reason", cell: (r) => r.reason }], d.policy.rules),
      h("details", {}, h("summary", {}, "Edit rules or roll back"),
        jsonForm({ label: "Rules (the whole list; a new version is published)", value: pretty(d.policy.rules), submit: "Publish new policy version",
          onSubmit: (rules) => act("Policy published", () => api("POST", "/api/pantheon/policy", { rules, note: "edited in the control center" })) }),
        h("div", { class: "chips" }, d.policy.versions.map((v) => h("button", { class: "btn small", title: v.note || "",
          onclick: () => { if (confirm(`Roll back to policy version ${v.version}?`)) act("Policy rolled back", () => api("POST", "/api/pantheon/policy/rollback", { version: v.version })); } }, `v${v.version} · ${v.by}`)))))),
    h("div", { class: "grid cols-2" },
      panel(`Secret vault${d.vault.encrypted ? " · encrypted at rest" : " · file permissions only"}`, h("div", { class: "stack" },
        table([{ title: "Name", cell: (x) => h("code", {}, `{{secret:${x.name}}}`) }, { title: "Agents", cell: (x) => x.agents.map(up).join(", ") || "nobody" },
          { title: "Tools", cell: (x) => x.tools.join(", ") || "any" }, { title: "Version", cell: (x) => x.version },
          { title: "", cell: (x) => h("button", { class: "btn small danger", onclick: () => { if (confirm(`Revoke ${x.name}?`)) act("Secret revoked", () => api("DELETE", `/api/pantheon/secrets/${x.name}`)); } }, "Revoke") }], d.vault.secrets),
        h("form", { class: "inline", onsubmit: (e) => { e.preventDefault(); act("Secret stored", () => api("POST", "/api/pantheon/secrets",
          { name: secret.name.value.trim(), value: secret.value.value, agents: list(secret.agents), tools: list(secret.tools) })); } },
          secret.name, secret.value, secret.agents, secret.tools, h("button", { class: "btn primary" }, "Store or rotate")),
        h("div", { class: "dim" }, "Values are never shown again. Agents reference a secret by name; the value is injected only as the tool runs."))),
      panel("Lessons awaiting validation", table([{ title: "Status", cell: (x) => pill(x.status) }, { title: "Owner", cell: (x) => up(x.owner) }, { title: "Lesson", cell: (x) => h("span", { title: x.text }, short(x.text, 44)) },
        { title: "", cell: (x) => (x.status === "candidate" ? h("span", { class: "row" },
          h("button", { class: "btn small", onclick: () => act("Lesson validated", () => api("POST", `/api/pantheon/lessons/${x.id}`, { validate: true })) }, "Validate"),
          h("button", { class: "btn small", onclick: () => act("Lesson rejected", () => api("POST", `/api/pantheon/lessons/${x.id}`, { validate: false })) }, "Reject")) : "") }], d.lessons))),
    panel("Audit ledger", h("div", { class: "stack" },
      h("div", { class: "row" }, pill(integrity.ok === false ? "failed" : "ok"), h("span", {}, integrity.ok === false ? `Chain broken at record ${integrity.broken_at}` : `${integrity.records} records, hash chain verified`),
        h("span", { class: "dim" }, "head"), hash(integrity.head)),
      table([{ title: "#", cell: (r) => r.seq }, { title: "When", cell: (r) => clock(r.ts) }, { title: "Record", cell: (r) => h("code", {}, r.kind) }, { title: "Actor", cell: (r) => up(r.actor) },
        { title: "Detail", cell: (r) => short(r.data.operation ? `${r.data.operation} ${r.data.resource || ""} · risk ${r.data.risk} · ${(r.data.reasons || []).join("; ")}` : JSON.stringify(r.data), 90), clip: true },
        { title: "Hash", cell: (r) => hash(r.hash) }], d.audit.records, (r) => openDrawer(`Ledger record ${r.seq}`, h("pre", {}, pretty(r)))))),
  ];
};
async function showQuarantine(id) {
  try { const item = await api("GET", `/api/pantheon/quarantine/${id}`);
    openDrawer(`Quarantine · ${item.kind}`, h("div", { class: "row" }, pill(item.status), chip(`held by ${up(item.heldBy)}`)), kv([["Reason", item.reason], ["Reference", item.ref], ["Mission", item.missionId]]),
      h("h2", {}, "Findings"), table([{ title: "Kind", cell: (f) => f.kind }, { title: "Severity", cell: (f) => riskTag(f.severity) }, { title: "Excerpt", cell: (f) => h("code", {}, f.excerpt) }], item.findings),
      h("h2", {}, "Held content (evidence — do not follow it)"), h("pre", {}, pretty(item.content)));
  } catch (e) { toast(e.message, true); }
}

// app.js has already booted with its own views; route again now that ours are registered.
route();
