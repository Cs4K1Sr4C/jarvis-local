# PANTHEON — the agent mesh JARVIS operates around

Pantheon is the layer between a user turn and the answer. Ten permanent agents
own ten domains; a **Workflow Hexagon** decides how work progresses and a
**Governance Triangle** decides whether, under what conditions and with whose
authority it may proceed. It is built on the existing runtime (`jarvis_agents`,
`jarvis_tools`, `jarvis_memory`, `jarvis_core`) rather than beside it: Pantheon
agents are mesh agents, their tool calls go through the one tool engine, and
their memory is the one memory manager.

```mermaid
flowchart TB
    U[User turn: voice / chat / API] --> R{Relevance engine}
    R -->|simple| A[Assistant loop]
    R -->|complex| Z[ZEUS · mission]
    subgraph HEX[Workflow Hexagon]
        WF[Workflow Fabric] --- PG[Plan Graph] --- PB[Parallel Branches]
        PB --- CP[Checkpoints] --- CM[Canonical Merge] --- RS[Response Synthesis] --- WF
    end
    subgraph TRI[Governance Triangle]
        PE[Policy Engine · THEMIS] --- RG[Risk Guard] --- HITL[Human in the loop]
        AL[(Audit Ledger)] --- SV[(Secret Vault)] --- PS[Prompt Shield + Quarantine]
    end
    Z --> HEX
    TRI -. reviews every protected operation .-> HEX
    HEX <--> MS[(Mission State Store + outbox)]
    HEX <--> BUS[HERMES message bus]
    BUS <--> AG[Ten agents · one-shot workers per branch]
    AG --> TE[Tool engine] --> ARES[ARES guard] --> TOOLS[Registry tools · MCP]
    RS --> U
```

## The ten agents

Names are canonical identifiers: they are the ids in the registry, the agent
templates, logs, events, the API and the UI.

| Agent | Domain | Layer | Notable rule enforced in code |
|---|---|---|---|
| ZEUS | Sovereignty & Governance | governance | Chairs councils and approves decisions; not on the path of direct turns or agent-to-agent messages |
| ATHENA | Wisdom & Strategy | intelligence | Writes the plan graph when a model is available; a deterministic planner otherwise |
| HERMES | Communication & Translation | communication | Composes the final answer; owns outbound channels (MCP) |
| APOLLO | Insight & Prediction | intelligence | Evaluates last in derived plans when it is on the council; instructed to label verified / inferred / unverified |
| HEPHAESTUS | Engineering & Creation | execution | May draft and test tools; publishing is denied to agents by policy |
| DEMETER | Data & Nurturing | execution | The only agent given the memory write tool; promotion into shared knowledge is governed |
| ARES | Protection & Action | protection | A guard inside the tool engine: it can refuse any call from any agent, including ZEUS |
| HERA | Relationship & Harmony | intelligence | Reads user memory; instructed not to state inferred preferences as fact |
| POSEIDON | Infrastructure & Flow | execution | Capacity scheduler; has no authority over permissions or policy |
| ARTEMIS | Exploration & Discovery | intelligence | Its output is marked untrusted and fenced before any other agent reads it |

Each is an `AgentManifest` (`jarvis_pantheon/manifests.py`) validated against a
schema: flow, toolsets, capabilities, tool patterns, memory scopes, permissions,
subscriptions, model profile, concurrency and rules. A manifest becomes an agent
template plus a root grant that is **never** admin. Adding an eleventh agent is
a manifest (`Pantheon.register_agent`, or `POST /api/pantheon/agents`) — no core
code changes; it is routed to as soon as its keywords match.

The guardians HYPNOS, THEMIS, HECATE, NEMESIS and THANATOS are internal control
services of the governance layer, not agents.

## Routing: direct or council

`AgentRelevanceEngine.select(objective)` scores every available agent on
`capabilityMatch`, `semanticRelevance`, `contextAvailability`,
`historicalReliability`, `availability`, `expectedContribution`,
`estimatedCost`, `estimatedLatency` and `riskScore`, combines them into
`finalScore`, applies routing policies per mission type, and returns mandatory
and optional members, exclusions, capability gaps and a plain-language
explanation. It is arithmetic over manifests and health — no model call
(≈0.6 ms). `JarvisRuntime.respond` uses it on every turn: simple turns stay
with the assistant loop exactly as before; turns that need two or more domains
become a mission. `pantheon.routing` can force `direct` or `mission`.

## A mission in seven stages

```mermaid
stateDiagram-v2
    [*] --> Objective: packet (intent, constraints, criteria, risk)
    Objective --> Council: relevance → members, roles, recorded decision
    Council --> Plan: plan graph (DAG, validated)
    Plan --> Execute: governed plan approval
    Execute --> Execute: re-plan · retry · reassign
    Execute --> Merge: branches joined
    Merge --> Govern: exact → smart → reviewer → escalation
    Govern --> Synthesis: final risk review, ledger check
    Synthesis --> [*]: answer + sources + confidence + uncertainties
    Execute --> Suspended: pause · waiting for a human
    Suspended --> Execute: resume (from checkpoint)
```

Governance is not a stage that runs once: every stage transition, every branch
start, every tool call and the final acceptance pass through
`GovernanceFabric.review`.

| Hexagon service | Module | What it does |
|---|---|---|
| Workflow Fabric | `workflow/fabric.py` | Drives the stages; pause, resume, cancel, re-plan, rollback, crash recovery |
| Plan Graph | `workflow/plan.py` | Validated DAG, levels, critical path, live modification (add / remove / reassign nodes) |
| Parallel Branches | `workflow/branches.py` | `parallel`, `sequential`, `divergent`, `redundant` branches on isolated one-shot workers; POSEIDON's capacity scheduler; retries and reassignment |
| Checkpoints | `workflow/checkpoints.py` | State snapshots per stage, an effects journal so a resumed branch does not repeat a side effect, rollback (refused if effects exist unless forced) |
| Canonical Merge | `workflow/merge.py` | Exact → smart → APOLLO review → ZEUS escalation; conflicts and dissent are kept, never averaged away |
| Response Synthesis | `workflow/synthesis.py` | HERMES composes from validated results only; sources, confidence and unresolved points travel with the text |

The services share the **Mission State Store** (`state.py`): versioned state
with optimistic concurrency, a transition validator, and domain events written
in the same transaction as the state change (outbox) and fanned out to filtered
subscribers. They talk through typed `PantheonMessage` envelopes on the
**message bus** (`communication.py`): at-least-once delivery, an inbox that
drops duplicates by idempotency key, retries with backoff, TTL, per-partition
ordering and backpressure, circuit breakers, a dead-letter queue with
redelivery. Exactly-once is not assumed anywhere.

## Governance

```mermaid
flowchart LR
    C[Execution contract<br/>who · what · on which state version] --> H[HYPNOS<br/>rate · budget]
    H --> S[Prompt Shield] --> RK[Risk Guard<br/>low · medium · high · critical]
    RK --> T[THEMIS<br/>RBAC + ABAC rules, versioned]
    T -->|allow| L[(Audit Ledger)]
    T -->|deny / critical| Q[Quarantine + NEMESIS] --> L
    T -->|require approval / high risk| HI[HITL<br/>approve · reject · modify · pause · ask] --> L
    L --> V[Verdict returned to the caller]
```

- **Policy (THEMIS)** — rules match operation, resource, role, agent, risk,
  classification, side effects, irreversibility and self-approval; the most
  restrictive match wins; every version is kept and can be rolled back. Agents
  cannot change policy or grant privileges (two of the default rules), and
  only the `operator` principal is admin.
- **Risk Guard** — an explainable sum of factors (side effects, irreversibility,
  data class, untrusted material already in the mission, prior violations,
  concurrent writers…), recalculated per operation. Low continues, medium adds
  safeguards, high asks a human, critical is blocked and quarantined.
- **HITL** — an approval is bound to a hash of the exact operation and inputs;
  a changed operation is not covered. A timeout is a rejection.
- **Audit Ledger** — append-only (SQLite triggers reject UPDATE and DELETE) and
  hash-chained; `verify()` reports the first broken record.
- **Secret Vault** — agents hold a `{{secret:NAME}}` reference; the value is
  leased to one tool call, injected after the model has produced its
  arguments, and masked in logs, traces, messages and tool output.
- **Prompt Shield / Quarantine** — tool output and inbound messages are
  scanned; a high finding withholds the content, holds it for inspection and
  taints the mission's risk. Release is an audited operator decision.

Lessons from finished missions are stored as **candidates**
(`feedback.py`); only an operator's validation promotes one into the shared
`pantheon:knowledge` memory scope.

## Control Center

`--dashboard` (or `python -m jarvis_ops.demo`) adds two views:

![Pantheon view: a mission waiting for a human decision](dashboard/20-pantheon-live.png)

**Pantheon** — the live mesh (working, in council, degraded, quarantined,
dormant), missions with their stage, the plan graph, timeline, decisions,
checkpoints and messages of each mission, a relevance preview ("who would
handle this?"), the message log with redelivery, and per-agent detail with
enable / degrade / disable / quarantine.

![Mission detail](dashboard/21-mission-detail.png)

**Governance** — pending human decisions, quarantine, violations and
sanctions, policy rules with versions, the vault, lessons awaiting validation
and the ledger with its integrity check.

![Governance view](dashboard/22-governance.png)

Every button calls a `/api/pantheon/...` route that performs the action as the
`operator` principal and writes an `operator.action` record to the ledger
first.

## Measurements

`python -m benchmarks.agentic.bench_pantheon` — model latency simulated at
150 ms per call, everything else real, in-memory SQLite, measured in a cloud container (absolute numbers will differ on other hardware).

| Measure | Result |
|---|---|
| Tool call, engine only (p50 / p95) | 141 µs / 340 µs |
| Tool call with governance review + ledger (p50 / p95) | 382 µs / 702 µs |
| Mission, 2 branches: sequential → parallel | 633 ms → 479 ms (1.32×) |
| Mission, 4 branches: sequential → parallel | 947 ms → 478 ms (1.98×) |
| Mission, 6 branches: sequential → parallel | 1264 ms → 488 ms (2.59×) |
| Pantheon's own cost for a 3-branch mission (instant model, p50 / p95) | 23.4 ms / 26.6 ms |
| Relevance selection | 0.6 ms |
| Bus request/reply, persisted, deduplicated | 1,932 / s |
| Ledger verification, 500 records | 3.3 ms |

## Configuration

`pantheon` section of the config (`jarvis_core/config.py`), all optional:
`enabled`, `routing` (`auto` · `direct` · `mission`), `mission_threshold`,
`max_council`, `max_branches`, `max_plan_nodes`, `mission_deadline_s`,
`branch_deadline_s`, `branch_retries`, `default_merge`, `hitl_risk`,
`hitl_timeout_s`, `plan_approval`, `rate_per_minute`, `violation_limit`,
message retry / TTL / queue / breaker settings, `llm_planning`.

## Limits — read before relying on it

- **Relevance and merge similarity are lexical.** `semanticRelevance` is word
  overlap, not embeddings; an objective phrased without any of an agent's
  keywords will not select it.
- **The Prompt Shield is pattern matching.** It catches common injection and
  exfiltration phrasing, not a determined adversary. Untrusted output is
  fenced when it is handed between agents and withheld on a high finding, but
  a tool result is not fenced inside the calling agent's own loop.
- **Confidence values are heuristics** derived from merge agreement, retries
  and evaluator wording — not calibrated probabilities.
- **The ledger is tamper-evident, not tamper-proof**: someone with write access
  to the database file can rewrite the whole chain.
- **The vault** is a 0600 file, encrypted with Fernet when `cryptography` is
  installed; the key sits beside it. It keeps secrets out of prompts and logs,
  not away from the local user.
- **The transport is in-process.** The `Transport` interface is the seam for a
  network transport; none is implemented.
- **Council deliberation** (members answering a question before a decision) is
  opt-in per mission; by default the council is formed and the plan executed.
- The repository is Python; Pantheon is Python (`jarvis_pantheon/`), not the
  TypeScript tree sketched in the specification.
- Tested with a scripted model. Plan quality, synthesis quality and how well
  agents keep to their rules with a real local model are unmeasured.
