# JARVIS agentic runtime — architecture

JARVIS started as a single-turn voice assistant (speech → Ollama → speech). The
runtime described here sits between the transcript and the reply. Everything is
plain Python (stdlib + numpy), stored in one SQLite file under `~/.jarvis`, and
shares one execution path: there is exactly one tool engine, one scheduler, one
event bus and one tracer.

```mermaid
flowchart TB
  subgraph IO[Voice and UI]
    STT[jarvis_stt] --> RT
    RT --> SP[jarvis_speech pipeline] --> TTS[jarvis_tts]
    DASH[jarvis_ops dashboard] <-->|token-gated HTTP + SSE| API[ControlAPI]
  end
  subgraph Runtime[JarvisRuntime]
    RT[respond] --> TASKS[TaskExecutionManager]
    TASKS --> LOOP[AgentLoop]
    LOOP --> LLM[LLM client]
    LOOP --> ENG[ToolExecutionEngine]
    ENG --> POL[PolicyEngine + approvals]
    ENG --> SCHED[Parallel scheduler]
    SCHED --> BUILTIN[Built-in tools]
    SCHED --> FORGED[Forged tools -> sandbox subprocess]
    SCHED --> MCP[MCP servers]
    SCHED --> MESH[delegate_task -> child agents]
    LOOP --> MEM[MemoryContext]
    WF[WorkflowExecutionEngine] --> ENG
    CTRL[MeshController] --> TASKS & WF & ENG
  end
  API --> CTRL
  ENG & TASKS & WF & MEM --> BUS[(EventBus + traces)]
  BUS --> API
  Runtime --> DB[(SQLite)]
```

## Packages

| Package | Responsibility |
|---|---|
| `jarvis_core` | Config, errors, SQLite, event bus, tracing/metrics, redaction, principals and policy |
| `jarvis_tools` | Tool contracts, registry, execution engine, parallel scheduler, fusion, sandbox, tool forge |
| `jarvis_mcp` | JSON-RPC client, server manager, health, MCP tools surfaced through the tool registry |
| `jarvis_agents` | Agent loop, reasoning strategies, templates, mesh, delegation, tasks, workflows, controller |
| `jarvis_memory` | Thread history, hierarchical summaries, hybrid search, scoped long-term memory, retention |
| `jarvis_speech` | Sentence chunking, emotion estimate, prosody planning, voice profiles, DSP, pipeline |
| `jarvis_pantheon` | The ten-agent mesh: manifests, relevance routing, message bus, mission state, workflow hexagon, governance triangle — see [pantheon.md](pantheon.md) |
| `jarvis_ai` | Local AI: hardware, model registry, GPU resource manager, router, inference gateway and runtime adapters, local speech/vision/retrieval, benchmarks — see [local-ai.md](local-ai.md) |
| `jarvis_ops` | Control API, local HTTP server, dashboard and Pantheon Control Center, scripted demo |

## One turn

```mermaid
sequenceDiagram
  participant U as User
  participant R as Runtime
  participant L as Agent loop
  participant E as Tool engine
  participant C as Child agents
  U->>R: transcript
  R->>L: task for the root agent (memory context attached)
  L->>E: batch of tool calls
  par independent calls
    E->>E: policy -> approval -> schedule -> execute
  and delegation
    E->>C: delegate_task (own grants, own budget)
    C-->>E: distilled result
  end
  E-->>L: fused results
  L-->>R: streamed reply
  R-->>U: sentence chunks -> prosody -> audio
```

## Authority

Two principals exist at start: `jarvis` (the assistant) and `operator` (the human
at the dashboard). Grants are default-deny. A child agent receives the
intersection of its template and what its parent may give; a tool call is checked
against the whole ancestor chain, and `admin` is never delegated. Forged tools run
in a separate subprocess with resource limits and must be tested and published by
the operator before any agent can call them. Tools that require approval are
denied when no operator is connected.

## Controls

`MeshController.act(action, target)` is the single entry for Observe, Watch, Wait,
Stop, Suspend, Resume, Retry, Analyze, Fuse, Pipe and Distill at eight levels
(mesh, agent, group, task, process, invocation, MCP server, result). A control
that has no real implementation at a level raises `unsupported_control`; the
dashboard reads the same matrix and only offers what the server supports.

## Limits

- The sandbox is a resource-limited subprocess, not a container; treat it as
  defence in depth, not a hard boundary against hostile code.
- The default embedder is a hashing embedder (lexical). A semantic embedder is
  used only when Ollama serves one.
- Emotion estimation is a small English lexicon; it shapes prosody, nothing else.
