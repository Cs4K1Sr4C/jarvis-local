# Local AI: hardware, models, runtimes

`jarvis_ai` turns local models into managed resources. Everything that needs
inference — the assistant, the ten Pantheon agents, memory, speech — asks one
gateway through one typed contract; nothing else touches a runtime, a GPU or a
model file.

```mermaid
flowchart LR
  subgraph callers [Callers]
    A[Assistant loop] --- P[Pantheon agents] --- M[Memory / RAG] --- S[Speech pipeline]
  end
  callers -->|"@agent/athena · @workload/asr · model id"| G[InferenceGateway]
  G --> R[ModelRouter<br/>assignments · profile · fit]
  G --> POL[LocalExecutionPolicy<br/>offline-strict · endpoints]
  G --> RM[GPUResourceManager<br/>plan · load · evict · queue]
  RM --> HW[HardwareMonitor<br/>nvidia-smi / NVML]
  R --> REG[(ModelRegistry<br/>manifests · lifecycle · revisions)]
  G --> PR{{Providers}}
  PR --> O[Ollama] & V[OpenAI-compatible<br/>vLLM · llama.cpp · TensorRT-LLM/Triton front end] & W[faster-whisper] & PI[Piper]
  G -.->|ai.inference, no prompt or output| L[(Audit ledger)]
  POL -.->|ai.security.blocked, actor ARES| L
```

| Piece | File | Responsibility |
|---|---|---|
| Contracts | `jarvis_ai/contracts.py` | Manifest, lifecycle and its legal transitions, provider interfaces, error types. Versioned (`CONTRACT_VERSION`). |
| Hardware | `hardware.py` | Detection (nvidia-smi, NVML when importable), per-GPU profile, continuous monitoring, pressure flags. |
| Discovery | `discovery.py` | Header-only scanning of GGUF, safetensors, ONNX, TensorRT engines, Piper voices, faster-whisper directories. Never loads or executes a file; pickle-based formats are quarantined. |
| Registry | `registry.py` | Manifests, aliases, duplicates (by SHA-256), revisions with rollback, integrity checks. |
| Resources | `resources.py` | Memory estimate (weights + KV cache + overhead for the configured context), placement, admission queue, eviction with minimum residency, out-of-memory recovery. |
| Routing | `routing.py` | Workload and per-agent assignments, routing profiles, escalation by validation. |
| Gateway | `gateway.py` | The one entry point: generate, stream, embed, rerank, transcribe, synthesize, describe, generate image; cancellation; fallback among local candidates. |
| Policy | `security.py` | Offline-strict, endpoint locality, approved sources for acquisition. |
| Modalities | `speech.py`, `multimodal.py`, `rag.py`, `bench.py` | Local ASR/TTS and interaction profiles, vision and image generation, document retrieval, reproducible benchmarks. |
| Control | `jarvis_ops/ai_api.py`, `static/localai.js` | Operator API and the Local AI view. |

## Model lifecycle

```mermaid
stateDiagram-v2
  [*] --> discovered: scan / sync / manual
  discovered --> validated: header + checksum
  validated --> registered
  registered --> available
  available --> loading: first request or operator
  loading --> loaded
  loaded --> executing
  executing --> idle
  idle --> executing
  idle --> unloading: idle timeout / eviction / operator
  unloading --> available
  loading --> failed: runtime error / out of memory
  discovered --> quarantined: unsafe format / checksum mismatch
  available --> quarantined: operator or ARES
  available --> deprecated
  available --> unavailable: files gone / runtime down
```

A model is not assumed to fit because its file is smaller than free VRAM. The
plan adds KV cache for the configured context and concurrency, runtime
overhead and a reserve; after a load the measured figure replaces the estimate.
The dashboard labels every memory and speed number as *estimated* or *measured*.

## One request

```mermaid
sequenceDiagram
  participant A as ATHENA (agent loop)
  participant G as Gateway
  participant R as Router
  participant P as Policy
  participant RM as Resource manager
  participant X as Runtime
  A->>G: chat(model="@agent/athena", context)
  G->>R: route(agent, workload, profile)
  R-->>G: candidates in order, with reasons
  loop until one answers
    G->>P: may this model/endpoint be used?
    P-->>G: allowed, or refused (recorded)
    G->>RM: acquire(model)
    RM-->>G: slot (after load, queue or eviction)
    G->>X: stream
    X-->>A: chunks, tagged with the model that answered
  end
  G->>G: stats + audit (no prompt, no output)
```

A fallback happens only before the first output chunk, and only to another
*local* candidate. Escalation to a stronger model is triggered by checks on the
answer (empty, truncated, malformed tool call, failed validator) — never by the
model's own statement of confidence.

## Offline-strict

```mermaid
flowchart TD
  Q[Request] --> K{Model registered<br/>and not quarantined?}
  K -- no --> X[Refuse · record · try next local candidate]
  K -- yes --> E{Runtime endpoint<br/>on this machine?}
  E -- no --> X
  E -- yes --> RUN[Run locally]
  X --> N{Any candidate left?}
  N -- yes --> K
  N -- no --> F[OfflineViolation — the caller gets an error,<br/>nothing is forwarded anywhere]
```

In this mode tools that can reach the network (and all MCP tools) are refused
by a guard in the tool engine, model acquisition is off, and remote runtimes
cannot be registered. Without offline-strict, endpoints outside this machine
are still refused unless `ai.allow_external` is set. That includes a remote
`OLLAMA_HOST`, which used to work without a setting.

## Configuration

`config.json`, section `ai` (all optional):

| Key | Default | Meaning |
|---|---|---|
| `offline_strict` | `false` | Fail closed as above. Also switchable at run time by the operator. |
| `allow_external` | `false` | Permit runtime endpoints that are not on this machine. |
| `model_dirs` | `<home>/models` | Directories scanned for model files. |
| `profile` | `balanced` | `performance`, `quality`, `balanced`, `memory_constrained`. |
| `vram_reserve_mb` | `512` | Never planned into. |
| `idle_unload_s` / `min_residency_s` | `600` / `60` | Unload idle models; never evict one loaded more recently than the residency time. |
| `max_loaded_models`, `default_concurrency`, `max_queue` | `4`, `2`, `64` | Admission limits. |
| `allow_downloads`, `approved_sources` | `false`, `[]` | Acquisition is a separate, explicit operator action with a required SHA-256. |
| `allow_launch`, `launchers` | `false` | Whether the dashboard may start runtime processes, and which programs. |

Assignments (which model each workload and each agent uses), runtimes and voice
interaction profiles are stored in the database, versioned, and edited from the
Local AI view or `/api/ai/...`. Agents refer to `@agent/<id>`; the table decides
what that resolves to, so no agent has a model name in its code.

## Operating it

`python -m jarvis_ops.demo` opens the dashboard with a *simulated* GPU and a
loopback stand-in for an inference server, so every control can be tried
without hardware. With real hardware: start your runtime (for example
`vllm serve …` or `llama-server -m …`), register its URL under **Runtimes**,
press **Sync models**, then assign models under **Model configuration**.

`python -m benchmarks.agentic.bench_local_ai` measures the platform itself
(gateway overhead, routing, scanning, admission) with stub models.

## Limits

- Adapters were developed against protocol-level stand-ins. They have not been
  run against a physical NVIDIA GPU, vLLM, llama.cpp, TensorRT-LLM, Triton,
  faster-whisper or Piper in this repository's test environment.
- TensorRT-LLM and Triton are reached through their OpenAI-compatible front
  ends; there is no native gRPC/KServe adapter.
- Memory planning covers models whose files are known. A model served by an
  external runtime is "held by its runtime": its memory is observed on the GPU
  as a whole, not attributed or evicted.
- Runtime isolation is process isolation (separate server processes on
  loopback); there is no container or user separation.
- Barge-in needs headphones or echo cancellation and is off by default. The
  wake word is matched on the transcript, not acoustically.
- Video analysis samples frames with `ffmpeg` when it is installed. Video
  generation, 3D generation and knowledge-graph retrieval are not implemented;
  the manifest categories exist so such models can be registered.
- Changing the embedding model takes effect at the next start and does not
  re-embed existing memories.
