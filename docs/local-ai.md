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
  PR --> O[Ollama] & V[OpenAI-compatible<br/>vLLM · llama.cpp · TensorRT-LLM front end] & T[Triton KServe v2] & OX[ONNX Runtime] & TF[Transformers] & W[faster-whisper] & PI[Piper]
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
| Modalities | `speech.py`, `multimodal.py`, `rag.py`, `bench.py` | Local ASR/TTS and interaction profiles, vision, image generation, audio understanding, video timelines, document retrieval, reproducible benchmarks. |
| Knowledge graph | `graph.py` | Entities and relations extracted from ingested documents, stored in SQLite under the same memory scopes, queried over one or more hops. |
| Spatial | `spatial.py` | Mesh measurement (OBJ, STL, glTF/GLB), Three.js scene analysis, parametric configuration checks. |
| In-process adapters | `providers/onnx.py`, `providers/transformers.py` | ONNX Runtime (embeddings, reranking, classification, speaker embeddings; CUDA or TensorRT execution providers when present) and Hugging Face Transformers (generation and embeddings from safetensors directories). |
| Speakers | `speakers.py` | Who spoke when, and identification of enrolled voices with recorded consent. |
| Documents and text | `documents.py` | Text from PDF, Office, OpenDocument, HTML, e-mail and image files; translation, summarisation, classification and schema-validated extraction. |
| Triton | `providers/triton.py` | Native KServe v2 HTTP adapter: generate stream, repository load/unload, statistics, embeddings through `/infer`. |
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

## Knowledge, media and 3D

**Knowledge graph.** Ingesting a document also extracts entities and the
relations between them. The default extractor is a pattern matcher that needs
no model; `graph: "model"` asks the model assigned to the `extraction`
workload and falls back to the pattern matcher when the answer does not
validate. Retrieval adds the facts reached from the entities in the question
(`hops`, default 1) and the passages those facts came from. Graph facts are
handed to the model inside a block marked untrusted, like retrieved passages.

**Embedding model.** Retrieval uses a model only when the `embedding` workload
is assigned; otherwise it uses the built-in hashing embedder. After changing
the assignment, **Rebuild index** (`POST /api/ai/reindex`) switches the
embedder and re-embeds without a restart.

**Triton.** Register a runtime with backend `triton-kserve` and the server's
HTTP URL. Loading and unloading need `tritonserver --model-control-mode=explicit`.
Input names differ between Triton models; set `runtime.inputs` in the model's
manifest when the defaults (`text_input`, `max_tokens`, …) do not match, and
`runtime.promptFormat` (`chatml`, `llama3`, `mistral`, `plain`) for the chat
template.

**Video and audio.** `POST /api/ai/video` builds a timeline: scene cuts from
`ffmpeg`, one described frame per scene, the transcript placed on the scenes
by measured audible onset, and an optional summary. `POST /api/ai/audio`
returns a signal profile (level, silence, clipping) without a model, or asks
an audio-language model served through an OpenAI-compatible endpoint.

**3D.** `POST /api/ai/spatial/mesh` measures a mesh (bounds, area, volume when
watertight), `…/scene` reads a Three.js `Object3D.toJSON()` export and reports
which objects rest on, sit above or intersect each other, and
`…/configuration` checks parameter values against a schema with constraints
and suggests the nearest valid value. A model may propose changes; proposals
are validated and returned, never applied.

**In-process models.** An ONNX directory (`model.onnx`, `tokenizer.json`, `config.json`) is registered as an embedding,
reranker or classification model according to its configuration and runs through ONNX Runtime; set
`runtime.executionProviders` in the manifest to choose TensorRT or CUDA, and the load reports which one was used. A
safetensors model directory that no server is serving runs through Transformers, one generation at a time. Only
safetensors weights are loaded, repository code is never executed and nothing is fetched.

**Speakers.** With a speaker-embedding model in the model directory (for example a WeSpeaker ONNX file),
`POST /api/ai/speech/transcribe` with `diarize: true` labels each segment with its speaker. Naming a speaker needs
three things: the operator enrols the voice and states that the person consented, only a numeric voiceprint is stored,
and identification is switched on. A voiceprint can be deleted at any time.

**Document files.** `POST /api/ai/documents` accepts a `file` (base64) with a `filename`: PDF (needs `pypdf`), Word,
PowerPoint, Excel, OpenDocument, HTML, e-mail, CSV, JSON, text, or an image. Files are parsed for text only; macros,
scripts and XML entity declarations are not processed. Pages without text go to the vision model when one is
registered, otherwise the result says how many were skipped. `preview: true` shows what would be stored.

**Text workloads.** `POST /api/ai/text/{translate|summarize|classify|extract}` runs the model assigned to that
workload. Labels and schemas are validated; an answer that does not fit is returned as invalid, not passed on.

**Runtime health.** A stream that produces nothing for `ai.stall_timeout_s` (60 s) raises `ai.runtime.unresponsive`
and, if nothing was said yet, the request moves to the next local candidate. An out-of-memory failure while the device
reports enough free memory raises `ai.gpu.fragmentation_suspected`. Managed runtimes can be restarted from the
Runtimes tab. A model that is asked for by name and is quarantined or deprecated is refused, not replaced.

## Validating on your machine

`python -m benchmarks.agentic.validate_local_ai --home <jarvis home> --llm <ollama model>`
(optional `--tool-llm`, `--embed`, `--vision`, `--json report.json`) runs 27
checks against the real runtimes on the machine: loading and unloading,
streaming, cancellation, admission limits, tool calls, embeddings, a
Piper-to-Whisper round trip, retrieval, vision, the video timeline, the in-process
adapters, speakers, document files, text workloads, all ten agents, failure and
recovery, voice turn latency and offline-strict. It fails if any connection leaves the loopback interface.

On 2026-12-24 it passed 27 of 27 on a CPU-only Linux machine with Ollama
0.40.25, faster-whisper 1.2.1 (tiny), Piper 1.9.2 (English, German and
Hungarian voices), ONNX Runtime 1.29, torch 2.16 and Transformers 5.27, using
smollm2:360m, qwen2.5:1.5b, all-minilm:22m, moondream:1.8b, all-MiniLM-L6-v2 and
ms-marco-MiniLM-L6-v2 (ONNX), WeSpeaker ResNet34 and SmolLM2-135M. A spoken
question reached the first spoken answer in about 2.5 s on that CPU.

## Limits

- Verified against real software on CPU only: Ollama, faster-whisper, Piper,
  ONNX Runtime, Transformers and ffmpeg. Not yet run against a physical NVIDIA GPU, vLLM, llama.cpp,
  TensorRT-LLM or a real `tritonserver`; those adapters are tested against
  protocol-level stand-ins. Run the validation script on the target machine.
- The Triton adapter speaks KServe v2 over HTTP, not gRPC. TensorRT-LLM is
  reached through Triton or its OpenAI-compatible front end. The ONNX adapter
  does not generate text, and the Transformers adapter does not batch.
- Memory planning covers models whose files are known. A model served by an
  external runtime is "held by its runtime": its memory is observed on the GPU
  as a whole, not attributed or evicted.
- Runtime isolation is process isolation (separate server processes on
  loopback); there is no container or user separation.
- Barge-in needs headphones or echo cancellation and is off by default. The
  wake word is matched on the transcript, not acoustically.
- Video and 3D support is analysis. Generating video or 3D assets is not
  implemented; the manifest categories exist so such models can be registered.
- Audio understanding beyond the signal profile needs an audio-language model;
  that path is tested only against a stand-in.
- Diarization assumes one voice at a time; overlapping speech is given to one
  speaker. It was verified with synthetic voices, not with recorded people.
- Sensitive data is not encrypted at rest beyond the secrets vault; voiceprints
  and documents rely on the protection of the Jarvis home directory.
- The pattern graph extractor is tuned for English. In German it skips single
  nouns that follow an article, which can also skip a real name.
- With small models, answers may omit citations and model-based graph
  extraction often falls back to the pattern matcher.
