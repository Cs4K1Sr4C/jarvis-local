"""Centralised, validated, versioned configuration.

Resolution order (later wins):

1. the dataclass defaults below, which reproduce the behaviour JARVIS had
   before the agentic runtime existed;
2. a JSON file — ``$JARVIS_CONFIG`` or ``<home>/config.json``;
3. environment overrides of the form ``JARVIS__SECTION__FIELD=value``.

Unknown sections or fields are rejected instead of silently ignored, so a typo
in a limit (``max_iteratons``) cannot quietly leave a safety bound at default.
"""

import dataclasses
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

from jarvis_core.errors import ConfigError

CONFIG_VERSION = 1


@dataclass(frozen=True)
class LLMConfig:
    model: str = "jarvis:1b-new"
    # "auto": ask Ollama whether the model supports native tool calling, fall
    # back to the bracket protocol for the legacy ``jarvis-tool`` Modelfile.
    tool_protocol: str = "auto"  # auto | native | bracket | none
    autostart_ollama: bool = True
    request_timeout_s: float = 120.0
    # Embedding model served by Ollama; None uses the built-in hashing embedder.
    embed_model: Optional[str] = None


@dataclass(frozen=True)
class LoopConfig:
    strategy: str = "react"  # direct | react | plan_execute
    max_iterations: int = 6
    max_tool_calls: int = 12
    token_budget: int = 16000
    deadline_s: float = 90.0
    max_consecutive_errors: int = 2
    max_identical_calls: int = 2
    verify: bool = False
    max_replans: int = 2


@dataclass(frozen=True)
class ToolsConfig:
    max_concurrency: int = 4
    default_timeout_s: float = 20.0
    default_retries: int = 1
    retry_backoff_s: float = 0.25
    # ask: every side-effecting call needs approval; auto_readonly: read-only
    # calls run, writes ask; auto: nothing asks (trusted, single-user setups).
    approval_mode: str = "auto_readonly"
    approval_timeout_s: float = 120.0
    max_result_chars: int = 6000
    browser_path: Optional[str] = None
    browser_user_data_dir: Optional[str] = None
    sandbox_cpu_seconds: int = 5
    sandbox_memory_mb: int = 256
    sandbox_timeout_s: float = 10.0
    # Interpreter for sandboxed Python tools. None uses the running interpreter,
    # which does not exist in a frozen (PyInstaller) build.
    sandbox_python: Optional[str] = None
    max_composite_depth: int = 4
    # Let the root assistant draft and test tools itself. Publishing a draft
    # still needs the operator's approval whatever this is set to.
    allow_agent_forging: bool = False


@dataclass(frozen=True)
class MCPConfig:
    connect_timeout_s: float = 15.0
    call_timeout_s: float = 30.0
    health_interval_s: float = 30.0
    # Executables an stdio MCP server definition may launch.
    allowed_commands: Tuple[str, ...] = ("python", "python3", "node", "npx", "uvx", "docker")


@dataclass(frozen=True)
class MeshConfig:
    max_depth: int = 3
    max_agents: int = 32
    max_children: int = 4
    max_delegations_per_task: int = 8
    child_budget_fraction: float = 0.5
    # Offer the delegation tools to the root voice assistant. Off by default:
    # small local models answer faster and more reliably with fewer tools.
    assistant_can_delegate: bool = False
    task_history: int = 500


@dataclass(frozen=True)
class MemoryConfig:
    enabled: bool = True
    # Verbatim turns kept in the active context (the old MAX_INTERACTIONS).
    recent_turns: int = 3
    compact_after_turns: int = 6
    summary_fanout: int = 4
    retrieval_top_k: int = 4
    retrieval_min_score: float = 0.18
    retrieval_token_budget: int = 600
    recency_half_life_days: float = 14.0
    embedding_dim: int = 384
    retention_days: Optional[int] = None
    max_entries: int = 20000
    # Weight of vector similarity vs keyword coverage in the relevance score.
    vector_weight: float = 0.6
    # Cosine above which two extracted statements count as the same statement.
    dedup_threshold: float = 0.85
    summary_max_chars: int = 700
    tool_digest_chars: int = 600
    # "extractive" never calls a model; "llm" asks the chat model and falls
    # back to extractive when it is unavailable or returns nothing useful.
    summarizer: str = "extractive"
    # Offer remember / recall to the root assistant (and so to agents it delegates to).
    assistant_tools: bool = False


@dataclass(frozen=True)
class SpeechConfig:
    min_chunk_chars: int = 12
    max_chunk_chars: int = 240
    first_chunk_max_chars: int = 90
    emotion_enabled: bool = True
    prosody_enabled: bool = True
    transition_smoothing: float = 0.6
    default_profile: str = "jarvis"
    providers: Tuple[str, ...] = ("pocket_tts",)
    queue_max_chunks: int = 32
    # Optional upper bound on a chunk in (estimated) tokens, on top of max_chunk_chars.
    max_chunk_tokens: Optional[int] = None
    loudness_normalize: bool = True
    loudness_target_dbfs: float = -20.0
    edge_fade_ms: float = 5.0
    provider_failure_threshold: int = 3
    provider_cooldown_s: float = 30.0


@dataclass(frozen=True)
class ObservabilityConfig:
    event_buffer: int = 4000
    max_traces: int = 200
    persist_traces: bool = True
    trace_retention_days: int = 7
    max_attr_chars: int = 2000
    redact_keys: Tuple[str, ...] = (
        "token", "secret", "password", "passwd", "api_key", "apikey",
        "authorization", "cookie", "credential",
    )


@dataclass(frozen=True)
class OpsConfig:
    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = 8766


@dataclass(frozen=True)
class PantheonConfig:
    enabled: bool = True
    # How a user turn reaches the mesh. auto: the relevance engine decides
    # between a direct answer and a full mission; direct: always the assistant;
    # mission: every turn runs the seven-stage lifecycle.
    routing: str = "auto"
    mission_threshold: float = 0.34
    max_council: int = 4
    max_branches: int = 6
    max_plan_nodes: int = 12
    max_depth: int = 3
    mission_deadline_s: float = 300.0
    branch_deadline_s: float = 120.0
    branch_retries: int = 1
    default_merge: str = "smart"
    hitl_timeout_s: float = 300.0
    # Risk level at and above which a human must approve (low|medium|high|critical).
    hitl_risk: str = "high"
    plan_approval: bool = False
    rate_per_minute: int = 240
    violation_limit: int = 3
    message_retries: int = 3
    message_backoff_s: float = 0.05
    message_ttl_s: float = 120.0
    queue_size: int = 256
    breaker_threshold: int = 5
    breaker_cooldown_s: float = 10.0
    heartbeat_s: float = 15.0
    llm_planning: bool = True


@dataclass(frozen=True)
class AIConfig:
    """Local AI infrastructure: hardware, model registry, runtimes, routing (``jarvis_ai``)."""

    enabled: bool = True
    # Offline-strict: only registered, validated models on loopback runtimes; fail closed, never fall back outward.
    offline_strict: bool = False
    # Whether a runtime endpoint outside this machine may be used at all (independent of offline_strict).
    allow_external: bool = False
    model_dirs: Tuple[str, ...] = ()  # empty → <home>/models
    scan_on_start: bool = True
    verify_checksums: bool = True
    profile: str = "balanced"  # performance | quality | balanced | memory_constrained | offline_strict
    # GPU resource management
    vram_reserve_mb: int = 512  # never planned into: desktop, CUDA context, fragmentation
    vram_critical: float = 0.92
    gpu_saturated: float = 0.97
    temperature_limit_c: int = 87
    monitor_interval_s: float = 5.0
    idle_unload_s: float = 600.0
    min_residency_s: float = 60.0  # a model loaded more recently than this is not evicted
    max_loaded_models: int = 4
    default_concurrency: int = 2
    max_queue: int = 64
    request_timeout_s: float = 120.0
    # A stream that produces nothing for this long is treated as an unresponsive runtime (0 disables the check).
    stall_timeout_s: float = 60.0
    load_timeout_s: float = 180.0
    # Escalation to a stronger local model when validation fails
    escalation: bool = True
    max_escalations: int = 1
    # Acquisition is separate from inference and off unless explicitly enabled.
    allow_downloads: bool = False
    approved_sources: Tuple[str, ...] = ()
    # Starting local runtime processes (llama-server, vllm …) from the dashboard.
    allow_launch: bool = False
    launchers: Tuple[str, ...] = ("llama-server", "vllm", "ollama", "tritonserver", "piper")


@dataclass(frozen=True)
class JarvisConfig:
    version: int = CONFIG_VERSION
    home: str = ""
    llm: LLMConfig = field(default_factory=LLMConfig)
    loop: LoopConfig = field(default_factory=LoopConfig)
    tools: ToolsConfig = field(default_factory=ToolsConfig)
    mcp: MCPConfig = field(default_factory=MCPConfig)
    mesh: MeshConfig = field(default_factory=MeshConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    speech: SpeechConfig = field(default_factory=SpeechConfig)
    observability: ObservabilityConfig = field(default_factory=ObservabilityConfig)
    ops: OpsConfig = field(default_factory=OpsConfig)
    pantheon: PantheonConfig = field(default_factory=PantheonConfig)
    ai: AIConfig = field(default_factory=AIConfig)

    @property
    def home_path(self) -> Path:
        return Path(self.home)

    @property
    def database_path(self) -> str:
        return str(self.home_path / "jarvis.db")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


_ENUMS = {
    ("llm", "tool_protocol"): {"auto", "native", "bracket", "none"},
    ("loop", "strategy"): {"direct", "react", "plan_execute"},
    ("tools", "approval_mode"): {"ask", "auto_readonly", "auto"},
    ("memory", "summarizer"): {"extractive", "llm"},
    ("pantheon", "routing"): {"auto", "direct", "mission"},
    ("pantheon", "default_merge"): {"exact", "smart", "reviewer", "escalation"},
    ("pantheon", "hitl_risk"): {"low", "medium", "high", "critical"},
    ("ai", "profile"): {"performance", "quality", "balanced", "memory_constrained", "offline_strict"},
}

_POSITIVE = {
    ("loop", "max_iterations"), ("loop", "max_tool_calls"), ("loop", "token_budget"),
    ("loop", "deadline_s"), ("tools", "max_concurrency"), ("tools", "default_timeout_s"),
    ("mesh", "max_depth"), ("mesh", "max_agents"), ("mesh", "max_children"),
    ("memory", "recent_turns"), ("memory", "embedding_dim"),
    ("speech", "max_chunk_chars"), ("observability", "event_buffer"),
}


def default_home(env: Mapping[str, str] = os.environ) -> str:
    return env.get("JARVIS_HOME") or str(Path.home() / ".jarvis")


def _convert(section: str, name: str, raw: Any, current: Any, hint: Any) -> Any:
    """Coerce ``raw`` (from JSON or an env string) to the type of the field."""
    where = f"{section}.{name}"
    optional = "Optional" in str(hint)
    if raw is None or (isinstance(raw, str) and raw.lower() in ("none", "null") and optional):
        if optional:
            return None
        raise ConfigError(f"{where}: may not be null")
    if "Tuple" in str(hint):
        if isinstance(raw, str):
            raw = [part.strip() for part in raw.split(",") if part.strip()]
        if not isinstance(raw, (list, tuple)) or not all(isinstance(v, str) for v in raw):
            raise ConfigError(f"{where}: expected a list of strings")
        return tuple(raw)
    kind = bool if "bool" in str(hint) else int if "int" in str(hint) else float if "float" in str(hint) else str
    try:
        if kind is bool:
            if isinstance(raw, bool):
                return raw
            if isinstance(raw, str) and raw.lower() in ("1", "true", "yes", "on"):
                return True
            if isinstance(raw, str) and raw.lower() in ("0", "false", "no", "off"):
                return False
            raise ValueError
        if kind is int:
            if isinstance(raw, bool) or (isinstance(raw, float) and not raw.is_integer()):
                raise ValueError
            return int(raw)
        if kind is float:
            if isinstance(raw, bool):
                raise ValueError
            return float(raw)
        if not isinstance(raw, str):
            raise ValueError
        return raw
    except (TypeError, ValueError):
        raise ConfigError(f"{where}: expected {kind.__name__}, got {raw!r}") from None


def _build_section(section: str, cls: type, base: Any, overrides: Mapping[str, Any]) -> Any:
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(overrides) - set(fields))
    if unknown:
        raise ConfigError(f"{section}: unknown setting(s) {unknown}")
    values = {}
    for name, raw in overrides.items():
        value = _convert(section, name, raw, getattr(base, name), fields[name].type)
        allowed = _ENUMS.get((section, name))
        if allowed and value not in allowed:
            raise ConfigError(f"{section}.{name}: must be one of {sorted(allowed)}")
        if (section, name) in _POSITIVE and value is not None and value <= 0:
            raise ConfigError(f"{section}.{name}: must be positive")
        values[name] = value
    return dataclasses.replace(base, **values)


def build_config(data: Optional[Mapping[str, Any]] = None, *, env: Mapping[str, str] = {}) -> JarvisConfig:
    """Build a validated config from a mapping plus ``JARVIS__*`` env overrides."""
    data = dict(data or {})
    version = data.pop("version", CONFIG_VERSION)
    if version != CONFIG_VERSION:
        raise ConfigError(f"unsupported config version {version!r} (this build reads version {CONFIG_VERSION})")
    home = data.pop("home", None) or default_home(env)

    sections = {f.name: f for f in dataclasses.fields(JarvisConfig) if dataclasses.is_dataclass(f.default_factory)}
    unknown = sorted(set(data) - set(sections))
    if unknown:
        raise ConfigError(f"unknown config section(s) {unknown}")

    merged = {name: dict(data.get(name) or {}) for name in sections}
    for key, raw in env.items():
        if not key.startswith("JARVIS__"):
            continue
        parts = key.split("__")
        if len(parts) != 3:
            raise ConfigError(f"{key}: expected JARVIS__SECTION__FIELD")
        section = parts[1].lower()
        if section not in sections:
            raise ConfigError(f"{key}: unknown config section '{section}'")
        merged[section][parts[2].lower()] = raw

    built = {
        name: _build_section(name, f.default_factory, f.default_factory(), merged[name])
        for name, f in sections.items()
    }
    return JarvisConfig(version=CONFIG_VERSION, home=str(home), **built)


def load_config(path: Optional[str] = None, *, env: Mapping[str, str] = os.environ) -> JarvisConfig:
    """Load configuration from disk and the environment."""
    candidate = path or env.get("JARVIS_CONFIG") or str(Path(default_home(env)) / "config.json")
    data: dict = {}
    if os.path.isfile(candidate):
        try:
            with open(candidate, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"cannot read config file {candidate}: {exc}") from exc
        if not isinstance(data, dict):
            raise ConfigError(f"{candidate}: top level must be an object")
    elif path:
        raise ConfigError(f"config file not found: {path}")
    return build_config(data, env=env)
