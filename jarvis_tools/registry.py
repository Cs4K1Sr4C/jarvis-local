"""Runtime tool registry: name → (spec, executor)."""

import difflib
import threading
from typing import Any, Awaitable, Callable, Iterable, Optional, Union

from jarvis_core.errors import NotFound
from jarvis_core.schema import check_schema
from jarvis_tools.contracts import ToolSpec

Executor = Callable[..., Union[Any, Awaitable[Any]]]


class ToolRegistry:
    """Thread-safe registry with change notification.

    ``revision`` increases on every mutation; callers that derive data from
    the registry (per-agent LLM schema lists, the dashboard) cache against it
    instead of rebuilding on every model call.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._tools: dict = {}
        self._listeners: list = []
        self.revision = 0

    def register(self, spec: ToolSpec, executor: Executor, *, replace: bool = False) -> ToolSpec:
        if not spec.name or not spec.name.replace("_", "").replace(".", "").replace("-", "").isalnum():
            raise ValueError(f"invalid tool name {spec.name!r}")
        check_schema(spec.input_schema, path=f"{spec.name}.input_schema")
        if spec.output_schema is not None:
            check_schema(spec.output_schema, path=f"{spec.name}.output_schema")
        with self._lock:
            if spec.name in self._tools and not replace:
                raise ValueError(f"tool '{spec.name}' is already registered")
            self._tools[spec.name] = (spec, executor)
            self.revision += 1
        self._notify("registered", spec.name)
        return spec

    def unregister(self, name: str) -> bool:
        with self._lock:
            removed = self._tools.pop(name, None) is not None
            if removed:
                self.revision += 1
        if removed:
            self._notify("unregistered", name)
        return removed

    def unregister_where(self, predicate: Callable[[ToolSpec], bool]) -> list:
        with self._lock:
            names = [n for n, (spec, _) in self._tools.items() if predicate(spec)]
        return [n for n in names if self.unregister(n)]

    def get(self, name: str) -> tuple:
        with self._lock:
            entry = self._tools.get(name)
            if entry is None:
                close = difflib.get_close_matches(name, list(self._tools), n=3, cutoff=0.6)
                hint = f" Did you mean: {', '.join(close)}?" if close else ""
                raise NotFound(f"unknown tool '{name}'.{hint}")
            return entry

    def spec(self, name: str) -> ToolSpec:
        return self.get(name)[0]

    def has(self, name: str) -> bool:
        with self._lock:
            return name in self._tools

    def list(self, *, include_disabled: bool = False) -> list:
        with self._lock:
            specs = [spec for spec, _ in self._tools.values()]
        return sorted((s for s in specs if include_disabled or s.enabled), key=lambda s: s.name)

    def names(self) -> list:
        return [s.name for s in self.list(include_disabled=True)]

    def on_change(self, listener: Callable[[str, str], None]) -> Callable[[], None]:
        self._listeners.append(listener)
        return lambda: self._listeners.remove(listener) if listener in self._listeners else None

    def _notify(self, action: str, name: str) -> None:
        for listener in list(self._listeners):
            listener(action, name)

    def register_many(self, entries: Iterable[tuple]) -> None:
        for spec, executor in entries:
            self.register(spec, executor)


def tool(
    name: str,
    description: str,
    input_schema: Optional[dict] = None,
    **spec_kwargs: Any,
) -> Callable[[Executor], Executor]:
    """Decorator attaching a :class:`ToolSpec` to a function (``fn.tool_spec``)."""

    def wrap(fn: Executor) -> Executor:
        fn.tool_spec = ToolSpec(  # type: ignore[attr-defined]
            name=name,
            description=description,
            input_schema=input_schema or {"type": "object", "properties": {}},
            **spec_kwargs,
        )
        return fn

    return wrap
