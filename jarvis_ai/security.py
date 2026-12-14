"""Local execution policy: what may leave this machine (by default, nothing) and which models may run.

Three independent switches, from ``ai`` configuration and the settings the
operator changes at runtime:

* ``allow_external`` — may a runtime endpoint that is not on this machine be
  used at all? Off by default.
* ``offline_strict`` — only registered, validated models on loopback
  runtimes; tools that need the network are refused; nothing is downloaded.
  A request that cannot be served locally **fails**; it is never forwarded.
* ``allow_downloads`` — model acquisition, which is separate from inference
  and needs an approved source and the operator.

The endpoint check resolves the host and requires every address to be
loopback, so a hostname that merely looks local does not pass.
"""

import ipaddress
import socket
import time
from typing import Callable, List, Optional
from urllib.parse import urlsplit

from jarvis_ai.contracts import UNSAFE_FORMATS, USABLE, ModelManifest, ModelUnavailable, OfflineViolation
from jarvis_core.errors import PermissionDenied

Resolver = Callable[[str], List[str]]


def _resolve(host: str) -> List[str]:
    return sorted({info[4][0] for info in socket.getaddrinfo(host, None)})


def endpoint_scope(endpoint: Optional[str], resolver: Resolver = _resolve) -> str:
    """``in-process`` | ``loopback`` | ``private`` | ``external`` | ``unresolvable`` for a runtime endpoint."""
    if not endpoint:
        return "in-process"
    parts = urlsplit(endpoint if "://" in endpoint else "http://" + endpoint)
    host = parts.hostname or ""
    if parts.scheme == "unix":
        return "loopback"
    try:
        addresses = [ipaddress.ip_address(host)]
    except ValueError:
        try:
            addresses = [ipaddress.ip_address(a.split("%")[0]) for a in resolver(host)]
        except (OSError, ValueError):
            return "unresolvable"
    if not addresses:
        return "unresolvable"
    if all(a.is_loopback for a in addresses):
        return "loopback"
    if all(a.is_loopback or a.is_private or a.is_link_local for a in addresses):
        return "private"
    return "external"


class LocalExecutionPolicy:
    def __init__(self, config, settings, obs, *, resolver: Resolver = _resolve):
        self.config, self._settings, self._obs, self._resolver = config, settings, obs, resolver
        self.violations: List[dict] = []
        self.listeners: List[Callable[[dict], None]] = []

    # -- switches --------------------------------------------------------
    @property
    def offline_strict(self) -> bool:
        return bool(self._settings.get("offline_strict", self.config.offline_strict or self.config.profile == "offline_strict"))

    @property
    def allow_external(self) -> bool:
        return bool(self._settings.get("allow_external", self.config.allow_external)) and not self.offline_strict

    @property
    def allow_downloads(self) -> bool:
        return bool(self._settings.get("allow_downloads", self.config.allow_downloads)) and not self.offline_strict

    def mode(self) -> dict:
        return {"offline_strict": self.offline_strict, "allow_external": self.allow_external, "allow_downloads": self.allow_downloads,
                "approved_sources": list(self._settings.get("approved_sources", self.config.approved_sources))}

    # -- checks ----------------------------------------------------------
    def _refuse(self, kind: str, message: str, **detail) -> None:
        record = dict(detail, kind=kind, message=message, ts=time.time())
        self.violations.append(record)
        del self.violations[:-200]
        self._obs.emit("ai.security.blocked", record)
        for listener in self.listeners:
            listener(record)
        raise OfflineViolation(message)

    def check_endpoint(self, endpoint: Optional[str], *, purpose: str = "inference") -> str:
        """Allow or refuse talking to ``endpoint``. Returns its scope when allowed."""
        scope = endpoint_scope(endpoint, self._resolver)
        if scope in ("in-process", "loopback"):
            return scope
        if scope == "unresolvable":
            self._refuse("endpoint", f"{purpose}: cannot establish where {endpoint} is; refusing", endpoint=endpoint, purpose=purpose)
        if self.offline_strict:
            self._refuse("endpoint", f"offline-strict: {purpose} may only use this machine, and {endpoint} is {scope}",
                         endpoint=endpoint, purpose=purpose, scope=scope)
        if not self.allow_external:
            self._refuse("endpoint", f"{purpose}: {endpoint} is not on this machine and external access is disabled",
                         endpoint=endpoint, purpose=purpose, scope=scope)
        return scope

    def check_model(self, manifest: ModelManifest, *, registered: bool = True) -> None:
        """May this model be executed at all?"""
        if manifest.format in UNSAFE_FORMATS:
            raise ModelUnavailable(f"{manifest.id} is stored in a format that can execute code when loaded; it will not be run")
        if manifest.status == "quarantined":
            raise ModelUnavailable(f"{manifest.id} is quarantined: {manifest.lifecycle.get('reason', 'no reason recorded')}")
        if manifest.status == "deprecated":
            raise ModelUnavailable(f"{manifest.id} is deprecated")
        if manifest.status not in USABLE:
            raise ModelUnavailable(f"{manifest.id} is {manifest.status}")
        if self.offline_strict and not registered:
            self._refuse("model", f"offline-strict: '{manifest.id}' is not a registered local model", model=manifest.id)
        if self.offline_strict and manifest.format == "remote":
            self._refuse("model", f"offline-strict: '{manifest.id}' is a remote model", model=manifest.id)

    def check_download(self, url: str, *, by: str, is_admin: bool) -> str:
        if not is_admin:
            raise PermissionDenied("only the operator may acquire models")
        if self.offline_strict:
            self._refuse("download", "offline-strict: model acquisition is disabled", url=url)
        if not self.allow_downloads:
            self._refuse("download", "model acquisition is disabled (ai.allow_downloads)", url=url)
        parts = urlsplit(url)
        approved = self.mode()["approved_sources"]
        if parts.scheme != "https" or not any(parts.hostname == s or (parts.hostname or "").endswith("." + s) for s in approved):
            self._refuse("download", f"{parts.hostname or url} is not an approved model source", url=url)
        return parts.hostname

    def network_tool_allowed(self) -> bool:
        return not self.offline_strict
