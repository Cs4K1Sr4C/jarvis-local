"""Scope-based access control for memory.

Scopes are plain strings — ``thread:<id>``, ``agent:<id>``, ``shared:<name>``
and ``global`` — and grants are glob patterns over them. Isolation is
default-deny: a principal with no explicit grant can touch only its own
``agent:<id>`` scope, so a delegated sub-agent cannot read its parent's or a
sibling's private memory unless the delegation grants it.
"""

import threading
from fnmatch import fnmatchcase
from typing import Dict, Iterable, List, Tuple

from jarvis_core.errors import PermissionDenied

DEFAULT_PRINCIPAL = "jarvis"


class MemoryAccessPolicy:
    def __init__(self, *, default_principal: str = DEFAULT_PRINCIPAL):
        self._lock = threading.Lock()
        self._grants: Dict[str, Tuple[List[str], List[str]]] = {}
        # The built-in assistant owns the user's conversation threads.
        everything = [f"agent:{default_principal}", "thread:*", "shared:*", "global"]
        self.grant(default_principal, read=everything, write=everything)

    def grant(self, principal: str, *, read: Iterable[str] = (), write: Iterable[str] = ()) -> None:
        """Add scope patterns for ``principal``. Write does not imply read."""
        with self._lock:
            r, w = self._grants.setdefault(principal, ([], []))
            r.extend(p for p in read if p not in r)
            w.extend(p for p in write if p not in w)

    def revoke(self, principal: str) -> None:
        """Drop every explicit grant; the principal keeps only its own agent scope."""
        with self._lock:
            self._grants.pop(principal, None)

    def _allowed(self, principal: str, scope: str, index: int) -> bool:
        if scope == f"agent:{principal}":
            return True
        with self._lock:
            patterns = list(self._grants.get(principal, ((), ()))[index])
        return any(fnmatchcase(scope, p) for p in patterns)

    def can_read(self, principal: str, scope: str) -> bool:
        return self._allowed(principal, scope, 0)

    def can_write(self, principal: str, scope: str) -> bool:
        return self._allowed(principal, scope, 1)

    def check_read(self, principal: str, scope: str) -> None:
        if not self.can_read(principal, scope):
            raise PermissionDenied(f"'{principal}' may not read memory scope '{scope}'")

    def check_write(self, principal: str, scope: str) -> None:
        if not self.can_write(principal, scope):
            raise PermissionDenied(f"'{principal}' may not write memory scope '{scope}'")

    def readable(self, principal: str, scopes: Iterable[str]) -> List[str]:
        """The subset of concrete ``scopes`` the principal may read."""
        return [s for s in scopes if self.can_read(principal, s)]

    def describe(self) -> dict:
        with self._lock:
            return {p: {"read": list(r), "write": list(w)} for p, (r, w) in self._grants.items()}
