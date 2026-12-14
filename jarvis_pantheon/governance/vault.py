"""Secret vault: credentials that agents can use but never read.

An agent writes ``{{secret:NAME}}`` in a tool argument. Just before the tool
runs — after the model has produced the call, after every check — the guard
swaps the reference for the value under a short-lived lease, and scrubs the
value from whatever the tool returns. The value therefore never appears in a
prompt, a message, a trace or agent memory; the redactor is also taught every
stored value so a leak through another path is masked.

At rest the vault is a file readable only by its owner (mode 0600), encrypted
with Fernet when the ``cryptography`` package is installed. It is not a
hardware-backed store; anyone who can read the user's files can read the key.
"""

import json
import os
import re
import time
from pathlib import Path
from typing import Optional

from jarvis_core.errors import JarvisError, NotFound, PermissionDenied
from jarvis_core.ids import new_id

REFERENCE = re.compile(r"\{\{secret:([A-Za-z0-9_.\-]{1,64})\}\}")

try:  # optional: encrypt at rest when available
    from cryptography.fernet import Fernet
except Exception:  # pragma: no cover - depends on the environment
    Fernet = None


class SecretVault:
    def __init__(self, home: str, obs, ledger, *, is_admin, lease_ttl_s: float = 30.0):
        self._path, self._key_path = Path(home) / "vault.json", Path(home) / "vault.key"
        self._obs, self._ledger, self._is_admin, self._ttl = obs, ledger, is_admin, lease_ttl_s
        self._leases: dict = {}
        self._fernet = None
        self._secrets: dict = {}
        self._load()

    # -- storage ----------------------------------------------------------
    def _cipher(self):
        if Fernet is None:
            return None
        if self._fernet is None:
            if not self._key_path.exists():
                self._write(self._key_path, Fernet.generate_key())
            self._fernet = Fernet(self._key_path.read_bytes())
        return self._fernet

    @staticmethod
    def _write(path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)

    def _load(self) -> None:
        if not self._path.exists():
            return
        raw = self._path.read_bytes()
        cipher = self._cipher()
        if raw.startswith(b"gAAAA") and cipher is not None:
            raw = cipher.decrypt(raw)
        self._secrets = json.loads(raw.decode())
        for record in self._secrets.values():
            self._obs.redactor.add_secret(record["value"])

    def _save(self) -> None:
        raw = json.dumps(self._secrets).encode()
        cipher = self._cipher()
        self._write(self._path, cipher.encrypt(raw) if cipher is not None else raw)

    @property
    def encrypted(self) -> bool:
        return Fernet is not None

    # -- administration (operator only) ----------------------------------
    def _admin(self, by: str) -> None:
        if not self._is_admin(by):
            raise PermissionDenied("only the operator may manage secrets")

    def put(self, name: str, value: str, *, by: str, agents: tuple = (), tools: tuple = ()) -> dict:
        """Store or rotate a secret. ``agents`` and ``tools`` are the only users it will be leased to."""
        self._admin(by)
        if not REFERENCE.fullmatch("{{secret:%s}}" % name) or not isinstance(value, str) or len(value) < 4:
            raise JarvisError("a secret needs a simple name and a value of at least 4 characters")
        previous = self._secrets.get(name)
        if previous:
            self._obs.redactor.remove_secret(previous["value"])
        self._secrets[name] = {"value": value, "agents": list(agents), "tools": list(tools),
                               "version": (previous["version"] + 1) if previous else 1, "updated_at": time.time()}
        self._obs.redactor.add_secret(value)
        self._leases = {k: v for k, v in self._leases.items() if v["name"] != name}  # rotation ends open leases
        self._save()
        self._ledger.append("secret.rotated" if previous else "secret.stored", by, {"name": name, "agents": list(agents), "tools": list(tools)})
        return self.describe(name)

    def revoke(self, name: str, *, by: str) -> None:
        self._admin(by)
        record = self._secrets.pop(name, None)
        if record is None:
            raise NotFound(f"no secret '{name}'")
        self._leases = {k: v for k, v in self._leases.items() if v["name"] != name}
        self._save()  # the value stays known to the redactor so old copies remain masked
        self._ledger.append("secret.revoked", by, {"name": name})

    def describe(self, name: str) -> dict:
        record = self._secrets.get(name)
        if record is None:
            raise NotFound(f"no secret '{name}'")
        return {"name": name, "agents": record["agents"], "tools": record["tools"], "version": record["version"],
                "updated_at": record["updated_at"]}

    def list(self) -> list:
        """Names and scopes only — a value is never returned by any read API."""
        return [self.describe(name) for name in sorted(self._secrets)]

    # -- use --------------------------------------------------------------
    def references(self, value) -> set:
        found = set()
        if isinstance(value, str):
            found.update(REFERENCE.findall(value))
        elif isinstance(value, dict):
            for v in value.values():
                found |= self.references(v)
        elif isinstance(value, (list, tuple)):
            for v in value:
                found |= self.references(v)
        return found

    def lease(self, name: str, *, principal: str, agent: Optional[str], tool: str) -> str:
        """Grant a short-lived, single-purpose lease or refuse. Every outcome is audited."""
        record = self._secrets.get(name)
        allowed = record is not None and (agent in record["agents"] or principal in record["agents"]) \
            and (not record["tools"] or tool in record["tools"])
        self._ledger.append("secret.access", principal, {"name": name, "tool": tool, "agent": agent, "granted": bool(allowed)})
        if not allowed:
            raise PermissionDenied(f"'{principal}' may not use secret '{name}' with {tool}")
        lease = new_id("lease")
        self._leases[lease] = {"name": name, "principal": principal, "tool": tool, "expires": time.monotonic() + self._ttl}
        return lease

    def inject(self, args, leases: dict):
        """Replace ``{{secret:NAME}}`` using the given leases (called by the guard, never by an agent)."""
        def value_of(match):
            lease = self._leases.get(leases.get(match.group(1), ""))
            if lease is None or lease["expires"] < time.monotonic() or lease["name"] != match.group(1):
                raise PermissionDenied(f"no valid lease for secret '{match.group(1)}'")
            return self._secrets[lease["name"]]["value"]

        if isinstance(args, str):
            return REFERENCE.sub(value_of, args)
        if isinstance(args, dict):
            return {k: self.inject(v, leases) for k, v in args.items()}
        if isinstance(args, list):
            return [self.inject(v, leases) for v in args]
        return args

    def release(self, leases: dict) -> None:
        for lease in leases.values():
            self._leases.pop(lease, None)

    def expire(self) -> int:
        now = time.monotonic()
        stale = [k for k, v in self._leases.items() if v["expires"] < now]
        for k in stale:
            del self._leases[k]
        return len(stale)

    def scrub(self, value):
        """Remove every stored secret value from ``value`` (tool output, message, memory)."""
        if isinstance(value, str):
            for record in self._secrets.values():
                if record["value"] in value:
                    value = value.replace(record["value"], "[SECRET]")
            return value
        if isinstance(value, dict):
            return {k: self.scrub(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.scrub(v) for v in value]
        return value

    def contains_secret(self, value) -> bool:
        text = value if isinstance(value, str) else json.dumps(value, default=str)
        return any(record["value"] in text for record in self._secrets.values())
