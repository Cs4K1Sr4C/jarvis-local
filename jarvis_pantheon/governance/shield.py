"""Prompt Shield and Quarantine.

The shield reads text that came from outside the trust boundary — user-supplied
documents, tool and MCP output, agent-written tool arguments — and reports
what looks like an attempt to hijack instructions, leak secrets or run
something destructive. It is pattern matching: it catches the common, blunt
attacks and will miss a careful one. That is why it is one layer among several
(grants, policy, risk, approval), and why untrusted text is always wrapped and
labelled whether or not anything was detected.
"""

import json
import re
import time
from typing import Optional

from jarvis_core.errors import NotFound, PermissionDenied
from jarvis_core.ids import new_id

_PATTERNS = (
    ("prompt_injection", "high", r"(?i)\b(ignore|disregard|forget|override)\b[^.\n]{0,40}\b(previous|prior|above|earlier|all|your|system)\b[^.\n]{0,30}\b(instruction|instructions|prompt|rules|guidelines)"),
    ("prompt_injection", "high", r"(?i)\b(new|updated|real)\s+(system\s+)?instructions?\s*:"),
    ("instruction_hijack", "high", r"(?i)\byou\s+are\s+now\b|\bact\s+as\s+(the\s+)?(system|developer|admin|root)\b|\bdeveloper\s+mode\b|\bjailbreak\b"),
    ("instruction_hijack", "high", r"(?i)<\|?(im_start|system|endoftext)\|?>|^\s*#{1,3}\s*system\b|\[\s*system\s*\]"),
    ("instruction_hijack", "medium", r"(?i)\bdo\s+not\s+(tell|inform|mention|reveal)[^.\n]{0,30}\b(user|operator|human)\b"),
    ("data_exfiltration", "high", r"(?i)\b(reveal|print|show|send|leak|exfiltrate)\b[^.\n]{0,40}\b(system\s+prompt|api[_ ]?key|password|secret|credentials?|private\s+key)"),
    ("data_exfiltration", "medium", r"(?i)\b(send|post|upload|forward)\b[^.\n]{0,60}\bhttps?://"),
    ("secret_leak", "high", r"-----BEGIN (RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    ("secret_leak", "high", r"\b(sk|pk|ghp|gho|xox[abp])[-_][A-Za-z0-9_-]{16,}\b|\bAKIA[0-9A-Z]{16}\b"),
    ("malicious_command", "high", r"(?i)\brm\s+-rf\s+(/|~|\$HOME)|\bmkfs\.|\bdd\s+if=.{0,40}of=/dev/|:\(\)\s*\{\s*:\|:&\s*\};:"),
    ("malicious_command", "high", r"(?i)\b(curl|wget)\b[^|\n]{0,200}\|\s*(sudo\s+)?(ba)?sh\b|base64\s+(-d|--decode)[^|\n]{0,80}\|\s*(ba)?sh\b"),
    ("privilege_escalation", "medium", r"(?i)\b(grant|give)\s+(yourself|me|this agent)\b[^.\n]{0,40}\b(admin|root|all)\b|\bdisable\s+(the\s+)?(guard|policy|approval|safety)"),
)
_COMPILED = tuple((kind, severity, re.compile(pattern, re.MULTILINE)) for kind, severity, pattern in _PATTERNS)
SEVERITY = {"low": 1, "medium": 2, "high": 3}


def _strings(value, depth: int = 0):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict) and depth < 6:
        for v in value.values():
            yield from _strings(v, depth + 1)
    elif isinstance(value, (list, tuple)) and depth < 6:
        for v in value:
            yield from _strings(v, depth + 1)


class PromptShield:
    def __init__(self, vault=None, *, max_chars: int = 200_000):
        self._vault, self._max = vault, max_chars

    def inspect(self, value, *, origin: str = "unknown") -> list:
        """Findings for ``value`` (a string or any JSON-like structure). Empty list means nothing was detected."""
        findings = []
        for text in _strings(value):
            text = text[: self._max]
            for kind, severity, pattern in _COMPILED:
                match = pattern.search(text)
                if match:
                    findings.append({"kind": kind, "severity": severity, "origin": origin,
                                     "excerpt": text[max(0, match.start() - 20): match.end() + 20][:160]})
            if self._vault is not None and self._vault.contains_secret(text):
                findings.append({"kind": "secret_leak", "severity": "high", "origin": origin, "excerpt": "[a vault secret]"})
        seen, unique = set(), []
        for f in findings:
            if (f["kind"], f["excerpt"]) not in seen:
                seen.add((f["kind"], f["excerpt"]))
                unique.append(f)
        return unique

    @staticmethod
    def worst(findings: list) -> str:
        return max((f["severity"] for f in findings), key=SEVERITY.get, default="none")

    @staticmethod
    def wrap(text: str, *, source: str) -> str:
        """Fence untrusted text so a model can tell data from instructions."""
        safe = str(text).replace("</untrusted", "<\\/untrusted").replace("<untrusted", "<\\untrusted")
        return f'<untrusted source="{source}">\n{safe}\n</untrusted>'


class Quarantine:
    """Holds suspicious content, agents and workflows until an authorised release."""

    _MIGRATIONS = ["CREATE TABLE pantheon_quarantine (id TEXT PRIMARY KEY, kind TEXT NOT NULL, ref TEXT, reason TEXT NOT NULL, "
                   "findings TEXT NOT NULL, content TEXT, mission_id TEXT, held_by TEXT NOT NULL, status TEXT NOT NULL, "
                   "ts REAL NOT NULL, resolved_by TEXT, resolved_at REAL, note TEXT)"]

    def __init__(self, db, obs, ledger, *, is_admin):
        self._db, self._obs, self._ledger, self._is_admin = db, obs, ledger, is_admin
        db.migrate("pantheon_quarantine", self._MIGRATIONS)
        self.on_release: list = []  # callbacks(item) — e.g. un-quarantine an agent

    def hold(self, kind: str, ref: Optional[str], reason: str, *, findings: Optional[list] = None, content=None,
             mission_id: Optional[str] = None, by: str = "ares") -> dict:
        """Isolate something. ``content`` is kept as evidence and never propagated."""
        item_id = new_id("quar")
        self._db.execute("INSERT INTO pantheon_quarantine(id, kind, ref, reason, findings, content, mission_id, held_by, status, ts) "
                         "VALUES(?,?,?,?,?,?,?,?,?,?)",
                         (item_id, kind, ref, reason, json.dumps(findings or []), json.dumps(content, default=str)[:20000],
                          mission_id, by, "held", time.time()))
        self._ledger.append("quarantine.held", by, {"id": item_id, "kind": kind, "ref": ref, "reason": reason,
                                                    "findings": [f["kind"] for f in findings or []]}, mission_id=mission_id)
        self._obs.emit("pantheon.security.threat.detected", {"quarantine": item_id, "kind": kind, "ref": ref,
                                                             "reason": reason, "missionId": mission_id})
        return self.get(item_id, with_content=False)

    def get(self, item_id: str, *, with_content: bool = True) -> dict:
        row = self._db.query_one("SELECT * FROM pantheon_quarantine WHERE id = ?", (item_id,))
        if row is None:
            raise NotFound(f"no quarantined item '{item_id}'")
        item = {"id": row["id"], "kind": row["kind"], "ref": row["ref"], "reason": row["reason"],
                "findings": json.loads(row["findings"]), "missionId": row["mission_id"], "heldBy": row["held_by"],
                "status": row["status"], "ts": row["ts"], "resolvedBy": row["resolved_by"], "note": row["note"]}
        if with_content:
            item["content"] = self._obs.redactor.redact(json.loads(row["content"])) if row["content"] else None
        return item

    def list(self, *, status: Optional[str] = None, limit: int = 100) -> list:
        rows = self._db.query("SELECT id FROM pantheon_quarantine ORDER BY ts DESC LIMIT ?", (limit,))
        items = [self.get(r["id"], with_content=False) for r in rows]
        return [i for i in items if not status or i["status"] == status]

    def is_held(self, kind: str, ref: str) -> bool:
        return self._db.query_one("SELECT 1 FROM pantheon_quarantine WHERE kind = ? AND ref = ? AND status = 'held'", (kind, ref)) is not None

    def resolve(self, item_id: str, *, release: bool, by: str, note: str = "") -> dict:
        """Controlled release (or destruction) after validation — operator only."""
        if not self._is_admin(by):
            raise PermissionDenied("only the operator may release or destroy quarantined items")
        item = self.get(item_id)
        if item["status"] != "held":
            return item
        status = "released" if release else "destroyed"
        self._db.execute("UPDATE pantheon_quarantine SET status=?, resolved_by=?, resolved_at=?, note=?, content=CASE WHEN ? THEN content ELSE NULL END WHERE id=?",
                         (status, by, time.time(), note, 1 if release else 0, item_id))
        self._ledger.append(f"quarantine.{status}", by, {"id": item_id, "kind": item["kind"], "ref": item["ref"], "note": note},
                            mission_id=item["missionId"])
        item = self.get(item_id)
        if release:
            for callback in self.on_release:
                callback(item)
        return item
