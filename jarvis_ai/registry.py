"""The Pantheon Model Registry: every local model, its manifest, its versions and its lifecycle state."""

import json
import logging
import os
import threading
import time
from typing import Callable, Dict, List, Optional

from jarvis_ai.contracts import LIFECYCLE, RESIDENT, TRANSITIONS, UNSAFE_FORMATS, ModelManifest
from jarvis_ai.discovery import discover, sha256_file, slug, tasks_for, tree_hash
from jarvis_core.errors import NotFound, PermissionDenied, SchemaValidationError

logger = logging.getLogger(__name__)

_MIGRATIONS = ["""
CREATE TABLE ai_models (
    id TEXT PRIMARY KEY, data TEXT NOT NULL, status TEXT NOT NULL, category TEXT NOT NULL,
    fingerprint TEXT, revision INTEGER NOT NULL DEFAULT 1, updated REAL NOT NULL
);
CREATE TABLE ai_model_versions (
    id TEXT NOT NULL, revision INTEGER NOT NULL, data TEXT NOT NULL, by TEXT NOT NULL, note TEXT, ts REAL NOT NULL,
    PRIMARY KEY (id, revision)
);
CREATE TABLE ai_aliases (alias TEXT PRIMARY KEY, model_id TEXT NOT NULL, by TEXT NOT NULL, ts REAL NOT NULL);
"""]

# Fields a rescan may refresh. Everything else on a registered model belongs to whoever configured it.
_SCAN_OWNED = ("files", "compatibility")


class ModelRegistry:
    def __init__(self, db, obs, *, is_admin: Callable[[str], bool] = lambda principal: False, verify_checksums: bool = True):
        self._db, self._obs, self._is_admin, self._verify = db, obs, is_admin, verify_checksums
        self._lock = threading.RLock()
        self.listeners: List[Callable[[str, dict], None]] = []
        db.migrate("ai_models", _MIGRATIONS)
        # Nothing is loaded when the process starts, whatever the last run wrote down.
        for row in db.query("SELECT id FROM ai_models WHERE status IN ({})".format(",".join("?" * len(RESIDENT))), RESIDENT):
            self._write_status(row["id"], "available", "process restarted")

    # -- reads -----------------------------------------------------------
    def get(self, model_id: str) -> ModelManifest:
        row = self._db.query_one("SELECT data FROM ai_models WHERE id = ?", (self.resolve(model_id),))
        if row is None:
            raise NotFound(f"no model '{model_id}' in the registry")
        return ModelManifest.from_dict(json.loads(row["data"]))

    def has(self, model_id: str) -> bool:
        return self._db.query_one("SELECT 1 FROM ai_models WHERE id = ?", (self.resolve(model_id),)) is not None

    def resolve(self, name: str) -> str:
        row = self._db.query_one("SELECT model_id FROM ai_aliases WHERE alias = ?", (name,))
        return row["model_id"] if row else name

    def list(self, *, category: Optional[str] = None, status: Optional[str] = None) -> List[ModelManifest]:
        sql, params = "SELECT data FROM ai_models WHERE 1=1", []
        for column, value in (("category", category), ("status", status)):
            if value:
                sql, params = sql + f" AND {column} = ?", params + [value]
        return [ModelManifest.from_dict(json.loads(r["data"])) for r in self._db.query(sql + " ORDER BY category, id", params)]

    def aliases(self) -> Dict[str, str]:
        return {r["alias"]: r["model_id"] for r in self._db.query("SELECT alias, model_id FROM ai_aliases ORDER BY alias")}

    def versions(self, model_id: str) -> List[dict]:
        return [{"revision": r["revision"], "by": r["by"], "note": r["note"], "ts": r["ts"]} for r in self._db.query(
            "SELECT revision, by, note, ts FROM ai_model_versions WHERE id = ? ORDER BY revision DESC", (self.resolve(model_id),))]

    def duplicates(self) -> List[List[str]]:
        """Models that are byte-identical (same full hash, or the same quick fingerprint and size)."""
        groups: Dict[str, List[str]] = {}
        for row in self._db.query("SELECT id, fingerprint FROM ai_models WHERE fingerprint IS NOT NULL"):
            groups.setdefault(row["fingerprint"], []).append(row["id"])
        return [sorted(ids) for ids in groups.values() if len(ids) > 1]

    # -- writes ----------------------------------------------------------
    def _save(self, manifest: ModelManifest, *, by: str, note: str = "", new_revision: bool = True) -> ModelManifest:
        data = manifest.to_dict()
        ModelManifest.from_dict(data)  # validates
        fingerprint = manifest.files.get("sha256") or manifest.files.get("quickHash")
        with self._lock, self._db.transaction():
            row = self._db.query_one("SELECT revision FROM ai_models WHERE id = ?", (manifest.id,))
            revision = (row["revision"] + 1 if new_revision else row["revision"]) if row else 1
            self._db.execute(
                "INSERT INTO ai_models (id, data, status, category, fingerprint, revision, updated) VALUES (?,?,?,?,?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET data=excluded.data, status=excluded.status, category=excluded.category, "
                "fingerprint=excluded.fingerprint, revision=excluded.revision, updated=excluded.updated",
                (manifest.id, json.dumps(data), manifest.status, manifest.category, fingerprint, revision, time.time()))
            if new_revision or not row:
                self._db.execute("INSERT OR REPLACE INTO ai_model_versions (id, revision, data, by, note, ts) VALUES (?,?,?,?,?,?)",
                                 (manifest.id, revision, json.dumps(data), by, note, time.time()))
        return manifest

    def _notify(self, event: str, data: dict) -> None:
        self._obs.emit(event, data)
        for listener in self.listeners:
            listener(event, data)

    def register(self, manifest, *, by: str, note: str = "registered") -> ModelManifest:
        """Add or replace a model definition. Manual registration is an operator action."""
        if by != "system" and not self._is_admin(by):
            raise PermissionDenied("only the operator may register models")
        if isinstance(manifest, dict):
            data = dict(manifest)
            data.setdefault("id", slug(data.get("name", "")))
            data.setdefault("supportedTasks", list(tasks_for(data.get("category", ""))))
            manifest = ModelManifest.from_dict(data)
        if manifest.format in UNSAFE_FORMATS:
            manifest.lifecycle = {"status": "quarantined", "reason": "unsafe format"}
        elif manifest.status in ("discovered", "validated", "registered"):
            manifest.lifecycle = dict(manifest.lifecycle, status="available")
        manifest.provenance = dict(manifest.provenance, registeredBy=by, registeredAt=time.time())
        self._save(manifest, by=by, note=note)
        self._notify("ai.model.registered", {"model": manifest.id, "category": manifest.category, "status": manifest.status, "by": by})
        return manifest

    def update(self, model_id: str, changes: dict, *, by: str, note: str = "") -> ModelManifest:
        if by != "system" and not self._is_admin(by):
            raise PermissionDenied("only the operator may change model configuration")
        current = self.get(model_id).to_dict()
        forbidden = sorted(set(changes) & {"id", "lifecycle", "files", "benchmarks"})
        if forbidden:
            raise SchemaValidationError(f"model: {forbidden} cannot be edited directly")
        for key, value in changes.items():
            current[key] = dict(current.get(key) or {}, **value) if isinstance(value, dict) and isinstance(current.get(key), dict) else value
        manifest = self._save(ModelManifest.from_dict(current), by=by, note=note or "configuration changed")
        self._notify("ai.model.updated", {"model": manifest.id, "fields": sorted(changes), "by": by})
        return manifest

    def rollback(self, model_id: str, revision: int, *, by: str) -> ModelManifest:
        if not self._is_admin(by):
            raise PermissionDenied("only the operator may roll a model back")
        model_id = self.resolve(model_id)
        row = self._db.query_one("SELECT data FROM ai_model_versions WHERE id = ? AND revision = ?", (model_id, revision))
        if row is None:
            raise NotFound(f"model '{model_id}' has no revision {revision}")
        old, now = json.loads(row["data"]), self.get(model_id)
        old["lifecycle"], old["files"], old["benchmarks"] = now.lifecycle, now.files, now.benchmarks  # state is not configuration
        manifest = self._save(ModelManifest.from_dict(old), by=by, note=f"rolled back to revision {revision}")
        self._notify("ai.model.updated", {"model": model_id, "rollback": revision, "by": by})
        return manifest

    def alias(self, alias: str, model_id: Optional[str], *, by: str) -> None:
        if by != "system" and not self._is_admin(by):
            raise PermissionDenied("only the operator may manage model aliases")
        if model_id is None:
            self._db.execute("DELETE FROM ai_aliases WHERE alias = ?", (alias,))
            return
        target = self.get(model_id).id
        if self._db.query_one("SELECT 1 FROM ai_models WHERE id = ?", (alias,)):
            raise SchemaValidationError(f"'{alias}' is already a model id")
        self._db.execute("INSERT OR REPLACE INTO ai_aliases (alias, model_id, by, ts) VALUES (?,?,?,?)", (alias, target, by, time.time()))

    def remove(self, model_id: str, *, by: str) -> None:
        """Forget a model (the files are not touched)."""
        if not self._is_admin(by):
            raise PermissionDenied("only the operator may remove models")
        manifest = self.get(model_id)
        if manifest.status in RESIDENT:
            raise SchemaValidationError(f"model '{manifest.id}' is {manifest.status}; unload it first")
        with self._db.transaction():
            self._db.execute("DELETE FROM ai_models WHERE id = ?", (manifest.id,))
            self._db.execute("DELETE FROM ai_aliases WHERE model_id = ?", (manifest.id,))
        self._notify("ai.model.removed", {"model": manifest.id, "by": by})

    # -- lifecycle -------------------------------------------------------
    def _write_status(self, model_id: str, status: str, reason: str = "", **extra) -> None:
        row = self._db.query_one("SELECT data FROM ai_models WHERE id = ?", (model_id,))
        if row is None:
            return
        data = json.loads(row["data"])
        data["lifecycle"] = dict({k: v for k, v in data.get("lifecycle", {}).items() if k not in ("reason", "error")},
                                 status=status, since=time.time(), **({"reason": reason} if reason else {}), **extra)
        self._db.execute("UPDATE ai_models SET data = ?, status = ?, updated = ? WHERE id = ?", (json.dumps(data), status, time.time(), model_id))

    def transition(self, model_id: str, status: str, *, reason: str = "", **extra) -> str:
        """Move a model along its lifecycle. Illegal moves raise; repeating the current state is a no-op."""
        model_id = self.resolve(model_id)
        if status not in LIFECYCLE:
            raise SchemaValidationError(f"unknown lifecycle state '{status}'")
        with self._lock:
            current = self.get(model_id).status
            if current == status:
                return current
            if status not in TRANSITIONS[current]:
                raise SchemaValidationError(f"model '{model_id}' cannot go from {current} to {status}")
            self._write_status(model_id, status, reason, **extra)
        self._notify("ai.model.state", {"model": model_id, "from": current, "to": status, "reason": reason})
        return current

    def quarantine(self, model_id: str, reason: str, *, by: str) -> None:
        manifest = self.get(model_id)
        if manifest.status == "quarantined":
            return
        self._write_status(manifest.id, "quarantined", reason, by=by)  # allowed from any state: it is a safety stop
        self._notify("ai.model.quarantined", {"model": manifest.id, "reason": reason, "by": by})

    def release(self, model_id: str, *, by: str, note: str = "") -> None:
        if not self._is_admin(by):
            raise PermissionDenied("only the operator may release a quarantined model")
        manifest = self.get(model_id)
        if manifest.format in UNSAFE_FORMATS:
            raise PermissionDenied("this format can execute code when loaded and is never released; convert the model instead")
        problem = self.validate(manifest.id, deep=True, quarantine=False)
        if problem:
            raise SchemaValidationError(f"model still fails validation: {problem}")
        self.transition(manifest.id, "available", reason=note or f"released by {by}")

    def deprecate(self, model_id: str, *, by: str, replacement: Optional[str] = None) -> None:
        if not self._is_admin(by):
            raise PermissionDenied("only the operator may deprecate a model")
        self.transition(model_id, "deprecated", reason=f"deprecated by {by}", replacement=replacement)

    # -- integrity -------------------------------------------------------
    @staticmethod
    def _hash(files: dict) -> str:
        if files.get("kind") == "directory":
            return tree_hash(files["path"], files.get("members") or [])
        return sha256_file(files["path"])

    def validate(self, model_id: str, *, deep: bool = False, quarantine: bool = True) -> Optional[str]:
        """Check that a model's files are present and unchanged. Returns the problem, or ``None``.

        The first deep validation pins the SHA-256; any later difference is
        treated as tampering and quarantines the model.
        """
        manifest = self.get(model_id)
        files, problem = manifest.files, None
        if manifest.format in UNSAFE_FORMATS:
            problem = "unsafe format"
        elif files.get("path"):
            path = files["path"]
            if not os.path.exists(path):
                self._write_status(manifest.id, "unavailable", "files are missing")
                return "files are missing"
            if files.get("kind") != "directory" and os.path.getsize(path) != files.get("sizeBytes"):
                problem = "file size changed since registration"
            elif self._verify and (deep or not files.get("sha256")):
                digest = self._hash(files)
                if files.get("sha256") and digest != files["sha256"]:
                    problem = "checksum mismatch: the file is not the one that was registered"
                elif not files.get("sha256"):
                    data = manifest.to_dict()
                    data["files"] = dict(files, sha256=digest, verifiedAt=time.time())
                    self._save(ModelManifest.from_dict(data), by="system", new_revision=False)
        if problem and quarantine:
            self.quarantine(manifest.id, problem, by="ares")
        elif not problem and manifest.status in ("discovered", "validated", "registered"):
            self._write_status(manifest.id, "available", "validated")
        return problem

    # -- discovery -------------------------------------------------------
    def scan(self, directories: List[str], *, by: str = "system") -> dict:
        """Register what is found, refresh what changed, mark what disappeared. Never loads anything."""
        report = {"added": [], "updated": [], "unchanged": [], "missing": [], "quarantined": [], "problems": {}}
        seen = set()
        roots = [os.path.realpath(d) for d in directories]
        for root in roots:
            for found in discover(root):
                problem, note = found.pop("_problem", None), found.pop("_note", None)
                found.setdefault("supportedTasks", list(tasks_for(found["category"])))
                found["provenance"] = {"source": "scan", "root": root, "discoveredAt": time.time()}
                found = {k: v for k, v in found.items() if v is not None}
                model_id = found["id"]
                seen.add(model_id)
                if note:
                    report["problems"][model_id] = note
                if self.has(model_id):
                    current = self.get(model_id)
                    old, new = current.files, found["files"]
                    same = old.get("sizeBytes") == new.get("sizeBytes") and (old.get("quickHash") == new.get("quickHash") or new.get("kind") == "directory" and old.get("mtime") == new.get("mtime"))
                    if same and current.status != "unavailable":
                        report["unchanged"].append(model_id)
                        continue
                    data = current.to_dict()
                    if same:  # came back
                        self._write_status(model_id, "available", "files found again")
                        report["updated"].append(model_id)
                        continue
                    if old.get("sha256"):  # contents changed under a pinned checksum
                        self.quarantine(model_id, "file changed on disk since it was validated", by="ares")
                        report["quarantined"].append(model_id)
                        continue
                    for key in _SCAN_OWNED:
                        data[key] = found.get(key, data.get(key))
                    self._save(ModelManifest.from_dict(data), by=by, note="rescanned")
                    report["updated"].append(model_id)
                    continue
                manifest = ModelManifest.from_dict(found)
                if problem:
                    manifest.lifecycle = {"status": "quarantined", "reason": problem, "since": time.time()}
                    report["quarantined"].append(model_id)
                    report["problems"][model_id] = problem
                else:
                    manifest.lifecycle = {"status": "available", "since": time.time()}
                    report["added"].append(model_id)
                self._save(manifest, by=by, note="discovered")
                self._notify("ai.model.discovered", {"model": model_id, "category": manifest.category, "format": manifest.format,
                                                     "status": manifest.status})
        for manifest in self.list():
            path = manifest.files.get("path")
            scanned = path and any(os.path.realpath(path).startswith(r + os.sep) for r in roots)
            if scanned and manifest.id not in seen and manifest.status not in ("unavailable", "deprecated"):
                self._write_status(manifest.id, "unavailable", "files are missing")
                report["missing"].append(manifest.id)
        report["duplicates"] = self.duplicates()
        self._obs.emit("ai.registry.scanned", {k: (len(v) if isinstance(v, list) else v) for k, v in report.items() if k != "problems"})
        return report

    # -- facts learned at runtime ----------------------------------------
    def record_memory(self, model_id: str, measured_mb: float) -> None:
        manifest = self.get(model_id)
        data = manifest.to_dict()
        data["memory"] = dict(manifest.memory, measuredMB=round(measured_mb), measuredAt=time.time())
        self._save(ModelManifest.from_dict(data), by="system", new_revision=False)

    def record_benchmark(self, model_id: str, name: str, result: dict) -> None:
        manifest = self.get(model_id)
        data = manifest.to_dict()
        data["benchmarks"] = dict(manifest.benchmarks, **{name: result})
        self._save(ModelManifest.from_dict(data), by="system", new_revision=False)
