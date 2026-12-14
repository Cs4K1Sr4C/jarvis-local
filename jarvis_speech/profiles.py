"""Voice profiles: named, versioned bundles of synthesis parameters.

A profile describes *how* the assistant should sound in a given register —
base prosody, which providers to prefer, the reference voice and the
enhancement filter chain. Built-in presets are immutable; user profiles are
versioned (every update keeps the previous version and can be rolled back) and
persisted through the shared :class:`~jarvis_core.db.Database` when one is
supplied.
"""

import dataclasses
import json
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple

from jarvis_core.db import Database
from jarvis_core.errors import NotFound, PermissionDenied, SchemaValidationError

# (min, max) for every numeric parameter; values outside are rejected, not clamped,
# so a typo in a profile is reported instead of silently producing a different voice.
PARAMETER_RANGES: Dict[str, Tuple[float, float]] = {
    "rate": (0.7, 1.4),  # 1.0 = provider's natural speed
    "pitch_semitones": (-4.0, 4.0),
    "intonation_range": (0.0, 2.0),  # scales emotion-driven pitch movement
    "gain_db": (-12.0, 6.0),
    "pause_scale": (0.3, 2.5),
    "emphasis_strength": (0.0, 1.0),
    "rhythm_variability": (0.0, 1.0),  # how much rate may vary sentence to sentence
    "expressiveness": (0.0, 1.0),  # master scale for emotion-driven changes
    "intensity": (0.0, 1.0),  # vocal energy: scales loudness movement
}


@dataclass(frozen=True)
class VoiceProfile:
    name: str
    description: str = ""
    version: int = 1
    rate: float = 1.0
    pitch_semitones: float = 0.0
    intonation_range: float = 1.0
    gain_db: float = 0.0
    pause_scale: float = 1.0
    emphasis_strength: float = 0.5
    rhythm_variability: float = 0.4
    expressiveness: float = 0.6
    intensity: float = 0.5
    providers: Tuple[str, ...] = ()  # preference order; empty = registry default
    voice_sample: Optional[str] = None  # reference audio for voice cloning
    filters: Tuple[Mapping, ...] = ()  # e.g. ({"name": "highpass", "cutoff_hz": 70},)
    preset: bool = False

    def to_dict(self) -> dict:
        data = dataclasses.asdict(self)
        data["providers"] = list(self.providers)
        data["filters"] = [dict(f) for f in self.filters]
        return data

    @classmethod
    def from_dict(cls, data: Mapping) -> "VoiceProfile":
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise SchemaValidationError(f"voice profile: unknown field(s) {unknown}")
        values = dict(data)
        values["providers"] = tuple(values.get("providers") or ())
        values["filters"] = tuple(dict(f) for f in values.get("filters") or ())
        return cls(**values)


def validate_profile(profile: VoiceProfile) -> VoiceProfile:
    """Raise :class:`SchemaValidationError` unless every field is well-formed and in range."""
    if not isinstance(profile.name, str) or not profile.name or not profile.name.replace("_", "").replace("-", "").isalnum():
        raise SchemaValidationError("voice profile: name must be alphanumeric (with - or _)")
    for name, (low, high) in PARAMETER_RANGES.items():
        value = getattr(profile, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
            raise SchemaValidationError(f"voice profile {profile.name}: {name} must be a number")
        if not low <= value <= high:
            raise SchemaValidationError(f"voice profile {profile.name}: {name}={value} outside [{low}, {high}]")
    if not all(isinstance(p, str) and p for p in profile.providers):
        raise SchemaValidationError(f"voice profile {profile.name}: providers must be non-empty strings")
    for spec in profile.filters:
        if not isinstance(spec, Mapping) or not isinstance(spec.get("name"), str):
            raise SchemaValidationError(f"voice profile {profile.name}: each filter needs a 'name'")
    return profile


_HP = ({"name": "highpass", "cutoff_hz": 70.0},)

PRESETS: Tuple[VoiceProfile, ...] = (
    VoiceProfile("jarvis", "Default: measured, dry, composed.", rate=1.0, pitch_semitones=0.0,
                 intonation_range=0.8, pause_scale=1.0, emphasis_strength=0.45, rhythm_variability=0.3,
                 expressiveness=0.5, intensity=0.5, filters=_HP, preset=True),
    VoiceProfile("explanatory", "Clear and even, with room between ideas.", rate=0.96, pitch_semitones=0.0,
                 intonation_range=0.9, pause_scale=1.2, emphasis_strength=0.55, rhythm_variability=0.3,
                 expressiveness=0.5, intensity=0.5, filters=_HP, preset=True),
    VoiceProfile("instructional", "Deliberate, step by step.", rate=0.92, pitch_semitones=-0.2,
                 intonation_range=0.7, pause_scale=1.35, emphasis_strength=0.7, rhythm_variability=0.2,
                 expressiveness=0.4, intensity=0.55, filters=_HP, preset=True),
    VoiceProfile("casual", "Relaxed and a little livelier.", rate=1.05, pitch_semitones=0.4,
                 intonation_range=1.3, pause_scale=0.85, emphasis_strength=0.5, rhythm_variability=0.6,
                 expressiveness=0.8, intensity=0.5, filters=_HP, preset=True),
    VoiceProfile("urgent", "Fast, firm, minimal pauses.", rate=1.16, pitch_semitones=0.8,
                 intonation_range=1.1, gain_db=2.0, pause_scale=0.6, emphasis_strength=0.8,
                 rhythm_variability=0.3, expressiveness=0.8, intensity=0.9, filters=_HP, preset=True),
    VoiceProfile("reflective", "Slower and lower, unhurried.", rate=0.9, pitch_semitones=-0.6,
                 intonation_range=0.8, gain_db=-1.0, pause_scale=1.5, emphasis_strength=0.35,
                 rhythm_variability=0.5, expressiveness=0.6, intensity=0.35, filters=_HP, preset=True),
    VoiceProfile("empathetic", "Soft, warm, gentle pacing.", rate=0.93, pitch_semitones=-0.3,
                 intonation_range=0.9, gain_db=-1.5, pause_scale=1.3, emphasis_strength=0.3,
                 rhythm_variability=0.4, expressiveness=0.7, intensity=0.3, filters=_HP, preset=True),
)


class VoiceProfileManager:
    """CRUD, versioning and blending of voice profiles."""

    _MIGRATIONS = [
        """
        CREATE TABLE speech_profile_versions (
            name TEXT NOT NULL,
            version INTEGER NOT NULL,
            data TEXT NOT NULL,
            created REAL NOT NULL,
            PRIMARY KEY (name, version)
        );
        CREATE TABLE speech_profiles (
            name TEXT PRIMARY KEY,
            version INTEGER NOT NULL
        )
        """
    ]

    def __init__(self, db: Optional[Database] = None):
        self._db = db
        self._lock = threading.RLock()
        self._presets = {p.name: p for p in PRESETS}
        self._current: Dict[str, VoiceProfile] = {}
        self._history: Dict[str, Dict[int, VoiceProfile]] = {}
        if db is not None:
            db.migrate("speech", self._MIGRATIONS)
            for row in db.query("SELECT name, version, data FROM speech_profile_versions ORDER BY version"):
                profile = VoiceProfile.from_dict(json.loads(row["data"]))
                self._history.setdefault(row["name"], {})[row["version"]] = profile
            for row in db.query("SELECT name, version FROM speech_profiles"):
                self._current[row["name"]] = self._history[row["name"]][row["version"]]

    # -- reads ------------------------------------------------------------
    def get(self, name: str, version: Optional[int] = None) -> VoiceProfile:
        with self._lock:
            if name in self._presets:
                return self._presets[name]
            if name not in self._current:
                raise NotFound(f"voice profile '{name}' does not exist")
            if version is None:
                return self._current[name]
            try:
                return self._history[name][version]
            except KeyError:
                raise NotFound(f"voice profile '{name}' has no version {version}") from None

    def exists(self, name: str) -> bool:
        with self._lock:
            return name in self._presets or name in self._current

    def list(self) -> List[VoiceProfile]:
        with self._lock:
            return list(self._presets.values()) + sorted(self._current.values(), key=lambda p: p.name)

    def history(self, name: str) -> List[VoiceProfile]:
        with self._lock:
            if name in self._presets:
                return [self._presets[name]]
            if name not in self._history:
                raise NotFound(f"voice profile '{name}' does not exist")
            return [self._history[name][v] for v in sorted(self._history[name])]

    # -- writes -----------------------------------------------------------
    def create(self, profile: VoiceProfile) -> VoiceProfile:
        with self._lock:
            if self.exists(profile.name):
                raise SchemaValidationError(f"voice profile '{profile.name}' already exists")
            return self._store(dataclasses.replace(profile, version=1, preset=False))

    def update(self, name: str, /, **changes) -> VoiceProfile:
        """Apply ``changes`` as a new version; earlier versions stay retrievable."""
        with self._lock:
            current = self._mutable(name)
            for forbidden in ("name", "version", "preset"):
                if forbidden in changes:
                    raise SchemaValidationError(f"voice profile: '{forbidden}' cannot be changed")
            data = {**current.to_dict(), **changes}
            return self._store(dataclasses.replace(VoiceProfile.from_dict(data), version=self._next_version(name)))

    def rollback(self, name: str, version: int) -> VoiceProfile:
        """Make an earlier version current again (recorded as a new version, so history stays linear)."""
        with self._lock:
            self._mutable(name)
            old = self.get(name, version)
            return self._store(dataclasses.replace(old, version=self._next_version(name)))

    def clone(self, source: str, new_name: str, **changes) -> VoiceProfile:
        """Copy a profile (typically a preset) under a new name so it can be customised."""
        data = {**self.get(source).to_dict(), **changes, "name": new_name}
        return self.create(VoiceProfile.from_dict(data))

    def delete(self, name: str) -> None:
        with self._lock:
            self._mutable(name)
            del self._current[name]
            del self._history[name]
            if self._db is not None:
                with self._db.transaction():
                    self._db.execute("DELETE FROM speech_profiles WHERE name = ?", (name,))
                    self._db.execute("DELETE FROM speech_profile_versions WHERE name = ?", (name,))

    # -- composition ------------------------------------------------------
    def compose(self, weights: Mapping[str, float], *, name: str = "composed", base: Optional[str] = None) -> VoiceProfile:
        """Blend profiles: numeric parameters are the weighted mean of the inputs.

        Non-numeric fields (providers, voice sample, filters) come from ``base``
        or, by default, the highest-weighted input — averaging those is
        meaningless. The result is returned unsaved; pass it to :meth:`create`
        to keep it.
        """
        cleaned = {k: float(v) for k, v in weights.items() if v and v > 0}
        if not cleaned:
            raise SchemaValidationError("compose: at least one positive weight is required")
        total = sum(cleaned.values())
        parts = [(self.get(n), w / total) for n, w in cleaned.items()]
        anchor = self.get(base) if base else max(parts, key=lambda pw: pw[1])[0]
        numeric = {
            param: round(sum(getattr(p, param) * w for p, w in parts), 4)
            for param in PARAMETER_RANGES
        }
        description = "Blend of " + ", ".join(f"{p.name} {w:.0%}" for p, w in parts)
        return validate_profile(dataclasses.replace(
            anchor, name=name, description=description, version=1, preset=False, **numeric
        ))

    # -- internals --------------------------------------------------------
    def _mutable(self, name: str) -> VoiceProfile:
        if name in self._presets:
            raise PermissionDenied(f"'{name}' is a built-in preset; clone it to customise")
        if name not in self._current:
            raise NotFound(f"voice profile '{name}' does not exist")
        return self._current[name]

    def _next_version(self, name: str) -> int:
        return max(self._history[name]) + 1

    def _store(self, profile: VoiceProfile) -> VoiceProfile:
        validate_profile(profile)
        self._current[profile.name] = profile
        self._history.setdefault(profile.name, {})[profile.version] = profile
        if self._db is not None:
            with self._db.transaction():
                self._db.execute(
                    "INSERT INTO speech_profile_versions(name, version, data, created) VALUES (?,?,?,?)",
                    (profile.name, profile.version, json.dumps(profile.to_dict()), time.time()),
                )
                self._db.execute(
                    "INSERT INTO speech_profiles(name, version) VALUES (?, ?) "
                    "ON CONFLICT(name) DO UPDATE SET version = excluded.version",
                    (profile.name, profile.version),
                )
        return profile
