"""Who spoke when (diarization), and — only with recorded consent — who it was (identification).

Both rest on one thing: a local speaker-embedding model that turns a stretch of speech into a vector, close to other
vectors of the same voice. The model is an ordinary registered model (category ``audio``, capability
``speaker-embedding``), reached through the gateway like every other; assign it to the ``speaker`` workload.

* **Diarization** embeds each stretch of speech, groups the vectors by similarity and names the groups "speaker 1", "speaker 2"
  in order of appearance. Nothing is stored.
* **Identification** compares a group with enrolled voiceprints. A voiceprint is biometric data, so: it exists only after
  the operator enrols a person *and states that the person consented*; only the vector is kept, never the recording; it
  can be deleted at any time; and identification is off until it is switched on.
"""
from __future__ import annotations

import json
import time
from typing import List, Optional, Sequence

import numpy as np

from jarvis_ai.contracts import AIError, ModelUnavailable
from jarvis_ai.speech import SAMPLE_RATE, resample, wav_array
from jarvis_core.errors import NotFound, PermissionDenied, SchemaValidationError

_MIGRATIONS = ["""
CREATE TABLE ai_speakers (
    name TEXT PRIMARY KEY, model TEXT NOT NULL, vector TEXT NOT NULL, samples INTEGER NOT NULL, seconds REAL NOT NULL,
    consent_by TEXT NOT NULL, consent_at REAL NOT NULL, updated REAL NOT NULL);
"""]

MIN_SPEECH_S = 0.6  # shorter stretches do not carry enough of a voice to embed
WINDOW_S, HOP_S = 2.0, 1.0
SAME_SPEAKER = 0.42  # cosine similarity above which two stretches are taken to be one voice
IDENTIFY = 0.5  # and above which a group is taken to be an enrolled person


# -- features ----------------------------------------------------------------

def _mel_filters(bins: int, fft: int, rate: int, low: float = 20.0) -> np.ndarray:
    def mel(f):
        return 1127.0 * np.log(1.0 + np.asarray(f, dtype=np.float64) / 700.0)

    edges = np.linspace(mel(low), mel(rate / 2), bins + 2)
    freqs = mel(np.arange(fft // 2 + 1) * rate / fft)
    left, centre, right = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    up, down = (freqs - left) / (centre - left), (right - freqs) / (right - centre)
    return np.maximum(0.0, np.minimum(up, down)).astype(np.float32)


def fbank(audio: np.ndarray, rate: int = SAMPLE_RATE, *, bins: int = 80, frame_ms: float = 25.0, shift_ms: float = 10.0) -> np.ndarray:
    """Kaldi-style log mel filterbank features with mean normalisation — what speaker models are trained on.

    ``audio`` is mono float in [-1, 1]. Returns frames × bins (float32); zero frames if the audio is shorter than one frame.
    """
    samples = np.asarray(audio, dtype=np.float32) * 32768.0
    length, shift = int(rate * frame_ms / 1000), int(rate * shift_ms / 1000)
    if samples.size < length:
        return np.zeros((0, bins), dtype=np.float32)
    count = 1 + (samples.size - length) // shift
    index = np.arange(length)[None, :] + shift * np.arange(count)[:, None]
    frames = samples[index]
    frames = frames - frames.mean(axis=1, keepdims=True)
    frames = np.concatenate([frames[:, :1] * (1 - 0.97), frames[:, 1:] - 0.97 * frames[:, :-1]], axis=1)
    frames = frames * np.hamming(length).astype(np.float32)
    fft = 1 << (length - 1).bit_length()
    power = np.abs(np.fft.rfft(frames, n=fft, axis=1)) ** 2
    features = np.log(np.maximum(power @ _mel_filters(bins, fft, rate).T, np.finfo(np.float32).eps)).astype(np.float32)
    return features - features.mean(axis=0, keepdims=True)


def speech_regions(audio: np.ndarray, rate: int = SAMPLE_RATE, *, frame_ms: float = 30.0, pad_ms: float = 150.0,
                   gap_ms: float = 350.0) -> List[tuple]:
    """(start, end) in seconds of the stretches that carry sound, by energy against the recording's own noise floor."""
    size = int(rate * frame_ms / 1000)
    count = len(audio) // size
    if count == 0:
        return []
    energy = np.sqrt((audio[:count * size].reshape(count, size) ** 2).mean(axis=1))
    floor, top = float(np.percentile(energy, 10)), float(energy.max())
    if top < 1e-4:
        return []
    active = energy > max(0.004, min(floor * 3.0, top * 0.5))
    regions, start = [], None
    for i, on in enumerate(list(active) + [False]):
        if on and start is None:
            start = i
        elif not on and start is not None:
            regions.append([start * frame_ms / 1000, i * frame_ms / 1000])
            start = None
    merged: List[list] = []
    for begin, end in regions:
        if merged and begin - merged[-1][1] <= gap_ms / 1000:
            merged[-1][1] = end
        else:
            merged.append([begin, end])
    total = len(audio) / rate
    return [(max(0.0, round(b - pad_ms / 1000, 2)), min(total, round(e + pad_ms / 1000, 2))) for b, e in merged]


# -- grouping -----------------------------------------------------------------

def cluster(vectors: np.ndarray, *, threshold: float = SAME_SPEAKER, max_speakers: Optional[int] = None) -> List[int]:
    """Average-linkage agglomerative clustering on cosine similarity. Returns one group index per vector, by order of appearance."""
    count = len(vectors)
    if count == 0:
        return []
    groups = [[i] for i in range(count)]
    similarity = np.asarray(vectors) @ np.asarray(vectors).T
    while len(groups) > 1:
        best, pair = -2.0, None
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                score = float(similarity[np.ix_(groups[a], groups[b])].mean())
                if score > best:
                    best, pair = score, (a, b)
        if best < threshold and not (max_speakers and len(groups) > max_speakers):
            break
        a, b = pair
        groups[a] += groups.pop(b)
    order = sorted(groups, key=min)
    labels = [0] * count
    for label, members in enumerate(order):
        for member in members:
            labels[member] = label
    return labels


class SpeakerService:
    def __init__(self, gateway, db, settings, obs, *, is_admin):
        self._gateway, self._db, self._settings, self._obs, self._is_admin = gateway, db, settings, obs, is_admin
        db.migrate("ai_speakers", _MIGRATIONS)

    # -- embeddings ---------------------------------------------------------
    async def _embed(self, audio: np.ndarray, spans: Sequence[tuple], model: Optional[str]) -> tuple:
        features, kept = [], []
        for index, (start, end) in enumerate(spans):
            matrix = fbank(audio[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)])
            if len(matrix) >= int(MIN_SPEECH_S * 100) - 2:
                features.append(matrix)
                kept.append(index)
        if not features:
            return np.zeros((0, 1), dtype=np.float32), [], None
        vectors, used = await self._gateway.invoke("speaker_embedding", features, model=model, workload="speaker")
        return np.asarray(vectors, dtype=np.float32), kept, used

    @staticmethod
    def _load(audio: bytes) -> np.ndarray:
        samples, rate = wav_array(audio)
        return resample(samples, rate, SAMPLE_RATE)

    # -- diarization --------------------------------------------------------
    async def diarize(self, audio: bytes, *, segments: Optional[List[dict]] = None, max_speakers: Optional[int] = None,
                      threshold: Optional[float] = None, identify: Optional[bool] = None, model: Optional[str] = None) -> dict:
        """Group speech by voice: the audible stretches are cut into short windows, embedded and clustered. Transcript
        ``segments`` (start, end, text), when given, each get the ``speaker`` who talks for most of that segment."""
        samples = self._load(audio)
        total = len(samples) / SAMPLE_RATE
        spans = []
        for begin, end in speech_regions(samples):
            at = begin
            while end - at > WINDOW_S * 1.5:
                spans.append((round(at, 2), round(at + WINDOW_S, 2)))
                at += HOP_S
            spans.append((round(at, 2), round(end, 2)))
        vectors, kept, used = await self._embed(samples, spans, model)
        labels = cluster(vectors, threshold=threshold or SAME_SPEAKER, max_speakers=max_speakers)
        by_span = dict(zip(kept, labels))
        # A stretch too short to embed takes the voice of its nearest neighbour in time.
        for index in range(len(spans)):
            if index not in by_span and kept:
                nearest = min(kept, key=lambda k: abs(spans[k][0] - spans[index][0]))
                by_span[index] = by_span[nearest]
        count = (max(labels) + 1) if labels else 0
        centroids = []
        for label in range(count):
            mean = vectors[[i for i, l in enumerate(labels) if l == label]].mean(axis=0)
            centroids.append(mean / max(float(np.linalg.norm(mean)), 1e-12))
        names = [f"speaker {label + 1}" for label in range(count)]
        identified = {}
        wanted = self.identification_enabled() if identify is None else (identify and self.identification_enabled())
        if wanted and centroids:
            for label, centroid in enumerate(centroids):
                match = self._match(centroid, used)
                if match and match["name"] not in identified.values():
                    identified[label] = match["name"]
                    names[label] = match["name"]
        turns: List[dict] = []
        for index, (begin, end) in enumerate(spans):
            if index not in by_span:
                continue
            name = names[by_span[index]]
            if turns and turns[-1]["speaker"] == name and begin - turns[-1]["end"] < 1.0:
                turns[-1]["end"] = round(max(turns[-1]["end"], end), 2)
            else:
                turns.append({"speaker": name, "start": round(begin, 2), "end": round(end, 2)})
        speakers = []
        for label in range(count):
            mine = [t for t in turns if t["speaker"] == names[label]]  # merged turns: overlapping windows are not counted twice
            speakers.append({"speaker": names[label], "identified": label in identified,
                             "seconds": round(sum(t["end"] - t["start"] for t in mine), 2), "turns": len(mine)})
        result = {"speakers": speakers, "turns": turns, "model": used, "duration_s": round(total, 2),
                  "identification": "on" if wanted else "off"}
        if segments:
            labelled = []
            for segment in segments:
                begin, end = float(segment.get("start") or 0), float(segment.get("end") or 0)
                share: dict = {}
                for turn in turns:
                    overlap = min(end, turn["end"]) - max(begin, turn["start"])
                    if overlap > 0:
                        share[turn["speaker"]] = share.get(turn["speaker"], 0.0) + overlap
                labelled.append(dict(segment, **({"speaker": max(share, key=share.get)} if share else {})))
            result["segments"] = labelled
        return result

    # -- identification, with consent ---------------------------------------
    def identification_enabled(self) -> bool:
        return bool(self._settings.get("speaker_identification", False))

    def set_identification(self, enabled: bool, *, by: str) -> bool:
        self._settings.set("speaker_identification", bool(enabled), by=by, note="speaker identification " + ("on" if enabled else "off"))
        return bool(enabled)

    def _match(self, vector: np.ndarray, model: Optional[str]) -> Optional[dict]:
        best = None
        for row in self._db.query("SELECT name, model, vector FROM ai_speakers"):
            if model and row["model"] != model:  # vectors from different models are not comparable
                continue
            score = float(np.dot(vector, np.asarray(json.loads(row["vector"]), dtype=np.float32)))
            if score >= IDENTIFY and (best is None or score > best["score"]):
                best = {"name": row["name"], "score": round(score, 3)}
        return best

    async def enroll(self, name: str, audio: bytes, *, consent: bool, by: str, model: Optional[str] = None) -> dict:
        """Store a voiceprint for ``name``. ``consent`` must be True: the operator states that this person agreed."""
        if not self._is_admin(by):
            raise PermissionDenied("only the operator may enrol a voice")
        name = " ".join(str(name or "").split())
        if not name or len(name) > 60:
            raise SchemaValidationError("a speaker needs a name of at most 60 characters")
        if consent is not True:
            raise PermissionDenied("a voiceprint is biometric data: it is stored only with the person's explicit consent (consent: true)")
        samples = self._load(audio)
        regions = speech_regions(samples)
        spoken = sum(e - b for b, e in regions)
        if spoken < 2.0:
            raise SchemaValidationError(f"the recording holds {spoken:.1f} s of speech; at least 2 s are needed to enrol a voice")
        vectors, kept, used = await self._embed(samples, regions, model)
        if not kept:
            raise SchemaValidationError("no stretch of speech in the recording is long enough to enrol a voice")
        weights = np.asarray([regions[i][1] - regions[i][0] for i in kept], dtype=np.float32)
        mean = (vectors * weights[:, None]).sum(axis=0)
        existing = self._db.query_one("SELECT model, vector, samples, seconds FROM ai_speakers WHERE name = ?", (name,))
        count, seconds = 1, spoken
        if existing and existing["model"] == used:  # a further recording refines the voiceprint
            mean = mean / max(float(np.linalg.norm(mean)), 1e-12) * spoken + \
                np.asarray(json.loads(existing["vector"]), dtype=np.float32) * existing["seconds"]
            count, seconds = existing["samples"] + 1, existing["seconds"] + spoken
        mean = mean / max(float(np.linalg.norm(mean)), 1e-12)
        now = time.time()
        with self._db.transaction():
            self._db.execute("DELETE FROM ai_speakers WHERE name = ?", (name,))
            self._db.execute("INSERT INTO ai_speakers (name, model, vector, samples, seconds, consent_by, consent_at, updated) "
                             "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                             (name, used, json.dumps([round(float(v), 6) for v in mean]), count, round(seconds, 2), by, now, now))
        self._obs.emit("ai.speaker.enrolled", {"name": name, "model": used, "by": by, "samples": count})
        return {"name": name, "model": used, "samples": count, "seconds": round(seconds, 2)}

    def forget(self, name: str, *, by: str) -> None:
        if not self._is_admin(by):
            raise PermissionDenied("only the operator may delete a voiceprint")
        if not self._db.query_one("SELECT name FROM ai_speakers WHERE name = ?", (name,)):
            raise NotFound(f"no enrolled speaker '{name}'")
        self._db.execute("DELETE FROM ai_speakers WHERE name = ?", (name,))
        self._obs.emit("ai.speaker.forgotten", {"name": name, "by": by})

    def enrolled(self) -> List[dict]:
        return [dict(row) for row in self._db.query(
            "SELECT name, model, samples, seconds, consent_by, consent_at, updated FROM ai_speakers ORDER BY name")]

    async def identify(self, audio: bytes, *, model: Optional[str] = None) -> dict:
        """Whose voice is this recording, among the enrolled? Refused while identification is switched off."""
        if not self.identification_enabled():
            raise PermissionDenied("speaker identification is switched off")
        samples = self._load(audio)
        regions = speech_regions(samples)
        vectors, kept, used = await self._embed(samples, regions, model)
        if not kept:
            return {"speaker": None, "score": None, "model": used}
        mean = vectors.mean(axis=0)
        match = self._match(mean / max(float(np.linalg.norm(mean)), 1e-12), used)
        return {"speaker": match["name"] if match else None, "score": match["score"] if match else None, "model": used}

    def describe(self) -> dict:
        try:
            route = self._gateway._route("@default", None, None, category="audio", workload="speaker")
            candidates = [c.manifest.id for c in route.candidates if "speaker-embedding" in (c.manifest.capabilities or [])]
        except AIError:
            candidates = []
        return {"identification": self.identification_enabled(), "enrolled": self.enrolled(), "models": candidates}


__all__ = ["SpeakerService", "fbank", "cluster", "speech_regions", "ModelUnavailable"]
