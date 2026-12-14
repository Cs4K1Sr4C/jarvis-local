"""Speech-to-text front end (microphone capture + NVIDIA Parakeet).

Audio and model libraries (sounddevice, keyboard, torch, NeMo) are imported
lazily so the module can be imported without them; the hardware-independent
logic — endpointing and partial-transcript stabilisation — lives in
:mod:`jarvis_speech.recognition`.
"""

import logging
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from jarvis_speech.providers import ParakeetProvider
from jarvis_speech.recognition import SilenceEndpointer, StreamingTranscriber

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class JarvisSTTConfig:
    # Audio
    sample_rate: int = 16000
    chunk_duration: float = 0.05  # seconds (silence detection chunk size)
    # Silence mode: how long to wait for speech to begin before giving up.
    buffer_duration: float = 3.0
    silence_threshold: float = 0.01  # amplitude threshold for silence
    min_silence_duration: float = (
        0.6  # seconds of silence after speech to stop recording (silence mode)
    )
    # Silence mode: hard cap on one utterance, however long the speaker continues.
    max_utterance_duration: float = 30.0

    # UX
    push_to_talk_key: str = "space"

    # Model
    model_name: str = "nvidia/parakeet-tdt-0.6b-v2"


class JarvisSTT:
    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        chunk_duration: float = 0.05,
        buffer_duration: float = 3.0,
        silence_threshold: float = 0.01,
        min_silence_duration: float = 0.6,
        push_to_talk_key: str = "space",
        model_name: str = "nvidia/parakeet-tdt-0.6b-v2",
        shutdown_event: threading.Event = None,
        max_utterance_duration: float = 30.0,
        provider=None,
    ):
        self.config = JarvisSTTConfig(
            sample_rate=sample_rate,
            chunk_duration=chunk_duration,
            buffer_duration=buffer_duration,
            silence_threshold=silence_threshold,
            min_silence_duration=min_silence_duration,
            max_utterance_duration=max_utterance_duration,
            push_to_talk_key=push_to_talk_key,
            model_name=model_name,
        )

        self._stop_event = shutdown_event if shutdown_event is not None else threading.Event()

        self.provider = provider or ParakeetProvider(self.config.model_name, sample_rate=sample_rate)
        logger.info("Initializing JarvisSTT | model=%s", self.config.model_name)
        self.provider.load()
        self.device = getattr(self.provider, "device", None)
        logger.info("JarvisSTT ready | device=%s", self.device)

    @property
    def asr_model(self):
        return getattr(self.provider, "model", None)

    def stop(self):
        """Signal all blocking STT calls to abort as soon as possible."""
        logger.info("Shutdown: STT stop() called.")
        self._stop_event.set()
        logger.info("Shutdown: STT stop() complete.")

    def record_push_to_talk(self) -> np.ndarray:
        import keyboard
        import sounddevice as sd

        logger.info("STT can start PUSH-TO-TALK.")
        print(f"Hold '{self.config.push_to_talk_key}' and start talking...")

        sr = self.config.sample_rate
        blocksize = int(sr * self.config.chunk_duration)

        start_evt = threading.Event()
        stop_evt = threading.Event()

        def key_worker():
            # Wait for key press — also bail if shutdown fires
            while not keyboard.is_pressed(self.config.push_to_talk_key):
                if self._stop_event.is_set():
                    start_evt.set()   # unblock start_evt.wait() below
                    stop_evt.set()    # signal the stream to stop immediately
                    return
                time.sleep(0.001)
            start_evt.set()

            # Wait for key release — also bail if shutdown fires
            while keyboard.is_pressed(self.config.push_to_talk_key):
                if self._stop_event.is_set():
                    stop_evt.set()
                    return
                time.sleep(0.001)
            stop_evt.set()

        threading.Thread(target=key_worker, daemon=True, name="stt-key-worker").start()

        chunks = bytearray()
        started_logged = False

        def callback(indata, frames, time_info, status):
            nonlocal started_logged, chunks

            if not start_evt.is_set():
                return

            if not started_logged:
                started_logged = True
                logger.info("STT Started capturing audio.")

            # Abort stream if shutdown fired or key released
            if self._stop_event.is_set() or stop_evt.is_set():
                raise sd.CallbackStop()

            chunks.extend(indata)

        with sd.RawInputStream(
            samplerate=sr,
            blocksize=blocksize,
            channels=1,
            dtype="int16",
            latency="low",
            callback=callback,
        ):
            # Wait for key press, but wake up every 50ms to check shutdown
            while not start_evt.is_set():
                if self._stop_event.is_set():
                    logger.info("Shutdown: STT push-to-talk aborted before keypress.")
                    return np.array([], dtype=np.float32)
                time.sleep(0.05)

            while not stop_evt.is_set():
                if self._stop_event.is_set():
                    break
                sd.sleep(5)

        if self._stop_event.is_set():
            logger.info("Shutdown: STT push-to-talk recording aborted.")
            return np.array([], dtype=np.float32)

        logger.info("STT Finished capturing audio.")

        if not chunks:
            return np.array([], dtype=np.float32)

        audio_i16 = np.frombuffer(chunks, dtype=np.int16)
        audio_f32 = audio_i16.astype(np.float32) / 32768.0
        return audio_f32

    def record_until_silence(self, audio_tap: Optional[Callable[[Callable[[], np.ndarray]], None]] = None) -> np.ndarray:
        """Record until the speaker pauses. Returns an empty array if nobody spoke.

        ``audio_tap`` is handed a function returning the audio captured so far,
        which the streaming transcriber polls for partial results.
        """
        import sounddevice as sd

        buffer = []
        endpointer = SilenceEndpointer(
            chunk_s=self.config.chunk_duration,
            silence_threshold=self.config.silence_threshold,
            min_silence_s=self.config.min_silence_duration,
            max_initial_silence_s=self.config.buffer_duration,
            max_utterance_s=self.config.max_utterance_duration,
        )
        done = threading.Event()

        def callback(indata, frames, time_info, status):
            # Abort stream immediately on shutdown
            if self._stop_event.is_set():
                raise sd.CallbackStop()

            audio = indata[:, 0] if indata.ndim > 1 else indata.flatten()
            buffer.append(audio.copy())
            if endpointer.feed(float(np.max(np.abs(audio)))):
                done.set()

        def captured() -> np.ndarray:
            chunks = list(buffer)  # snapshot: the audio callback keeps appending
            return np.concatenate(chunks) if chunks else np.array([], dtype=np.float32)

        if audio_tap is not None:
            audio_tap(captured)

        with sd.InputStream(
            samplerate=self.config.sample_rate,
            blocksize=int(self.config.sample_rate * self.config.chunk_duration),
            channels=1,
            dtype="float32",
            callback=callback,
        ):
            while not done.is_set():
                sd.sleep(int(self.config.chunk_duration * 1000))
                if self._stop_event.is_set():
                    logger.info("Shutdown: STT silence-mode recording aborted.")
                    break

        if endpointer.reason == "no_speech":
            return np.array([], dtype=np.float32)
        if endpointer.reason == "max_duration":
            logger.info("STT reached the maximum utterance duration.")
        return captured()

    def _transcribe(self, audio: np.ndarray) -> str:
        return self.provider.transcribe(audio)

    def transcribe_user_audio(self, *, push_to_talk: bool, on_partial: Optional[Callable[[str], None]] = None) -> str:
        """Capture one utterance and return its transcript.

        With ``on_partial`` (silence mode only) the growing recording is
        transcribed in the background and the callback receives the stabilised
        prefix as it settles; the returned text is always a final pass over the
        complete recording.
        """
        if self._stop_event.is_set():
            return ""

        if push_to_talk:
            audio = self.record_push_to_talk()
        else:
            streamer = None
            if on_partial is not None:
                streamer = StreamingTranscriber(
                    self._transcribe, sample_rate=self.config.sample_rate, on_partial=on_partial
                )
            logger.info("STT Started capturing audio.")
            try:
                audio = self.record_until_silence(audio_tap=streamer.start if streamer else None)
            finally:
                if streamer is not None:
                    streamer.stop()
            logger.info("STT Finished capturing audio.")

        if audio.size == 0:
            return ""

        if self._stop_event.is_set():
            return ""

        logger.info("STT Started transcribing.")
        text = self._transcribe(audio)
        logger.info("STT Finished transcribing.")
        return text.strip()


if __name__ == "__main__":
    import time

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    push_to_talk = True  # set False to use silence-stop mode

    stt = JarvisSTT(
        # override defaults here if needed:
        # device=None,  # auto cuda/cpu
        # device="cpu",
        # push_to_talk_key="space",
        # silence_threshold=0.01,
        # min_silence_duration=0.6,
    )

    try:
        print(
            f"Sequential transcription started (Model: {stt.config.model_name})... Press Ctrl+C to stop."
        )

        while True:
            record_start = time.time()

            if push_to_talk:
                audio = stt.record_push_to_talk()
            else:
                print(
                    time.strftime("%H-%M-%S-", time.localtime())
                    + f"{int((time.time() % 1) * 1000):03d}: STT Started capturing audio."
                )
                audio = stt.record_until_silence()
                print(
                    time.strftime("%H-%M-%S-", time.localtime())
                    + f"{int((time.time() % 1) * 1000):03d}: STT Finished capturing audio."
                )

            record_end = time.time()

            if audio.size == 0:
                continue

            record_duration_ms = (record_end - record_start) * 1000
            print(f"Total recording time: {record_duration_ms:.3f} ms")

            transcribe_start = time.time()
            print(
                time.strftime("%H-%M-%S-", time.localtime())
                + f"{int((time.time() % 1) * 1000):03d}: STT Started transcribing."
            )

            text = stt.transcribe_user_audio(push_to_talk=push_to_talk)

            transcribe_end = time.time()
            print(
                time.strftime("%H-%M-%S-", time.localtime())
                + f"{int((time.time() % 1) * 1000):03d}: STT Finished transcribing."
            )

            transcribe_duration_ms = (transcribe_end - transcribe_start) * 1000
            print(f"Total transcription time: {transcribe_duration_ms:.3f} ms")

            print(text.strip())

    except KeyboardInterrupt:
        print("Stopping STT...")
        stt.stop()