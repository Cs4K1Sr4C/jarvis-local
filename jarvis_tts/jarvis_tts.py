"""Text-to-speech front end.

``JarvisTTS`` keeps the interface the application has always used
(``speak(text)``, ``stop()``, the waveform websocket for the UI) but is now a
thin composition of three parts from :mod:`jarvis_speech`:

* a :class:`PlaybackSink` — the sound-device player thread and the websocket
  that streams the block being played to the arc-reactor visualiser;
* a synthesis provider (Pocket TTS by default);
* a :class:`~jarvis_speech.orchestrator.SpeechProcessingManager`, exposed as
  ``JarvisTTS.pipeline``, which chunks streamed text and runs emotion-weighted
  synthesis on its own worker thread.

sounddevice, websockets and Pocket TTS are imported lazily so this module can
be imported (and the composition tested) on machines without audio hardware.
"""

import asyncio
import json
import logging
import queue
import threading
import time
from typing import Callable, Optional

import numpy as np

from jarvis_core.config import SpeechConfig
from jarvis_core.tracing import Observability
from jarvis_speech.dsp import fade_out
from jarvis_speech.orchestrator import SpeechProcessingManager
from jarvis_speech.profiles import VoiceProfileManager
from jarvis_speech.providers import PocketTTSProvider, ProviderRegistry

logger = logging.getLogger(__name__)

_END_OF_UTTERANCE = object()


class PlaybackSink:
    """Plays blocks on the default output device and mirrors them to the UI websocket."""

    def __init__(
        self,
        sample_rate: int,
        block_size: int,
        *,
        ui_enabled: bool = False,
        stop_event: Optional[threading.Event] = None,
        websocket_host: str = "localhost",
        websocket_port: int = 8765,
    ):
        self.sample_rate = int(sample_rate)
        self.block_size = int(block_size)
        self.block_duration = self.block_size / self.sample_rate
        self.ui_enabled = ui_enabled
        self.audio_queue: "queue.Queue" = queue.Queue()
        self.latest_block: Optional[np.ndarray] = None
        self.is_playing = False
        self._stop_event = stop_event if stop_event is not None else threading.Event()
        self._flush_lock = threading.Lock()
        self._last_sample = 0.0

        self.websocket_host = websocket_host
        self.websocket_port = websocket_port
        self.websocket_clients = set()
        self.websocket_loop = None
        self._websocket_server = None  # kept so stop() can close it

        self._player_thread = threading.Thread(target=self._audio_player_thread, daemon=True, name="tts-player")
        self._player_thread.start()
        self._sender_thread = None
        if self.ui_enabled:
            self._sender_thread = threading.Thread(
                target=self._websocket_sender_thread, daemon=True, name="tts-ws-sender"
            )
            self._sender_thread.start()

    # -- AudioSink --------------------------------------------------------
    def write(self, block: np.ndarray) -> None:
        self.audio_queue.put(block)

    def mark(self, callback: Callable[[], None]) -> None:
        self.audio_queue.put(callback)

    def end_of_utterance(self) -> None:
        self.audio_queue.put(_END_OF_UTTERANCE)

    def flush(self) -> None:
        """Drop everything not yet played.

        The block already handed to the device cannot be recalled; to avoid a
        click, one more block is played that fades to silence — the next
        pending block if there is one, otherwise a short glide down from the
        last sample played — instead of cutting the waveform mid-cycle.
        """
        with self._flush_lock:
            tail = None
            while True:
                try:
                    item = self.audio_queue.get_nowait()
                except queue.Empty:
                    break
                if tail is None and isinstance(item, np.ndarray):
                    tail = item
            if tail is not None:
                self.audio_queue.put(fade_out(tail, 1000.0 * self.block_duration, self.sample_rate))
            elif abs(self._last_sample) > 1e-4:
                # Nothing was pending: glide from where the waveform stopped down to zero.
                ramp = np.full(self.block_size, self._last_sample, dtype=np.float32)
                self.audio_queue.put(fade_out(ramp, 1000.0 * self.block_duration, self.sample_rate))
            self.audio_queue.put(_END_OF_UTTERANCE)

    # -- lifecycle --------------------------------------------------------
    def stop(self) -> None:
        """Stop playback threads and the websocket server. Safe to call more than once."""
        self._stop_event.set()
        while True:
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break

        if self.websocket_loop is not None and self.websocket_loop.is_running():
            logger.info("Shutdown: closing TTS websocket clients...")
            for ws in list(self.websocket_clients):
                asyncio.run_coroutine_threadsafe(ws.close(), self.websocket_loop)
            # Closing the server resolves server.wait_closed() inside
            # run_server(), letting run_until_complete() finish cleanly.
            if self._websocket_server is not None:
                self.websocket_loop.call_soon_threadsafe(self._websocket_server.close)

        for label, thread in (("player", self._player_thread), ("sender", self._sender_thread)):
            if thread is not None and thread.is_alive() and thread is not threading.current_thread():
                logger.info("Shutdown: waiting for TTS %s thread...", label)
                thread.join(timeout=3)
                if thread.is_alive():
                    logger.warning("Shutdown: TTS %s thread did not exit cleanly.", label)
                else:
                    logger.info("Shutdown: TTS %s thread finished.", label)

    # -- threads ----------------------------------------------------------
    def _audio_player_thread(self):
        if self.ui_enabled and self.websocket_loop is None:
            self._start_websocket_server()

        try:
            import sounddevice as sd

            with sd.OutputStream(
                samplerate=self.sample_rate,
                channels=1,
                blocksize=self.block_size,
                dtype="float32",
                latency="low",
            ) as stream:
                while not self._stop_event.is_set():
                    try:
                        item = self.audio_queue.get(timeout=0.1)
                    except queue.Empty:
                        continue

                    if item is _END_OF_UTTERANCE:
                        self.is_playing = False
                        self.latest_block = None
                        self._last_sample = 0.0
                        logger.info("TTS playback finished.")
                    elif callable(item):
                        try:
                            item()
                        except Exception:
                            logger.exception("TTS playback marker failed")
                    else:
                        block = item.astype(np.float32, copy=False)
                        self.latest_block = block
                        self.is_playing = True
                        stream.write(block)
                        self._last_sample = float(block[-1]) if block.size else 0.0
        except Exception as e:
            if not self._stop_event.is_set():
                logger.error(f"TTS player thread error: {e}")
        finally:
            self.latest_block = None
            self.is_playing = False
            logger.info("Shutdown: TTS audio player thread exited.")

    def _websocket_sender_thread(self):
        target_interval = self.block_duration
        next_send = time.perf_counter()
        silent = np.zeros(self.block_size, dtype=np.float32).tobytes()

        while not self._stop_event.is_set():
            now = time.perf_counter()

            if now >= next_send:
                block = self.latest_block
                payload = block.tobytes() if block is not None else silent

                if self.websocket_loop is not None and self.websocket_clients:
                    for ws in list(self.websocket_clients):
                        asyncio.run_coroutine_threadsafe(self._safe_ws_send(ws, payload), self.websocket_loop)

                next_send += target_interval

            time.sleep(max(0.0, next_send - time.perf_counter() - 0.001))

        logger.info("Shutdown: TTS websocket sender thread exited.")

    async def _safe_ws_send(self, ws, payload: bytes):
        try:
            await ws.send(payload)
        except Exception as e:
            logger.debug(f"WebSocket send error: {e}")

    def _start_websocket_server(self):
        import websockets

        async def handler(websocket):
            logger.info("TTS WS client connected")
            self.websocket_clients.add(websocket)
            try:
                await websocket.send(
                    json.dumps({"type": "config", "sample_rate": self.sample_rate, "block_size": self.block_size})
                )
                await websocket.wait_closed()
            except Exception:
                pass
            finally:
                self.websocket_clients.discard(websocket)
                logger.info("TTS WS client disconnected.")

        async def run_server():
            server = await websockets.serve(handler, self.websocket_host, self.websocket_port)
            self._websocket_server = server
            logger.info(f"TTS WS server on ws://{self.websocket_host}:{self.websocket_port}")
            await server.wait_closed()
            logger.info("Shutdown: TTS WS server closed.")

        self.websocket_loop = asyncio.new_event_loop()
        threading.Thread(
            target=self.websocket_loop.run_until_complete,
            args=(run_server(),),
            daemon=True,
            name="tts-ws-server",
        ).start()


class JarvisTTS:
    def __init__(
        self,
        speaker_sample="./reference.wav",
        ui_enabled=False,
        sample_rate=24000,
        shutdown_event: threading.Event = None,
        block_size=256,
        websocket_host="localhost",
        websocket_port=8765,
        normalize=True,
        *,
        config: Optional[SpeechConfig] = None,
        obs: Optional[Observability] = None,
        profiles: Optional[VoiceProfileManager] = None,
        provider=None,
    ):
        self.BLOCK_SIZE = int(block_size)
        self.ui_enabled = ui_enabled
        self.normalize = normalize
        self._stop_event = shutdown_event if shutdown_event is not None else threading.Event()
        self._stopped = False
        self.config = config or SpeechConfig()
        self.obs = obs or Observability()

        self.provider = provider or PocketTTSProvider(default_voice=speaker_sample)
        self.provider.load()
        # The engine decides the sample rate; the ``sample_rate`` argument is
        # only a fallback for providers that do not report one.
        self.SAMPLE_RATE = int(getattr(self.provider, "sample_rate", None) or sample_rate)
        self.block_duration = self.BLOCK_SIZE / self.SAMPLE_RATE
        logger.info(
            f"TTS model ready. sample_rate={self.SAMPLE_RATE} Hz, "
            f"block_size={self.BLOCK_SIZE} samples, "
            f"block_duration={self.block_duration * 1000:.2f} ms  "
            f"({self.SAMPLE_RATE // self.BLOCK_SIZE} blocks/sec)"
        )
        # Compute the voice embedding up front so the first sentence is not delayed by it.
        self.voice_state = (
            self.provider.voice_state(speaker_sample) if hasattr(self.provider, "voice_state") else None
        )

        self.sink = PlaybackSink(
            self.SAMPLE_RATE,
            self.BLOCK_SIZE,
            ui_enabled=ui_enabled,
            stop_event=self._stop_event,
            websocket_host=websocket_host,
            websocket_port=websocket_port,
        )

        self.providers = ProviderRegistry(
            failure_threshold=self.config.provider_failure_threshold,
            cooldown_s=self.config.provider_cooldown_s,
        )
        self.providers.register(self.provider, default=True)
        self.profiles = profiles or VoiceProfileManager()
        self.pipeline = SpeechProcessingManager(
            self.config,
            self.obs,
            providers=self.providers,
            profiles=self.profiles,
            sink=self.sink,
            shutdown_event=self._stop_event,
        )
        if not normalize:
            self.pipeline.orchestrator.set_enabled("loudness", False)
        self._log_subscription = self.obs.bus.subscribe(
            lambda event: logger.info("TTS first audio chunk received."), ["speech.synth.first_audio"]
        )

    # Attributes older callers may read.
    @property
    def audio_queue(self):
        return self.sink.audio_queue

    @property
    def latest_block(self):
        return self.sink.latest_block

    @property
    def is_playing(self):
        return self.sink.is_playing

    @property
    def model(self):
        return getattr(self.provider, "_model", None)

    def speak(self, text: str):
        """Synthesise ``text`` and return once all of its audio is queued for playback."""
        if self._stop_event.is_set() or self._stopped:
            return
        logger.info("TTS received LLM response.")
        self.pipeline.say(text)
        while not self.pipeline.wait_idle(0.1, playback=False):
            if self._stop_event.is_set():
                return
        logger.info("TTS finished inference (all chunks queued).")

    def stop(self):
        """Signal all TTS threads to stop and wait for them to finish. Idempotent."""
        if self._stopped:
            return
        self._stopped = True
        logger.info("Shutdown: TTS stop() called.")
        self._stop_event.set()
        self._log_subscription.close()
        self.pipeline.stop()
        self.sink.stop()
        logger.info("Shutdown: TTS stop() complete.")


if __name__ == "__main__":
    jarvis = JarvisTTS(
        speaker_sample="./reference.wav",
        ui_enabled=True,
        block_size=256,
        normalize=True,
    )

    jarvis.speak("Sir, the Tesseract is showing signs of activity.")
    jarvis.speak("I recommend we inform Director Fury immediately.")

    print("Sleeping...")
    time.sleep(10)
    jarvis.stop()
