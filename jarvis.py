import asyncio
import logging
import threading
from jarvis_agents.runtime import get_runtime

from utils.args import (
    parse_arguments,
    InputMode,
    OutputMode,
    OutputInterface,
    PushToTalk,
)
from utils.logging_config import setup_logging
import sys
from pathlib import Path

from jarvis_core.errors import JarvisError

logger = logging.getLogger(__name__)

shutdown_event = threading.Event()


def resource_path(rel_path: str) -> str:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return str(base / rel_path)


async def run_blocking(fn, *args, **kwargs):
    """Await a blocking call (stdin, microphone, synthesis) without stalling the event loop.

    The loop has to stay responsive while the assistant waits for the user:
    tool calls, background agents and the control API all run on it. A daemon
    thread is used rather than the default executor because ``asyncio.run``
    joins executor threads on exit, and a thread parked in ``input()`` would
    keep the process alive after shutdown.
    """
    loop = asyncio.get_running_loop()
    future = loop.create_future()

    def deliver(setter, value):
        try:
            loop.call_soon_threadsafe(lambda: future.done() or setter(value))
        except RuntimeError:
            pass  # the loop is already closed: nobody is waiting any more

    def work():
        try:
            result = fn(*args, **kwargs)
        except Exception as exc:
            deliver(future.set_exception, exc)
        else:
            deliver(future.set_result, result)

    threading.Thread(target=work, daemon=True, name=f"blocking-{getattr(fn, '__name__', 'call')}").start()
    return await future


async def reply(runtime, user_input, show, pipeline=None, *, thread_id="main", voice_input=False):
    """Answer one turn: stream the model's text to the display and, with ``pipeline``, to speech.

    Text goes to the speech pipeline as it streams, so synthesis of the first
    chunk starts before the model has finished the sentence after it, and the
    pipeline sees the user's request (context for tone). Without a pipeline the
    same chunker drives the text display.
    """
    from jarvis_speech.chunking import SpeechChunker

    speech = runtime.config.speech
    chunker = None
    if pipeline is not None:
        pipeline.begin_utterance(user_input)
    else:
        chunker = SpeechChunker(min_chunk_chars=speech.min_chunk_chars, max_chunk_chars=speech.max_chunk_chars,
                                first_chunk_max_chars=speech.first_chunk_max_chars)
        chunker.reset("text")

    def present(chunks):
        for chunk in chunks:
            if chunk.display_text:
                show(chunk.display_text)

    stop_reason = None
    listening = threading.Event()
    ai = getattr(runtime, "ai", None)
    if pipeline is not None and voice_input and ai is not None and ai.voice.active()["barge_in"]:
        from jarvis_ai.speech import watch_microphone

        watch_microphone(ai.voice.active(), interrupt_reply, listening)  # talking over the answer stops it
    try:
        async for event in runtime.respond(user_input, thread_id=thread_id):
            if shutdown_event.is_set():
                runtime.stop_current_turn("shutting down")
            if event.type == "text":
                present(pipeline.feed_text(event.data["delta"]) if pipeline else chunker.feed(event.data["delta"]))
            elif event.type == "tool_calls":
                logger.info("LLM Calling tool(s): %s.", ", ".join(c["name"] for c in event.data["calls"]))
            elif event.type == "final":
                stop_reason = event.data["stop_reason"]
    except JarvisError as exc:
        logger.error("Turn failed: %s", exc)
        show(f"I could not complete that: {exc}")
    finally:
        if pipeline is not None:
            if stop_reason == "stopped":
                pipeline.interrupt()  # the turn was cancelled: stop talking, too
            else:
                present(pipeline.end_utterance())
        else:
            present(chunker.flush())
    if stop_reason == "llm_error":
        show("I cannot reach the language model. Is Ollama running?")
    if pipeline is not None:
        # Wait until the audio is queued, staying responsive to shutdown and to a stop request.
        while not await run_blocking(pipeline.wait_idle, 0.1, playback=False):
            if shutdown_event.is_set():
                break
    listening.set()


def interrupt_reply() -> bool:
    """Barge-in: cancel the turn in progress and silence speech. Safe from any thread."""
    runtime = get_runtime()
    stopped = runtime.stop_current_turn("interrupted")
    pipeline = runtime.services.get("speech")
    if pipeline is not None:
        pipeline.interrupt()
    return stopped


def run_jarvis_logic(
    input_voice_enabled,
    output_voice_enabled,
    ui_enabled,
    push_to_talk_enabled,
    jarvis_ui,
    jarvis_tts,
    jarvis_stt,
    dashboard_enabled=False,
):
    async def handle_conversation():
        runtime = get_runtime()
        await runtime.start()
        ops = None
        if dashboard_enabled or runtime.config.ops.enabled:
            from jarvis_ops import OpsServer

            try:
                ops = OpsServer(runtime)
                print(f"JARVIS: Operations dashboard at {ops.start()}")
            except OSError as exc:
                ops = None
                print(f"JARVIS: could not start the operations dashboard: {exc}")
        print("JARVIS: Initialized.")
        try:
            while not shutdown_event.is_set():
                if not input_voice_enabled:
                    user_input = await run_blocking(input, "You: ")
                else:
                    user_input = await run_blocking(
                        jarvis_stt.transcribe_user_audio,
                        push_to_talk=push_to_talk_enabled,
                    )

                if shutdown_event.is_set():
                    break

                if ui_enabled and jarvis_ui:
                    jarvis_ui.print_message(isUser=True, message=user_input)
                elif (not ui_enabled) and input_voice_enabled:
                    print(f"You: {user_input}")

                if "bye" in user_input.lower() and (not ui_enabled):
                    print("JARVIS: Shutting down. Goodbye!")
                    shutdown_event.set()
                    break

                if not user_input or not user_input.strip():
                    continue  # nothing was said (silence, or a recording that held no speech)

                def show(text):
                    if ui_enabled:
                        jarvis_ui.print_message(isUser=False, message=text)
                    else:
                        print(f"JARVIS: {text}")

                await reply(get_runtime(), user_input, show,
                            jarvis_tts.pipeline if output_voice_enabled else None,
                            voice_input=input_voice_enabled and not push_to_talk_enabled)

        except (KeyboardInterrupt, EOFError):
            logger.info("Shutdown: conversation loop interrupted.")
            shutdown_event.set()
        finally:
            logger.info("Shutdown: conversation loop exited, stopping STT...")
            if jarvis_stt:
                jarvis_stt.stop()
            logger.info("Shutdown: STT stopped. Stopping TTS...")
            if jarvis_tts:
                jarvis_tts.stop()
            logger.info("Shutdown: TTS stopped.")
            if ops is not None:
                ops.stop()
            await get_runtime().close()
            logger.info("Shutdown: runtime closed.")

    try:
        asyncio.run(handle_conversation())
    except (KeyboardInterrupt, asyncio.CancelledError):
        logger.info("Shutdown: async loop interrupted.")
        shutdown_event.set()


def main():
    args = parse_arguments()
    setup_logging(args.log.name)

    try:
        get_runtime()  # validate configuration before loading any model
    except JarvisError as exc:
        print(f"JARVIS: cannot start: {exc}")
        sys.exit(2)

    from jarvis_tts.jarvis_tts import JarvisTTS
    from jarvis_stt.jarvis_stt import JarvisSTT
    from jarvis_ui.jarvis_ui import JarvisUI

    input_voice_enabled = args.input == InputMode.VOICE
    output_voice_enabled = args.output == OutputMode.VOICE
    ui_enabled = args.interface == OutputInterface.UI
    push_to_talk_enabled = args.push_to_talk == PushToTalk.ON

    logger.info("Starting JARVIS with the following configuration:")
    logger.info(f"Input Mode: {args.input.name}")
    logger.info(f"Output Mode: {args.output.name}")
    logger.info(f"Output Interface: {args.interface.name}")
    logger.info(
        f"Push to Talk: {args.push_to_talk.name if args.push_to_talk else 'N/A'}"
    )

    jarvis_ui = None
    jarvis_tts = None
    jarvis_stt = None

    runtime = get_runtime()
    if output_voice_enabled:
        from jarvis_speech.profiles import VoiceProfileManager

        # The speech pipeline shares the runtime's configuration, event bus and
        # database, so its activity is traced and its profiles persist.
        jarvis_tts = JarvisTTS(
            speaker_sample=resource_path("jarvis_tts/reference.wav"),
            ui_enabled=ui_enabled,
            shutdown_event=shutdown_event,
            config=runtime.config.speech,
            obs=runtime.obs,
            profiles=VoiceProfileManager(runtime.db),
        )
        runtime.services["speech"] = jarvis_tts.pipeline
        if runtime.ai is not None:
            runtime.ai.attach_speech(jarvis_tts.providers)  # local TTS models, chosen by the voice interaction profile

    if input_voice_enabled:
        # Endpointing, and whether a registered local ASR model does the listening, come from the voice interaction profile.
        jarvis_stt = JarvisSTT(shutdown_event=shutdown_event, **(runtime.ai.recorder_options() if runtime.ai is not None else {}))

    if ui_enabled:
        jarvis_ui = JarvisUI(
            html_path=resource_path("jarvis_ui/ui/index.html"),
            shutdown_event=shutdown_event,
        )
        logic_thread = threading.Thread(
            target=run_jarvis_logic,
            args=(
                input_voice_enabled,
                output_voice_enabled,
                ui_enabled,
                push_to_talk_enabled,
                jarvis_ui,
                jarvis_tts,
                jarvis_stt,
                args.dashboard,
            ),
            daemon=True,
            name="jarvis-logic",
        )
        logic_thread.start()

        # Block main thread on the UI — webview requires the main thread
        jarvis_ui.start()

        # webview.start() has returned, meaning the window is closed.
        # shutdown_event is already set by cleanup(). Just wait for logic thread.
        logger.info("Shutdown: waiting for logic thread to finish...")
        logic_thread.join(timeout=5)
        if logic_thread.is_alive():
            logger.warning("Shutdown: logic thread did not exit within timeout.")
        else:
            logger.info("Shutdown: logic thread finished.")

        logger.info("Shutdown: complete.")
    else:
        run_jarvis_logic(
            input_voice_enabled,
            output_voice_enabled,
            ui_enabled,
            push_to_talk_enabled,
            jarvis_ui,
            jarvis_tts,
            jarvis_stt,
            args.dashboard,
        )
        logger.info("Shutdown: complete.")


if __name__ == "__main__":
    main()