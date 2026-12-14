"""Context-aware speech pipeline: chunking, expressive-context estimation,
prosody planning, provider-independent synthesis and streaming DSP.

Importing this package needs only the standard library and numpy; TTS/STT
engines are loaded lazily by their provider adapters.
"""

from jarvis_speech.chunking import SpeechChunk, SpeechChunker, chunk_text, handle_sentence_endings, normalize_for_speech
from jarvis_speech.emotion import EmotionAnalysisEngine, EmotionEstimate
from jarvis_speech.orchestrator import AudioSink, SpeechProcessingManager, SpeechSynthesisOrchestrator
from jarvis_speech.profiles import VoiceProfile, VoiceProfileManager
from jarvis_speech.prosody import ProsodyPlan, ProsodyPlanner
from jarvis_speech.providers import (
    ParakeetProvider,
    PocketTTSProvider,
    ProviderRegistry,
    RecognitionRegistry,
    SpeechProviderError,
    SpeechRecognitionProvider,
    SpeechSynthesisProvider,
)
from jarvis_speech.recognition import HypothesisStabilizer, SilenceEndpointer, StreamingTranscriber

__all__ = [
    "AudioSink", "EmotionAnalysisEngine", "EmotionEstimate", "HypothesisStabilizer", "ParakeetProvider",
    "PocketTTSProvider", "ProsodyPlan", "ProsodyPlanner", "ProviderRegistry", "RecognitionRegistry",
    "SilenceEndpointer", "SpeechChunk", "SpeechChunker", "SpeechProcessingManager", "SpeechProviderError",
    "SpeechRecognitionProvider", "SpeechSynthesisOrchestrator", "SpeechSynthesisProvider",
    "StreamingTranscriber", "VoiceProfile", "VoiceProfileManager", "chunk_text", "handle_sentence_endings",
    "normalize_for_speech",
]
