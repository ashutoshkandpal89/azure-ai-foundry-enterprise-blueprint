"""
language_speech.py — Azure AI Language and Speech services.

Combines:
  • Text analytics (NER, sentiment, key phrases, PII, summarisation)
  • Speech-to-text and text-to-speech (streaming + batch)
  • Real-time translation (text and speech)
  • Voice agent loop for conversational AI

AI-103 alignment: Day 3 — LP3 all modules
Exam areas: Implement text analysis solutions (10-15%)
"""

import io
import logging
from dataclasses import dataclass
from azure.ai.textanalytics import TextAnalyticsClient
from azure.core.credentials import AzureKeyCredential
import azure.cognitiveservices.speech as speechsdk
import httpx

logger = logging.getLogger(__name__)


# ── Data models ──────────────────────────────────────────────────────────────

@dataclass
class AnalysisResult:
    sentiment: str                          # positive / negative / neutral / mixed
    confidence: dict[str, float]
    entities: list[dict]                    # [{text, category, confidence}]
    key_phrases: list[str]
    language: str
    summary: str | None = None


@dataclass
class SpeechResult:
    text: str
    confidence: float
    duration_ms: int
    language: str = "en-US"


@dataclass
class TranslationResult:
    source_text: str
    source_language: str
    translations: dict[str, str]            # {"fr": "Bonjour", "de": "Hallo"}


# ── Language analytics ───────────────────────────────────────────────────────

class LanguageAnalytics:
    """
    Wraps Azure AI Language for enterprise NLP tasks.
    Single client, reused across requests for connection efficiency.
    """

    def __init__(self, endpoint: str, key: str):
        self.client = TextAnalyticsClient(
            endpoint=endpoint,
            credential=AzureKeyCredential(key),
        )

    def analyse(self, text: str, include_summary: bool = False) -> AnalysisResult:
        """Full NLP pipeline: sentiment + entities + key phrases in one batch."""
        documents = [{"id": "1", "language": "en", "text": text}]

        # Parallel analysis calls
        sentiment_result = self.client.analyze_sentiment(
            documents=[text], show_opinion_mining=True
        )[0]

        entity_result = self.client.recognize_entities(documents=[text])[0]

        keyphrase_result = self.client.extract_key_phrases(documents=[text])[0]

        # Optional abstractive summarisation
        summary = None
        if include_summary and len(text) > 200:
            summary = self._summarise(text)

        entities = []
        if not entity_result.is_error:
            entities = [
                {
                    "text": e.text,
                    "category": e.category,
                    "subcategory": e.subcategory,
                    "confidence": round(e.confidence_score, 3),
                }
                for e in entity_result.entities
            ]

        key_phrases = [] if keyphrase_result.is_error else keyphrase_result.key_phrases

        if sentiment_result.is_error:
            return AnalysisResult(
                sentiment="unknown", confidence={}, entities=entities,
                key_phrases=key_phrases, language="en"
            )

        return AnalysisResult(
            sentiment=sentiment_result.sentiment,
            confidence={
                "positive": round(sentiment_result.confidence_scores.positive, 3),
                "neutral": round(sentiment_result.confidence_scores.neutral, 3),
                "negative": round(sentiment_result.confidence_scores.negative, 3),
            },
            entities=entities,
            key_phrases=key_phrases,
            language="en",
            summary=summary,
        )

    def _summarise(self, text: str) -> str:
        """Abstractive summarisation using Azure AI Language."""
        try:
            poller = self.client.begin_abstract_summary(documents=[text])
            results = poller.result()
            for result in results:
                if not result.is_error:
                    return " ".join(s.text for s in result.summaries)
        except Exception as e:
            logger.warning("Summarisation failed: %s", e)
        return ""

    def detect_language(self, text: str) -> str:
        """Returns the BCP-47 language code for the input text."""
        result = self.client.detect_language(documents=[text])[0]
        if result.is_error:
            return "en"
        return result.primary_language.iso6391_name


# ── Speech services ──────────────────────────────────────────────────────────

class SpeechServices:
    """
    Wraps Azure AI Speech SDK for STT, TTS, and real-time voice interaction.
    """

    def __init__(self, speech_key: str, speech_region: str, voice: str = "en-US-AvaMultilingualNeural"):
        self.speech_config = speechsdk.SpeechConfig(subscription=speech_key, region=speech_region)
        self.speech_config.speech_synthesis_voice_name = voice
        self.speech_config.set_property(
            speechsdk.PropertyId.SpeechServiceConnection_InitialSilenceTimeoutMs, "5000"
        )
        self.voice = voice

    def transcribe_file(self, audio_path: str, language: str = "en-US") -> SpeechResult:
        """
        Transcribes an audio file to text (batch STT).
        Supports WAV, MP3, OGG, FLAC.
        """
        self.speech_config.speech_recognition_language = language
        audio_config = speechsdk.audio.AudioConfig(filename=audio_path)
        recognizer = speechsdk.SpeechRecognizer(
            speech_config=self.speech_config, audio_config=audio_config
        )

        result = recognizer.recognize_once_async().get()

        if result.reason == speechsdk.ResultReason.RecognizedSpeech:
            return SpeechResult(
                text=result.text,
                confidence=0.95,                    # confidence available in detailed results
                duration_ms=result.duration // 10000,
                language=language,
            )
        elif result.reason == speechsdk.ResultReason.NoMatch:
            logger.warning("No speech recognised in audio file.")
            return SpeechResult(text="", confidence=0.0, duration_ms=0)
        else:
            logger.error("STT error: %s", result.cancellation_details)
            return SpeechResult(text="", confidence=0.0, duration_ms=0)

    def transcribe_microphone(self, language: str = "en-US") -> SpeechResult:
        """Captures from the default microphone and returns transcript."""
        self.speech_config.speech_recognition_language = language
        recognizer = speechsdk.SpeechRecognizer(speech_config=self.speech_config)

        logger.info("Listening on microphone...")
        result = recognizer.recognize_once_async().get()

        return SpeechResult(
            text=result.text if result.reason == speechsdk.ResultReason.RecognizedSpeech else "",
            confidence=0.9,
            duration_ms=0,
            language=language,
        )

    def synthesize_to_file(self, text: str, output_path: str) -> bool:
        """Converts text to speech and saves as audio file."""
        audio_config = speechsdk.audio.AudioOutputConfig(filename=output_path)
        synthesizer = speechsdk.SpeechSynthesizer(
            speech_config=self.speech_config, audio_config=audio_config
        )
        result = synthesizer.speak_text_async(text).get()
        return result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted

    def synthesize_to_speaker(self, text: str) -> bool:
        """Streams synthesised speech directly to the default audio output."""
        synthesizer = speechsdk.SpeechSynthesizer(speech_config=self.speech_config)
        result = synthesizer.speak_text_async(text).get()
        return result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted

    def synthesize_to_bytes(self, text: str) -> bytes | None:
        """Returns raw PCM audio bytes — for streaming to a web client."""
        audio_config = speechsdk.audio.AudioOutputConfig(use_default_speaker=False)
        synthesizer = speechsdk.SpeechSynthesizer(
            speech_config=self.speech_config, audio_config=None
        )
        result = synthesizer.speak_text_async(text).get()
        if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
            return result.audio_data
        return None


# ── Translator ───────────────────────────────────────────────────────────────

class Translator:
    """
    Azure AI Translator for text and speech translation.
    Supports 100+ languages and real-time translation.
    """

    API_VERSION = "3.0"

    def __init__(self, key: str, region: str, endpoint: str = "https://api.cognitive.microsofttranslator.com"):
        self.endpoint = endpoint
        self.headers = {
            "Ocp-Apim-Subscription-Key": key,
            "Ocp-Apim-Subscription-Region": region,
            "Content-Type": "application/json",
        }

    def translate(self, text: str, target_languages: list[str], source_language: str | None = None) -> TranslationResult:
        """
        Translates text into one or more target languages.
        If source_language is None, auto-detection is used.
        """
        params = {"api-version": self.API_VERSION, "to": target_languages}
        if source_language:
            params["from"] = source_language

        body = [{"text": text}]

        with httpx.Client() as client:
            response = client.post(
                f"{self.endpoint}/translate",
                headers=self.headers,
                params=params,
                json=body,
                timeout=10.0,
            )
            response.raise_for_status()
            data = response.json()

        result = data[0]
        detected_lang = result.get("detectedLanguage", {}).get("language", source_language or "auto")
        translations = {t["to"]: t["text"] for t in result.get("translations", [])}

        return TranslationResult(
            source_text=text,
            source_language=detected_lang,
            translations=translations,
        )

    def get_supported_languages(self) -> list[str]:
        """Returns list of supported language codes."""
        with httpx.Client() as client:
            response = client.get(
                f"{self.endpoint}/languages",
                params={"api-version": self.API_VERSION, "scope": "translation"},
                timeout=10.0,
            )
            response.raise_for_status()
            return list(response.json().get("translation", {}).keys())


# ── Voice agent loop ─────────────────────────────────────────────────────────

class VoiceAgentLoop:
    """
    Real-time voice interaction loop.
    Combines Speech STT → Language understanding → Agent response → Speech TTS.
    This is the foundation of the voice live agent pattern from Day 3.
    """

    def __init__(
        self,
        speech: SpeechServices,
        language: LanguageAnalytics,
        agent_callback,                     # async callable(text: str) -> str
    ):
        self.speech = speech
        self.language = language
        self.agent_callback = agent_callback
        self._running = False

    async def run_turn(self) -> dict:
        """
        Single voice turn: listen → analyse → respond.
        Returns dict with transcript, analysis, and spoken response.
        """
        # 1. Capture speech
        stt_result = self.speech.transcribe_microphone()
        if not stt_result.text:
            return {"status": "no_speech_detected"}

        transcript = stt_result.text
        logger.info("User said: %s", transcript)

        # 2. Language analysis (intent signals, entities)
        analysis = self.language.analyse(transcript)

        # 3. Route to agent
        response_text = await self.agent_callback(transcript)
        logger.info("Agent response: %s", response_text)

        # 4. Speak the response
        self.speech.synthesize_to_speaker(response_text)

        return {
            "status": "ok",
            "transcript": transcript,
            "analysis": {
                "sentiment": analysis.sentiment,
                "entities": analysis.entities[:3],
                "key_phrases": analysis.key_phrases[:5],
            },
            "response": response_text,
        }
