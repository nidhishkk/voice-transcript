"""Google Gemini provider implementation using the official google-genai SDK."""

from __future__ import annotations

import logging
import re
import time
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import ValidationError

from voiceify.audio import AudioDiagnostics, ValidatedAudioFile
from voiceify.config import VoiceifyConfig
from voiceify.exceptions import (
    ExtractionError,
    ProviderError,
    TranscriptionError,
    redact_secrets,
)
from voiceify.extraction.prompts import (
    AUDIO_EXTRACTION_PROMPT,
    REQUIRED_SYSTEM_INSTRUCTION,
    TEXT_SYSTEM_INSTRUCTION,
    GeminiExtractionPayload,
    build_text_extraction_prompt,
)
from voiceify.providers.base import BaseProvider, ProviderExtractionResponse

logger = logging.getLogger(__name__)

_TRANSIENT_HTTP_CODES = {408, 429, 500, 502, 503, 504}
_AUTH_HTTP_CODES = {401, 403}
_PERMANENT_QUOTA_MARKERS = (
    "check your plan and billing",
    "billing",
    "limit: 0",
    "free_tier",
    "free tier",
    "perday",
    "per_day",
    "daily limit",
    "insufficient quota",
    "quota exceeded for metric",
)


_NON_SPEECH_ANNOTATION_PATTERN = re.compile(
    r"(\[[^\]]*\]|\([^\)]*\)|\*[^\*]*\*)"
)
_NON_SPEECH_DESCRIPTIONS = {
    "inaudible",
    "unintelligible",
    "silence",
    "silent",
    "noise",
    "background noise",
    "static",
    "static noise",
    "hum",
    "humming",
    "low hum",
    "low humming",
    "low humming noise",
    "no speech",
    "no speech detected",
    "no audio",
    "inaudible audio",
    "unintelligible audio",
    "noise only",
    "audio is inaudible",
    "empty audio",
}


_NON_SPEECH_SUBSTRINGS = (
    "no speech",
    "no intelligible speech",
    "no audible speech",
    "only background noise",
    "only static",
    "only noise",
    "low humming",
    "humming noise",
    "audio is inaudible",
    "recording is inaudible",
    "completely inaudible",
    "cannot be transcribed",
)


def validate_audio_transcription(
    payload: GeminiExtractionPayload,
    diagnostics: AudioDiagnostics | None = None,
    *,
    secrets: tuple[str | None, ...] = (),
) -> None:
    """Verify that the audio + model output represent meaningful recognized speech.

    Raises TranscriptionError for silent, noise-only, or non-speech recordings while
    preserving partially intelligible speech (with uncertainties) and non-medicine
    clinical dictations.
    """
    if diagnostics is not None and diagnostics.is_silent:
        raise TranscriptionError(
            "Audio recording is silent or contains no audible signal.",
            secrets=secrets,
        )

    if diagnostics is not None and not diagnostics.has_speech_like_signal:
        raise TranscriptionError(
            "Audio signal lacks speech-like acoustic activity and appears to contain "
            "only stationary background noise or hum.",
            secrets=secrets,
        )

    if not payload.is_audible:
        raise TranscriptionError(
            "Audio recording appears empty or inaudible; no speech could be transcribed.",
            secrets=secrets,
        )

    raw_text = payload.transcript_text.strip()
    stripped_annotations = _NON_SPEECH_ANNOTATION_PATTERN.sub(" ", raw_text)
    spoken_words = re.findall(r"[A-Za-z0-9]+", stripped_annotations)

    if not spoken_words:
        raise TranscriptionError(
            "Audio recording contains no recognizable spoken words (only silence, noise, "
            "or inaudible markers).",
            secrets=secrets,
        )

    normalized_phrase = " ".join(w.lower() for w in spoken_words)
    if not payload.medicines and (
        normalized_phrase in _NON_SPEECH_DESCRIPTIONS
        or (
            not payload.general_instructions
            and any(sub in normalized_phrase for sub in _NON_SPEECH_SUBSTRINGS)
        )
    ):
        raise TranscriptionError(
            "Audio recording contains only non-speech noise or inaudible content.",
            secrets=secrets,
        )


def _is_permanent_quota_error(exc: genai_errors.APIError, error_detail: str) -> bool:
    """Heuristically distinguish permanent quota/billing exhaustion from transient rate limits."""
    haystack_parts = [
        error_detail or "",
        str(getattr(exc, "details", "") or ""),
        str(getattr(exc, "status", "") or ""),
    ]
    haystack = " ".join(haystack_parts).lower()
    return any(marker in haystack for marker in _PERMANENT_QUOTA_MARKERS)


def create_gemini_client(config: VoiceifyConfig, *, secrets: tuple[str | None, ...] = ()) -> genai.Client:
    """Create a configured google-genai Client using VoiceifyConfig."""
    if not config.api_key:
        raise ProviderError(
            "Gemini API key is not configured. Set GEMINI_API_KEY in your "
            "environment or .env file, or pass api_key to Voiceify().",
            secrets=secrets,
        )
    timeout_ms = max(1000, int(config.timeout_seconds * 1000))
    return genai.Client(
        api_key=config.api_key,
        http_options=types.HttpOptions(timeout=timeout_ms),
    )


def call_with_retry(
    fn: Any,
    config: VoiceifyConfig,
    *,
    operation: str,
    secrets: tuple[str | None, ...] = (),
) -> Any:
    """Execute a Gemini API call with bounded retries for transient errors only."""
    max_attempts = config.max_retries + 1

    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except genai_errors.APIError as exc:
            status_code = getattr(exc, "code", None)
            error_detail = getattr(exc, "message", None) or str(exc)
            api_status = str(getattr(exc, "status", "") or "").upper()

            if status_code in _AUTH_HTTP_CODES or api_status in {"UNAUTHENTICATED", "PERMISSION_DENIED"}:
                raise ProviderError(
                    f"Gemini API authentication or permission error during {operation} (code={status_code}): {error_detail}",
                    status_code=status_code,
                    retryable=False,
                    secrets=secrets,
                ) from exc

            if status_code == 429 and _is_permanent_quota_error(exc, error_detail):
                raise ProviderError(
                    f"Gemini API quota or billing limit exhausted during {operation} "
                    f"(permanent failure; check plan and billing details): {error_detail}",
                    status_code=status_code,
                    retryable=False,
                    secrets=secrets,
                ) from exc

            is_transient = status_code in _TRANSIENT_HTTP_CODES or isinstance(exc, genai_errors.ServerError)
            if is_transient and attempt < max_attempts:
                delay = config.retry_backoff_seconds * (2 ** (attempt - 1))
                logger.warning(
                    "Transient Gemini API error during %s (attempt %d/%d, code=%s). Retrying in %.2fs.",
                    operation,
                    attempt,
                    max_attempts,
                    status_code,
                    delay,
                )
                if delay > 0:
                    time.sleep(delay)
                continue

            if status_code == 429:
                raise ProviderError(
                    f"Gemini API rate limit exceeded after {attempt} attempt(s): {error_detail}",
                    status_code=status_code,
                    retryable=True,
                    secrets=secrets,
                ) from exc

            raise ProviderError(
                f"Gemini API error during {operation} (code={status_code}): {error_detail}",
                status_code=status_code,
                retryable=is_transient,
                secrets=secrets,
            ) from exc
        except (TimeoutError, OSError) as exc:
            if attempt < max_attempts:
                delay = config.retry_backoff_seconds * (2 ** (attempt - 1))
                if delay > 0:
                    time.sleep(delay)
                continue
            label = "request timed out" if isinstance(exc, TimeoutError) else "network or I/O failure"
            raise ProviderError(
                f"Gemini API {label} during {operation}: {exc}",
                retryable=True,
                secrets=secrets,
            ) from exc
        except Exception as exc:
            raise ProviderError(
                f"Unexpected error from Gemini provider during {operation}: {exc}",
                retryable=False,
                secrets=secrets,
            ) from exc

    raise ProviderError(  # pragma: no cover - defensive fallback
        f"Gemini API failed during {operation} after {max_attempts} attempts.",
        secrets=secrets,
    )


def parse_structured_response(
    response: Any,
    schema_cls: type[Any],
    *,
    operation: str = "structured extraction",
    secrets: tuple[str | None, ...] = (),
) -> Any:
    """Safely parse and validate a Gemini structured JSON response into `schema_cls`."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, schema_cls):
        return parsed

    if isinstance(parsed, dict):
        try:
            return schema_cls.model_validate(parsed)
        except ValidationError as exc:
            raise ExtractionError(
                f"Gemini returned output failing schema validation during {operation}: {exc}",
                secrets=secrets,
            ) from exc

    raw_text = getattr(response, "text", None)
    if not raw_text or not isinstance(raw_text, str) or not raw_text.strip():
        raise ExtractionError(
            f"Gemini returned an empty response during {operation}.",
            secrets=secrets,
        )

    try:
        return schema_cls.model_validate_json(raw_text)
    except (ValidationError, ValueError) as exc:
        raise ExtractionError(
            f"Gemini returned invalid or malformed JSON during {operation}: {exc}",
            secrets=secrets,
        ) from exc


class GeminiProvider(BaseProvider):
    """Gemini provider powered by the official `google-genai` SDK."""

    name = "gemini"

    def __init__(self, config: VoiceifyConfig, *, client: genai.Client | None = None) -> None:
        self._config = config
        self._secrets: tuple[str | None, ...] = (config.api_key,)
        self._client = client if client is not None else create_gemini_client(config, secrets=self._secrets)

    def process_audio(self, audio: ValidatedAudioFile) -> ProviderExtractionResponse:
        """Send audio to Gemini in a single call for transcription + extraction."""
        if audio.diagnostics is not None and audio.diagnostics.is_silent:
            raise TranscriptionError(
                "Audio recording is silent or contains no audible signal.",
                secrets=self._secrets,
            )

        start_time = time.perf_counter()
        uploaded_file: Any | None = None
        upload_method = "inline"

        try:
            if audio.size_bytes <= self._config.inline_audio_max_bytes:
                audio_bytes = audio.path.read_bytes()
                audio_part: Any = types.Part.from_bytes(
                    data=audio_bytes,
                    mime_type=audio.mime_type,
                )
            else:
                upload_method = "files_api"
                audio_part = uploaded_file = call_with_retry(
                    lambda: self._client.files.upload(
                        file=str(audio.path),
                        config=types.UploadFileConfig(mime_type=audio.mime_type),
                    ),
                    self._config,
                    operation="audio file upload",
                    secrets=self._secrets,
                )

            gen_config = types.GenerateContentConfig(
                system_instruction=REQUIRED_SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=GeminiExtractionPayload,
                temperature=self._config.temperature,
            )

            response = call_with_retry(
                lambda: self._client.models.generate_content(
                    model=self._config.model,
                    contents=[AUDIO_EXTRACTION_PROMPT, audio_part],
                    config=gen_config,
                ),
                self._config,
                operation="audio transcription and extraction",
                secrets=self._secrets,
            )
        finally:
            if uploaded_file is not None and getattr(uploaded_file, "name", None):
                try:
                    self._client.files.delete(name=uploaded_file.name)
                except Exception as cleanup_exc:  # pragma: no cover - best-effort cleanup
                    logger.warning(
                        "Failed to delete temporary uploaded Gemini file %s: %s",
                        getattr(uploaded_file, "name", "<unknown>"),
                        redact_secrets(str(cleanup_exc), secrets=self._secrets),
                    )

        payload: GeminiExtractionPayload = parse_structured_response(
            response,
            GeminiExtractionPayload,
            operation="prescription extraction",
            secrets=self._secrets,
        )
        validate_audio_transcription(
            payload,
            audio.diagnostics,
            secrets=self._secrets,
        )

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return ProviderExtractionResponse(
            payload=payload,
            provider=self.name,
            model=self._config.model,
            upload_method=upload_method,
            request_count=1,
            latency_ms=latency_ms,
        )

    def extract_from_text(self, text: str) -> ProviderExtractionResponse:
        """Send doctor dictation text to Gemini for structured prescription extraction."""
        start_time = time.perf_counter()
        prompt = build_text_extraction_prompt(text)
        gen_config = types.GenerateContentConfig(
            system_instruction=TEXT_SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=GeminiExtractionPayload,
            temperature=self._config.temperature,
        )

        response = call_with_retry(
            lambda: self._client.models.generate_content(
                model=self._config.model,
                contents=prompt,
                config=gen_config,
            ),
            self._config,
            operation="text prescription extraction",
            secrets=self._secrets,
        )

        payload: GeminiExtractionPayload = parse_structured_response(
            response,
            GeminiExtractionPayload,
            operation="prescription extraction",
            secrets=self._secrets,
        )
        if not payload.transcript_text.strip():
            payload.transcript_text = text.strip()

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return ProviderExtractionResponse(
            payload=payload,
            provider=self.name,
            model=self._config.model,
            upload_method="none",
            request_count=1,
            latency_ms=latency_ms,
        )
