"""Settings for the IRIS Gemini voice assistant, read from the environment or a .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from google.genai import types

# The public Gemini API endpoint. We always pass it explicitly so that a
# GOOGLE_GEMINI_BASE_URL set for other IRIS apps (for example routing through
# the IRIS Agent proxy) does not redirect the Live connection.
GEMINI_PUBLIC_BASE_URL = "https://generativelanguage.googleapis.com/"

PROJECT_ROOT = Path(__file__).resolve().parent.parent

THINKING_LEVELS = {
    "minimal": types.ThinkingLevel.MINIMAL,
    "low": types.ThinkingLevel.LOW,
    "medium": types.ThinkingLevel.MEDIUM,
    "high": types.ThinkingLevel.HIGH,
}


def _bool(value: str | None, default: bool) -> bool:
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _device(value: str | None) -> int | str | None:
    if value is None or value.strip() == "":
        return None
    value = value.strip()
    return int(value) if value.isdigit() else value


@dataclass
class Settings:
    api_key: str
    model: str = "gemini-3.1-flash-live-preview"
    voice: str = "Zephyr"
    language: str = ""
    thinking_level: str = "minimal"
    google_search: bool = True
    echo_guard: bool = True
    mic_gate: bool = True
    mic_gate_level: float = 0.02
    input_device: int | str | None = None
    output_device: int | str | None = None
    system_prompt: str = field(default="", repr=False)

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "Settings":
        env = dict(os.environ if env is None else env)
        prompt_file = env.get("SYSTEM_PROMPT_FILE") or "prompts/system_prompt.txt"
        prompt_path = Path(prompt_file)
        if not prompt_path.is_absolute():
            prompt_path = PROJECT_ROOT / prompt_path
        system_prompt = prompt_path.read_text(encoding="utf-8").strip()

        thinking = (env.get("GEMINI_THINKING_LEVEL") or "minimal").strip().lower()
        if thinking not in THINKING_LEVELS:
            raise ValueError(
                f"GEMINI_THINKING_LEVEL must be one of {', '.join(THINKING_LEVELS)}, got {thinking!r}"
            )

        return cls(
            api_key=(env.get("GEMINI_API_KEY") or env.get("GOOGLE_API_KEY") or "").strip(),
            model=(env.get("GEMINI_MODEL") or cls.model).strip(),
            voice=(env.get("GEMINI_VOICE") or cls.voice).strip(),
            language=(env.get("GEMINI_LANGUAGE") or "").strip(),
            thinking_level=thinking,
            google_search=_bool(env.get("GEMINI_GOOGLE_SEARCH"), True),
            echo_guard=_bool(env.get("ECHO_GUARD"), True),
            mic_gate=_bool(env.get("MIC_GATE"), True),
            mic_gate_level=float(env.get("MIC_GATE_LEVEL") or 0.02),
            input_device=_device(env.get("INPUT_DEVICE")),
            output_device=_device(env.get("OUTPUT_DEVICE")),
            system_prompt=system_prompt,
        )

    def full_system_prompt(self, now: datetime | None = None) -> str:
        """The system prompt plus today's date, so the model knows how stale its memory is."""
        now = (now or datetime.now()).astimezone()
        date_line = (
            f"Today is {now:%A, %d %B %Y}. The local time is {now:%I:%M %p} ({now.tzname()}). "
            "Anything you remember about who holds an office or what happened recently may be outdated, so search."
        )
        parts = [self.system_prompt, date_line]
        if self.language:
            parts.append(f"Always speak in the language with code {self.language}, whatever language the person uses.")
        return "\n\n".join(parts)

    def live_config(self, resume_handle: str | None = None) -> types.LiveConnectConfig:
        """Build the Live API session config."""
        tools = [types.Tool(google_search=types.GoogleSearch())] if self.google_search else None
        return types.LiveConnectConfig(
            response_modalities=[types.Modality.AUDIO],
            system_instruction=self.full_system_prompt(),
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=self.voice)
                ),
                # Left empty, IRIS replies in whatever language the person speaks.
                # Set GEMINI_LANGUAGE (for example ml-IN) to lock one language and accent.
                language_code=self.language or None,
            ),
            thinking_config=types.ThinkingConfig(thinking_level=THINKING_LEVELS[self.thinking_level]),
            tools=tools,
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            realtime_input_config=types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(
                    start_of_speech_sensitivity=types.StartSensitivity.START_SENSITIVITY_HIGH,
                    end_of_speech_sensitivity=types.EndSensitivity.END_SENSITIVITY_HIGH,
                    prefix_padding_ms=100,
                    silence_duration_ms=500,
                )
            ),
            # Long conversations: keep the newest context instead of hitting the limit.
            context_window_compression=types.ContextWindowCompressionConfig(
                sliding_window=types.SlidingWindow()
            ),
            # Lets us reconnect after a dropped or recycled connection and keep the conversation.
            session_resumption=types.SessionResumptionConfig(handle=resume_handle),
        )

    def http_options(self) -> types.HttpOptions:
        return types.HttpOptions(base_url=GEMINI_PUBLIC_BASE_URL, api_version="v1beta")
