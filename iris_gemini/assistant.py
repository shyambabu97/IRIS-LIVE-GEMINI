"""The voice assistant: streams the mic to Gemini Live and plays its spoken answers."""

from __future__ import annotations

import asyncio
import logging
import sys
import threading
from datetime import datetime
from pathlib import Path

from google import genai
from google.genai import types

from .audio import MIC_RATE, PlaybackBuffer, silence_like
from .config import PROJECT_ROOT, Settings
from .mic_gate import MicGate

log = logging.getLogger("iris.gemini")

MIC_MIME = f"audio/pcm;rate={MIC_RATE}"


class Transcript:
    """Collects streamed transcription pieces and prints whole lines."""

    def __init__(self, log_dir: Path | None = None) -> None:
        self.user = ""
        self.assistant = ""
        self._file = None
        if log_dir is not None:
            log_dir.mkdir(parents=True, exist_ok=True)
            path = log_dir / f"conversation-{datetime.now():%Y%m%d}.log"
            self._file = path.open("a", encoding="utf-8")

    def add_user(self, text: str) -> None:
        if self.assistant:  # a new user turn starts; finish the previous answer first
            self.flush_assistant()
        self.user += text

    def add_assistant(self, text: str) -> None:
        if self.user:
            self.flush_user()
        self.assistant += text

    def typed(self, text: str) -> None:
        self.flush()
        self._emit("You (typed)", text)

    def _emit(self, who: str, text: str) -> None:
        text = " ".join(text.split())
        if not text:
            return
        line = f"{who}: {text}"
        print(line, flush=True)
        if self._file:
            self._file.write(f"[{datetime.now():%H:%M:%S}] {line}\n")
            self._file.flush()

    def flush_user(self) -> None:
        self._emit("You", self.user)
        self.user = ""

    def flush_assistant(self, interrupted: bool = False) -> None:
        self._emit("IRIS", self.assistant + (" [interrupted]" if interrupted and self.assistant else ""))
        self.assistant = ""

    def flush(self) -> None:
        self.flush_user()
        self.flush_assistant()


class VoiceAssistant:
    def __init__(
        self,
        settings: Settings,
        playback: PlaybackBuffer,
        mic_queue: asyncio.Queue[bytes],
        client: genai.Client | None = None,
        transcript: Transcript | None = None,
    ) -> None:
        self.settings = settings
        self.playback = playback
        self.mic_queue = mic_queue
        self.client = client or genai.Client(
            api_key=settings.api_key, http_options=settings.http_options()
        )
        self.transcript = transcript or Transcript(PROJECT_ROOT / "logs")
        self.text_queue: asyncio.Queue[str] = asyncio.Queue()
        self.resume_handle: str | None = None
        self._stopping = asyncio.Event()
        self._searched_this_turn = False
        self.gate = MicGate(min_level=settings.mic_gate_level) if settings.mic_gate else None

    # ---- public -------------------------------------------------------------

    def stop(self) -> None:
        self._stopping.set()

    async def run(self) -> None:
        """Connect, talk, and reconnect (keeping the conversation) until stopped."""
        backoff = 1.0
        while not self._stopping.is_set():
            try:
                config = self.settings.live_config(self.resume_handle)
                async with self.client.aio.live.connect(model=self.settings.model, config=config) as session:
                    log.info("Connected to %s", self.settings.model)
                    print("IRIS is listening. Speak now, or type a question and press Enter.", flush=True)
                    backoff = 1.0
                    await self._run_session(session)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # network drop, server recycle, bad key...
                if self._stopping.is_set():
                    break
                if _is_fatal(exc):
                    raise
                log.warning("Connection lost (%s). Reconnecting in %.0fs.", exc, backoff)
                self.playback.clear()
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 15.0)
        self.transcript.flush()

    # ---- session ------------------------------------------------------------

    async def _run_session(self, session) -> None:
        tasks = [
            asyncio.create_task(self._send_mic(session), name="mic"),
            asyncio.create_task(self._send_text(session), name="text"),
            asyncio.create_task(self._receive(session), name="receive"),
            asyncio.create_task(self._stopping.wait(), name="stop"),
        ]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                if not task.cancelled() and task.exception():
                    raise task.exception()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _send_mic(self, session) -> None:
        if self.gate is not None:
            self.gate.reset()
        while True:
            pcm = await self.mic_queue.get()
            if self.settings.echo_guard and self.playback.speaking:
                if self.gate is not None:
                    # Don't let IRIS hear itself, and don't pay for it either.
                    self.gate.reset()
                    continue
                # No gate: keep the audio clock running with silence.
                pcm = silence_like(pcm)

            if self.gate is None:
                await self._send_audio(session, pcm)
                continue

            result = self.gate.process(pcm)
            for chunk in result.send:
                await self._send_audio(session, chunk)
            if result.ended:
                # Mic paused: Gemini finishes the turn with what it has heard.
                await session.send_realtime_input(audio_stream_end=True)

    async def _send_audio(self, session, pcm: bytes) -> None:
        await session.send_realtime_input(audio=types.Blob(data=pcm, mime_type=MIC_MIME))

    async def _send_text(self, session) -> None:
        while True:
            text = await self.text_queue.get()
            self.transcript.typed(text)
            await session.send_realtime_input(text=text)

    async def _receive(self, session) -> None:
        """Handle server messages. Returns when the server asks us to reconnect."""
        while True:
            async for msg in session.receive():
                if self.handle_message(msg):
                    return

    def handle_message(self, msg: types.LiveServerMessage) -> bool:
        """Process one server message. Returns True when the session should be reopened."""
        if msg.session_resumption_update and msg.session_resumption_update.new_handle:
            if msg.session_resumption_update.resumable is not False:
                self.resume_handle = msg.session_resumption_update.new_handle

        if msg.go_away is not None:
            log.info("Server is recycling the connection; reconnecting with the same conversation.")
            return True

        content = msg.server_content
        if content is None:
            return False

        if content.interrupted:
            # The person started talking: stop speaking right away.
            self.playback.clear()
            self.transcript.flush_assistant(interrupted=True)

        if content.input_transcription and content.input_transcription.text:
            self.transcript.add_user(content.input_transcription.text)

        if content.output_transcription and content.output_transcription.text:
            self.transcript.add_assistant(content.output_transcription.text)

        # One event can carry several parts (audio and text together), so handle all of them.
        if content.model_turn and content.model_turn.parts:
            for part in content.model_turn.parts:
                blob = part.inline_data
                if blob and blob.data and (blob.mime_type or "").startswith("audio/"):
                    self.playback.write(blob.data)

        if content.grounding_metadata is not None and not self._searched_this_turn:
            self._searched_this_turn = True
            log.info("(checked Google Search for this answer)")

        if content.turn_complete:
            self.transcript.flush()
            self._searched_this_turn = False
        return False


def _is_fatal(exc: Exception) -> bool:
    """Errors that retrying won't fix, such as a wrong API key or model name."""
    text = str(exc).lower()
    return any(s in text for s in ("api key not valid", "permission_denied", "not found for api version", "1008"))


def start_keyboard_thread(loop: asyncio.AbstractEventLoop, queue: asyncio.Queue[str]) -> None:
    """Read typed questions from the console (works the same on Windows and Linux)."""

    def reader() -> None:
        for line in sys.stdin:
            line = line.strip()
            if line:
                loop.call_soon_threadsafe(queue.put_nowait, line)

    threading.Thread(target=reader, name="keyboard", daemon=True).start()
