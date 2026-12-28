import asyncio
import time

from google.genai import types

from iris_gemini.assistant import Transcript, VoiceAssistant
from iris_gemini.audio import PlaybackBuffer
from iris_gemini.config import GEMINI_PUBLIC_BASE_URL, Settings


def make_settings(**env):
    base = {"GEMINI_API_KEY": "test-key"}
    base.update(env)
    return Settings.from_env(base)


# ---- config ------------------------------------------------------------------

def test_defaults_and_live_config():
    s = make_settings()
    assert s.model == "gemini-3.1-flash-live-preview"
    cfg = s.live_config()
    assert cfg.response_modalities == [types.Modality.AUDIO]
    assert cfg.speech_config.voice_config.prebuilt_voice_config.voice_name == "Zephyr"
    assert cfg.speech_config.language_code is None  # auto language
    assert cfg.thinking_config.thinking_level == types.ThinkingLevel.MINIMAL
    assert cfg.tools[0].google_search is not None
    assert "IRIS" in cfg.system_instruction
    assert cfg.input_audio_transcription is not None and cfg.output_audio_transcription is not None


def test_prompt_includes_todays_date():
    from datetime import datetime, timezone

    s = make_settings()
    text = s.full_system_prompt(datetime(2026, 12, 27, 15, 0, tzinfo=timezone.utc))
    assert "Sunday, 27 December 2026" in text
    assert "chief minister" in text
    assert "Malayalam" in text


def test_forced_language():
    s = make_settings(GEMINI_LANGUAGE="ml-IN")
    assert s.live_config().speech_config.language_code == "ml-IN"
    assert "ml-IN" in s.full_system_prompt()


def test_search_off_and_resume_handle():
    s = make_settings(GEMINI_GOOGLE_SEARCH="false")
    cfg = s.live_config("abc")
    assert cfg.tools is None
    assert cfg.session_resumption.handle == "abc"


def test_bypasses_gemini_base_url_env(monkeypatch):
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", "http://iris-agent.local/")
    s = make_settings()
    assert s.http_options().base_url == GEMINI_PUBLIC_BASE_URL


def test_bad_thinking_level():
    try:
        make_settings(GEMINI_THINKING_LEVEL="turbo")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


# ---- playback ----------------------------------------------------------------

def test_playback_pads_and_clears():
    b = PlaybackBuffer(tail_seconds=0.05)
    assert not b.speaking
    b.write(b"\x01\x02\x03\x04")
    assert b.speaking
    assert b.read(6) == b"\x01\x02\x03\x04\x00\x00"
    assert b.speaking  # echo tail
    time.sleep(0.06)
    assert not b.speaking
    b.write(b"\x01" * 100)
    b.clear()
    assert b.pending_bytes() == 0


# ---- message handling with a fake Live session --------------------------------

def audio_msg(data, text=None, turn_complete=False):
    return types.LiveServerMessage(
        server_content=types.LiveServerContent(
            model_turn=types.Content(
                role="model",
                parts=[types.Part(inline_data=types.Blob(data=data, mime_type="audio/pcm;rate=24000"))],
            ),
            output_transcription=types.Transcription(text=text) if text else None,
            turn_complete=turn_complete,
        )
    )


class FakeSession:
    def __init__(self, turns):
        self.turns = turns
        self.sent = []

    async def send_realtime_input(self, **kw):
        self.sent.append(kw)

    async def receive(self):
        if not self.turns:
            await asyncio.sleep(3600)
        for msg in self.turns.pop(0):
            yield msg


class FakeLive:
    def __init__(self, sessions):
        self.sessions = sessions
        self.configs = []

    def connect(self, model, config):
        self.configs.append(config)
        session = self.sessions.pop(0)

        class Ctx:
            async def __aenter__(_):
                return session

            async def __aexit__(_, *a):
                return False

        return Ctx()


class FakeClient:
    def __init__(self, sessions):
        self.aio = type("Aio", (), {})()
        self.aio.live = FakeLive(sessions)


def make_assistant(sessions, **env):
    playback = PlaybackBuffer()
    client = FakeClient(sessions)
    a = VoiceAssistant(make_settings(**env), playback, asyncio.Queue(), client=client, transcript=Transcript())
    return a, playback, client


def test_plays_audio_handles_interrupt_and_resumes(capsys):
    async def scenario():
        first = FakeSession([
            [
                types.LiveServerMessage(server_content=types.LiveServerContent(
                    input_transcription=types.Transcription(text="what is photosynthesis"))),
                audio_msg(b"\x01\x00" * 10, "Photosynthesis is"),
                types.LiveServerMessage(server_content=types.LiveServerContent(interrupted=True)),
                types.LiveServerMessage(session_resumption_update=types.LiveServerSessionResumptionUpdate(
                    new_handle="h1", resumable=True)),
                types.LiveServerMessage(go_away=types.LiveServerGoAway()),
            ]
        ])
        second = FakeSession([[audio_msg(b"\x02\x00" * 4, "Hello again", turn_complete=True)]])
        a, playback, client = make_assistant([first, second], MIC_GATE="false")

        await a.mic_queue.put(b"\x05\x00" * 8)
        await a.text_queue.put("hi")
        task = asyncio.create_task(a.run())
        await asyncio.sleep(0.2)
        a.stop()
        await asyncio.wait_for(task, 2)
        return a, playback, client, first, second

    a, playback, client, first, second = asyncio.run(scenario())
    # Interrupt cleared the first answer; the second session's audio is queued.
    assert playback.pending_bytes() == 8
    # Reconnected with the resumption handle.
    assert client.aio.live.configs[1].session_resumption.handle == "h1"
    kinds = [list(m)[0] for m in first.sent]
    assert "audio" in kinds and "text" in kinds
    out = capsys.readouterr().out
    assert "You: what is photosynthesis" in out
    assert "IRIS: Photosynthesis is [interrupted]" in out
    assert "IRIS: Hello again" in out


def test_echo_guard_silences_mic_while_speaking():
    async def scenario():
        session = FakeSession([])
        a, playback, _ = make_assistant([session], MIC_GATE="false")
        playback.write(b"\x01" * 100)
        await a.mic_queue.put(b"\x07\x00" * 4)
        task = asyncio.create_task(a._send_mic(session))
        await asyncio.sleep(0.05)
        task.cancel()
        return session

    session = asyncio.run(scenario())
    assert session.sent[0]["audio"].data == b"\x00" * 8


def test_echo_guard_with_gate_sends_nothing_while_speaking():
    async def scenario():
        session = FakeSession([])
        a, playback, _ = make_assistant([session])
        playback.write(b"\x01" * 100)
        await a.mic_queue.put(loud_chunk())
        task = asyncio.create_task(a._send_mic(session))
        await asyncio.sleep(0.05)
        task.cancel()
        return session

    assert asyncio.run(scenario()).sent == []


# ---- mic gate -------------------------------------------------------------------

import numpy as np

from iris_gemini.mic_gate import MicGate

CHUNK = 640  # 40 ms at 16 kHz


def loud_chunk(amp=6000):
    t = np.arange(CHUNK)
    return (amp * np.sin(2 * np.pi * 300 * t / 16000)).astype(np.int16).tobytes()


def quiet_chunk(amp=40):
    rng = np.random.default_rng(0)
    return (rng.standard_normal(CHUNK) * amp).astype(np.int16).tobytes()


def test_gate_stays_closed_in_quiet_room():
    g = MicGate()
    for _ in range(100):
        assert g.process(quiet_chunk()).send == []
    assert not g.active


def test_gate_opens_with_preroll_and_closes_after_pause():
    g = MicGate(preroll_ms=200, hangover_ms=400)
    for _ in range(10):
        g.process(quiet_chunk())
    assert g.process(loud_chunk()).send == []  # one loud chunk is not enough (a click)
    opened = g.process(loud_chunk())
    assert g.active
    assert len(opened.send) == 5  # 200 ms pre-roll, so the first syllable is kept
    for _ in range(5):
        assert len(g.process(loud_chunk()).send) == 1
    results = [g.process(quiet_chunk()) for _ in range(10)]
    ended = [r for r in results if r.ended]
    assert len(ended) == 1 and not g.active
    # Short pauses inside the sentence are still sent; after closing nothing is sent.
    idx = results.index(ended[0])
    assert all(len(r.send) == 1 for r in results[: idx + 1])
    assert all(r.send == [] for r in results[idx + 1 :])


def test_gate_sends_end_of_stream_to_gemini():
    async def scenario():
        session = FakeSession([])
        a, _, _ = make_assistant([session])
        a.gate.hangover_chunks = 2
        for c in [quiet_chunk()] * 3 + [loud_chunk()] * 3 + [quiet_chunk()] * 3:
            await a.mic_queue.put(c)
        task = asyncio.create_task(a._send_mic(session))
        await asyncio.sleep(0.1)
        task.cancel()
        return session

    sent = asyncio.run(scenario()).sent
    assert sent[-1] == {"audio_stream_end": True}
    assert sum("audio" in m for m in sent) >= 3
