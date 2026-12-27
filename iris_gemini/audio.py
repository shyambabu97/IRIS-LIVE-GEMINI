"""Microphone capture and speaker playback (works on Windows and Linux via PortAudio)."""

from __future__ import annotations

import asyncio
import threading
import time

import numpy as np

MIC_RATE = 16_000  # Gemini Live expects 16 kHz, 16-bit, mono PCM in
SPEAKER_RATE = 24_000  # and sends 24 kHz, 16-bit, mono PCM out
MIC_CHUNK_MS = 40
BYTES_PER_SAMPLE = 2


class PlaybackBuffer:
    """Thread-safe byte buffer the speaker callback reads from.

    Kept separate from the sound device so it can be tested without audio hardware.
    """

    def __init__(self, tail_seconds: float = 0.35) -> None:
        self._buf = bytearray()
        self._lock = threading.Lock()
        self._last_audio = 0.0
        self._tail = tail_seconds

    def write(self, pcm: bytes) -> None:
        with self._lock:
            self._buf.extend(pcm)

    def read(self, nbytes: int) -> bytes:
        """Return exactly nbytes, padding with silence when the buffer runs dry."""
        with self._lock:
            chunk = bytes(self._buf[:nbytes])
            del self._buf[:nbytes]
            if chunk:
                self._last_audio = time.monotonic()
        if len(chunk) < nbytes:
            chunk += b"\x00" * (nbytes - len(chunk))
        return chunk

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()

    def pending_bytes(self) -> int:
        with self._lock:
            return len(self._buf)

    @property
    def speaking(self) -> bool:
        """True while audio is queued or was played very recently (room echo tail)."""
        if self.pending_bytes() > 0:
            return True
        return time.monotonic() - self._last_audio < self._tail


class Speaker:
    def __init__(self, device: int | str | None = None) -> None:
        import sounddevice as sd

        self.buffer = PlaybackBuffer()
        self._stream = sd.RawOutputStream(
            samplerate=SPEAKER_RATE,
            channels=1,
            dtype="int16",
            device=device,
            blocksize=int(SPEAKER_RATE * 0.02),
            callback=self._callback,
        )

    def _callback(self, outdata, frames, _time, _status) -> None:
        outdata[:] = self.buffer.read(frames * BYTES_PER_SAMPLE)

    def start(self) -> None:
        self._stream.start()

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()


class Microphone:
    """Pushes 16 kHz PCM chunks into an asyncio queue from the audio thread."""

    def __init__(self, loop: asyncio.AbstractEventLoop, device: int | str | None = None) -> None:
        import sounddevice as sd

        self.queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=50)
        self._loop = loop
        self._stream = sd.RawInputStream(
            samplerate=MIC_RATE,
            channels=1,
            dtype="int16",
            device=device,
            blocksize=int(MIC_RATE * MIC_CHUNK_MS / 1000),
            callback=self._callback,
        )

    def _callback(self, indata, _frames, _time, _status) -> None:
        self._loop.call_soon_threadsafe(self._put, bytes(indata))

    def _put(self, data: bytes) -> None:
        if self.queue.full():  # drop the oldest chunk rather than lag behind
            self.queue.get_nowait()
        self.queue.put_nowait(data)

    def start(self) -> None:
        self._stream.start()

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()


def silence_like(pcm: bytes) -> bytes:
    return b"\x00" * len(pcm)


def level(pcm: bytes) -> float:
    """Rough loudness 0..1, handy for debugging the mic."""
    samples = np.frombuffer(pcm, dtype=np.int16)
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples.astype(np.float32) ** 2)) / 32768.0)


def list_devices() -> str:
    import sounddevice as sd

    return str(sd.query_devices())
