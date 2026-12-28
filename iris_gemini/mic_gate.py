"""Local speech detector that decides when mic audio is worth sending to Gemini.

Gemini Live bills every second of audio it receives, including silence. The gate
keeps the mic closed while the room is quiet and opens it as soon as someone
speaks, so you pay only for real speech. It runs on the PC with no extra
libraries and adds no delay: a short pre-roll is kept so the first syllable is
never cut off.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .audio import MIC_CHUNK_MS, level


@dataclass
class GateResult:
    send: list[bytes]  # chunks to send now (in order)
    ended: bool = False  # speech just finished: tell Gemini the mic paused


class MicGate:
    def __init__(
        self,
        min_level: float = 0.02,
        noise_ratio: float = 3.0,
        open_chunks: int = 2,
        preroll_ms: int = 400,
        hangover_ms: int = 900,
    ) -> None:
        self.min_level = min_level  # never open below this loudness (0..1)
        self.noise_ratio = noise_ratio  # must be this many times louder than the room
        self.open_chunks = open_chunks  # loud chunks in a row needed to open
        self.hangover_chunks = max(1, hangover_ms // MIC_CHUNK_MS)
        self.preroll: deque[bytes] = deque(maxlen=max(1, preroll_ms // MIC_CHUNK_MS))
        self.noise_floor = min_level / noise_ratio
        self.active = False
        self._loud_run = 0
        self._quiet_run = 0

    @property
    def threshold(self) -> float:
        return max(self.min_level, self.noise_floor * self.noise_ratio)

    def reset(self) -> None:
        self.active = False
        self._loud_run = 0
        self._quiet_run = 0
        self.preroll.clear()

    def process(self, pcm: bytes) -> GateResult:
        lvl = level(pcm)
        loud = lvl >= self.threshold

        if not self.active:
            # Learn the room's background noise while nobody is talking.
            if not loud:
                self.noise_floor = 0.95 * self.noise_floor + 0.05 * lvl
            self.preroll.append(pcm)
            self._loud_run = self._loud_run + 1 if loud else 0
            if self._loud_run >= self.open_chunks:
                self.active = True
                self._quiet_run = 0
                chunks = list(self.preroll)
                self.preroll.clear()
                return GateResult(send=chunks)
            return GateResult(send=[])

        # Speaking: keep sending, including the short pauses between words, so
        # Gemini's own turn detection hears the natural end of the sentence.
        self._quiet_run = 0 if loud else self._quiet_run + 1
        if self._quiet_run >= self.hangover_chunks:
            self.reset()
            return GateResult(send=[pcm], ended=True)
        return GateResult(send=[pcm])
