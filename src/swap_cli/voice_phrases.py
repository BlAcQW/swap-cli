"""Split live microphone audio into phrases for the voice changer.

The server converts one phrase at a time and charges each phrase in whole
seconds, so what we send matters twice: a phrase must hold complete words (no
cut-offs mid-syllable) and as little silence as possible (silence costs money).

Energy-based, pure numpy, no I/O:

* audio is cut into 20 ms frames and each frame's level measured in dBFS;
* a noise floor tracks the room — it falls fast (gaps between words pull it
  down) and rises slowly, so a fan that switches on is learned within a couple
  of seconds while speech can't drag the floor up to itself;
* a phrase starts when a few consecutive frames sit well above the floor, and
  carries ~200 ms of audio from before the trigger so the first consonant
  isn't clipped;
* it ends after ~400 ms of quiet (keeping a short tail), or at the server's
  maximum phrase length — cut at the quietest point of the last second so a
  long monologue isn't split mid-word;
* anything whose speech lasts less than the server's minimum is a blip (a
  cough, a click) and is dropped.

Sync mode (voice kept in step with the video) wants short phrases, so each
phrase's conversion fits inside the fixed sync delay: they are capped at 2.5 s,
and once past 1.5 s the first quiet frame ends one. Every phrase carries the
position of its first sample so the caller can time its playback; a cut never
loses or repeats audio — the next phrase starts exactly where the last ended.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

_FULL_SCALE = 32768.0
_SILENCE_DB = -100.0

SYNC_MAX_PHRASE_S = 2.5
SYNC_SOFT_CUT_S = 1.5
SYNC_CUT_SEARCH_S = 0.8


@dataclass(frozen=True)
class SegmenterConfig:
    sample_rate: int = 16_000
    frame_ms: int = 20
    min_phrase_s: float = 0.3
    max_phrase_s: float = 15.0
    # Stay this far under the server's maximum so rounding can never push a
    # phrase over it.
    max_margin_s: float = 0.1
    pre_roll_s: float = 0.2
    hangover_s: float = 0.4  # quiet that ends a phrase
    tail_s: float = 0.1  # quiet kept on the end of a finished phrase
    start_db: float = 9.0  # above the floor to open a phrase
    stop_db: float = 6.0  # above the floor to count as still speaking
    abs_gate_dbfs: float = -55.0  # never speech below this, however quiet the room
    start_frames: int = 2  # consecutive loud frames needed to open a phrase
    calibration_s: float = 0.3  # first audio only measures the room
    floor_rise_s: float = 2.0
    floor_fall_s: float = 0.1
    cut_search_s: float = 1.0
    # Past this length, the first quiet frame ends the phrase (sync mode).
    soft_max_s: float | None = None

    @property
    def frame_samples(self) -> int:
        return max(1, int(self.sample_rate * self.frame_ms / 1000))

    @property
    def frame_s(self) -> float:
        return self.frame_samples / self.sample_rate

    def frames(self, seconds: float) -> int:
        return max(0, round(seconds / self.frame_s))


def sync_config(base: SegmenterConfig) -> SegmenterConfig:
    """Short phrases for voice/video sync (see the module docstring)."""
    return replace(
        base,
        max_phrase_s=min(base.max_phrase_s, SYNC_MAX_PHRASE_S),
        soft_max_s=SYNC_SOFT_CUT_S,
        cut_search_s=SYNC_CUT_SEARCH_S,
    )


@dataclass(frozen=True)
class Phrase:
    samples: np.ndarray  # int16 mono
    sample_rate: int
    start_sample: int = 0  # position of the first sample in everything pushed so far

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sample_rate

    def to_bytes(self) -> bytes:
        """Signed 16-bit little-endian, as the server expects."""
        return self.samples.astype("<i2", copy=False).tobytes()


def frame_dbfs(frame: np.ndarray) -> float:
    """RMS level of int16 samples in dBFS; digital silence floors at -100."""
    if frame.size == 0:
        return _SILENCE_DB
    rms = math.sqrt(float(np.mean(np.square(frame.astype(np.float64)))))
    if rms <= 0.0:
        return _SILENCE_DB
    return max(20.0 * math.log10(rms / _FULL_SCALE), _SILENCE_DB)


def as_int16(pcm: bytes | bytearray | memoryview | np.ndarray) -> np.ndarray:
    if isinstance(pcm, np.ndarray):
        if pcm.dtype == np.int16:
            return pcm.reshape(-1)
        if np.issubdtype(pcm.dtype, np.floating):
            return (np.clip(pcm.reshape(-1), -1.0, 1.0) * 32767).astype(np.int16)
        return pcm.reshape(-1).astype(np.int16)
    return np.frombuffer(bytes(pcm), dtype="<i2").astype(np.int16)


class PhraseSegmenter:
    """Feed arbitrary-sized chunks with push(); finished phrases come back."""

    def __init__(self, config: SegmenterConfig | None = None) -> None:
        c = config or SegmenterConfig()
        self.config = c
        self._fs = c.frame_samples
        self._max_frames = max(1, int((c.max_phrase_s - c.max_margin_s) / c.frame_s))
        self._min_frames = max(1, math.ceil(c.min_phrase_s / c.frame_s - 1e-9))
        self._pre_frames = c.frames(c.pre_roll_s)
        self._hang_frames = max(1, c.frames(c.hangover_s))
        self._tail_frames = c.frames(c.tail_s)
        self._calib_frames = c.frames(c.calibration_s)
        self._soft_frames = c.frames(c.soft_max_s) if c.soft_max_s else 0
        self._carry = np.zeros(0, dtype=np.int16)
        self._pushed = 0
        self._next_frame = 0  # index of the next frame to come
        self._floor: float | None = None
        self._calib: list[float] = []
        self._pre: deque[tuple[np.ndarray, float, int]] = deque(
            maxlen=self._pre_frames + max(1, c.start_frames)
        )
        self._loud_run = 0
        self._reset_phrase()

    # ── public ────────────────────────────────────────────────────────

    @property
    def in_phrase(self) -> bool:
        return self._active

    @property
    def noise_floor_dbfs(self) -> float | None:
        return self._floor

    @property
    def samples_seen(self) -> int:
        """Samples pushed so far — the clock that Phrase.start_sample counts in."""
        return self._pushed

    def push(self, pcm: bytes | bytearray | memoryview | np.ndarray) -> list[Phrase]:
        samples = as_int16(pcm)
        self._pushed += len(samples)
        if self._carry.size:
            samples = np.concatenate([self._carry, samples])
        whole = len(samples) // self._fs
        out: list[Phrase] = []
        for i in range(whole):
            out.extend(self._on_frame(samples[i * self._fs : (i + 1) * self._fs].copy()))
        self._carry = samples[whole * self._fs :].copy()
        return out

    def flush(self) -> list[Phrase]:
        """End of audio: close an open phrase (if it's long enough) and forget
        any partial frame."""
        out = self._close() if self._active else []
        self._carry = np.zeros(0, dtype=np.int16)
        return out

    # ── per frame ─────────────────────────────────────────────────────

    def _on_frame(self, frame: np.ndarray) -> list[Phrase]:
        level = frame_dbfs(frame)
        index = self._next_frame
        self._next_frame += 1
        if self._floor is None:
            self._pre.append((frame, level, index))
            self._calib.append(level)
            if len(self._calib) >= max(1, self._calib_frames):
                # The quiet end of what we heard: speech during calibration
                # mustn't be taken for the room.
                self._floor = float(np.percentile(self._calib, 20))
            return []
        out = self._speaking(frame, level) if self._active else self._idle(frame, level, index)
        self._adapt(level)
        return out

    def _thresholds(self) -> tuple[float, float]:
        c = self.config
        floor = self._floor if self._floor is not None else _SILENCE_DB
        start = max(floor + c.start_db, c.abs_gate_dbfs)
        stop = max(floor + c.stop_db, c.abs_gate_dbfs - 3.0)
        return start, stop

    def _adapt(self, level: float) -> None:
        assert self._floor is not None
        c = self.config
        tau = c.floor_rise_s if level > self._floor else c.floor_fall_s
        alpha = 1.0 - math.exp(-c.frame_s / max(tau, 1e-6))
        self._floor += alpha * (level - self._floor)

    def _idle(self, frame: np.ndarray, level: float, index: int) -> list[Phrase]:
        self._pre.append((frame, level, index))
        start, _stop = self._thresholds()
        self._loud_run = self._loud_run + 1 if level >= start else 0
        if self._loud_run < max(1, self.config.start_frames):
            return []
        items = list(self._pre)
        self._pre.clear()
        self._active = True
        self._start_frame = items[0][2]
        self._frames = [f for f, _, _ in items]
        self._levels = [lv for _, lv, _ in items]
        self._first_voiced = len(items) - self._loud_run
        self._last_voiced = len(items) - 1
        self._silence_run = 0
        self._loud_run = 0
        return []

    def _speaking(self, frame: np.ndarray, level: float) -> list[Phrase]:
        self._frames.append(frame)
        self._levels.append(level)
        _start, stop = self._thresholds()
        if level >= stop:
            self._silence_run = 0
            self._last_voiced = len(self._frames) - 1
        else:
            self._silence_run += 1
        if self._silence_run >= self._hang_frames:
            return self._close()
        if self._soft_frames and len(self._frames) >= self._soft_frames and level < stop:
            return self._split(len(self._frames) - 1)  # a natural pause: end here
        if len(self._frames) >= self._max_frames:
            return self._cut()
        return []

    # ── finishing a phrase ────────────────────────────────────────────

    def _reset_phrase(self) -> None:
        self._active = False
        self._start_frame = 0
        self._frames: list[np.ndarray] = []
        self._levels: list[float] = []
        self._first_voiced = -1
        self._last_voiced = -1
        self._silence_run = 0

    def _emit(self, frames: list[np.ndarray], voiced_frames: int, start_frame: int) -> list[Phrase]:
        if not frames or voiced_frames < self._min_frames:
            return []  # a blip — not worth a round trip or a charge
        return [Phrase(np.concatenate(frames), self.config.sample_rate, start_frame * self._fs)]

    def _close(self) -> list[Phrase]:
        end = min(len(self._frames), self._last_voiced + 1 + self._tail_frames)
        voiced = self._last_voiced - self._first_voiced + 1 if self._last_voiced >= 0 else 0
        head = self._frames[:end]
        start = self._start_frame
        leftover = [
            (frame, level, start + end + i)
            for i, (frame, level) in enumerate(
                zip(self._frames[end:], self._levels[end:], strict=True)
            )
        ]
        self._reset_phrase()
        self._pre.extend(leftover)  # the quiet after a phrase is the next one's pre-roll
        return self._emit(head, voiced, start)

    def _cut(self) -> list[Phrase]:
        """At the length limit: split at the quietest frame of the last
        second (0.8 s in sync mode), send the head, keep going with the rest."""
        search = min(self.config.frames(self.config.cut_search_s), len(self._frames) - 1)
        cut = len(self._frames)
        if search > 0:
            window = self._levels[-search:]
            candidate = len(self._frames) - search + int(np.argmin(window))
            if candidate - max(self._first_voiced, 0) >= self._min_frames:
                cut = candidate
        return self._split(cut)

    def _split(self, cut: int) -> list[Phrase]:
        """Send frames[:cut] as a phrase; frames[cut:] carry on as the next one,
        starting exactly where this one ends (nothing lost, nothing repeated)."""
        voiced_end = min(self._last_voiced, cut - 1)
        voiced = voiced_end - self._first_voiced + 1 if voiced_end >= 0 else 0
        head = self._frames[:cut]
        start = self._start_frame
        self._frames = self._frames[cut:]
        self._levels = self._levels[cut:]
        self._start_frame = start + cut
        # Still mid-phrase: the remainder (possibly empty) carries on, and the
        # usual quiet/length rules decide when it ends.
        self._first_voiced = 0
        self._last_voiced = self._last_voiced - cut
        return self._emit(head, voiced, start)
