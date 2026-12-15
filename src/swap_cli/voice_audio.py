"""Audio plumbing for the voice changer: device opening, resampling and the
playback buffer. Never imports sounddevice itself — the caller hands in the
module (or a fake in tests), so nothing here needs PortAudio to import.
"""

from __future__ import annotations

import contextlib
import math
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

import numpy as np

# Rates most devices accept, tried after the one we want and the device's own.
_FALLBACK_RATES = (48_000, 44_100)
FADE_S = 0.008  # fade at phrase edges, so a cut mid-waveform doesn't click
MAX_BUFFER_S = 30.0  # never queue more than this; beyond it the oldest goes


def load_sounddevice() -> Any:
    """Import sounddevice, turning "PortAudio isn't installed" into a sentence."""
    try:
        import sounddevice  # type: ignore[import-not-found]
    except (ImportError, OSError) as err:
        raise RuntimeError(
            "audio isn't available on this computer "
            f"({err}). On Linux: sudo apt install libportaudio2"
        ) from err
    return sounddevice


class LinearResampler:
    """Streaming linear-interpolation resampler for int16 mono.

    Keeps its position and the last sample between calls, so feeding audio in
    pieces gives the same result as feeding it at once — no clicks at chunk
    boundaries. Linear is plenty for speech headed into a call.
    """

    def __init__(self, src_rate: int, dst_rate: int) -> None:
        if src_rate <= 0 or dst_rate <= 0:
            raise ValueError("sample rates must be positive")
        self.src_rate = src_rate
        self.dst_rate = dst_rate
        self._step = src_rate / dst_rate
        self._pos = 0.0  # next output position, in input samples from _last
        self._last: float | None = None

    def process(self, samples: np.ndarray) -> np.ndarray:
        x = np.asarray(samples, dtype=np.int16).reshape(-1)
        if self.src_rate == self.dst_rate:
            return x.copy()
        if x.size == 0:
            return np.zeros(0, dtype=np.int16)
        values = x.astype(np.float64)
        if self._last is not None:
            values = np.concatenate([[self._last], values])
        last_index = len(values) - 1
        if last_index < self._pos:
            self._pos -= last_index
            self._last = float(values[-1])
            return np.zeros(0, dtype=np.int16)
        positions = np.arange(self._pos, last_index + 1e-9, self._step)
        out = np.interp(positions, np.arange(len(values)), values)
        self._pos = positions[-1] + self._step - last_index
        self._last = float(values[-1])
        return np.clip(np.round(out), -32768, 32767).astype(np.int16)


class OutputBuffer:
    """Converted speech waiting to be played.

    The PortAudio callback (its own thread) drains it in real time and plays
    silence whenever it's empty — so the output is silent while a phrase is
    being converted, and the caller's own voice never reaches it.

    A write may carry `not_before` (a time.monotonic() instant): that audio
    then starts no earlier than that moment — silence until then — which is how
    the voice is kept in step with the delayed video. Audio that is already
    late starts at once. Everything plays strictly in write order, so phrases
    never overlap: a scheduled phrase waits for the one before it to finish.

    It never holds more than MAX_BUFFER_S: if the device stops draining it (a
    dead output), the oldest audio is dropped rather than growing forever.
    `last_read` says when the device last asked for audio (for the watchdog).
    """

    def __init__(
        self,
        channels: int = 1,
        rate: int = 24_000,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.channels = channels
        self.rate = rate
        # Seconds between a callback and its sound leaving the device; added
        # to "now" when deciding whether scheduled audio is due.
        self.latency = 0.0
        # Called (from the audio thread) with how late each scheduled write
        # actually started, in seconds (≈0 when on time).
        self.on_start: Callable[[float], None] | None = None
        self.max_seconds = MAX_BUFFER_S
        self.dropped = 0  # samples thrown away by the cap
        self.last_read: float | None = None  # monotonic time of the last device callback
        self._clock = clock
        self._lock = threading.Lock()
        self._chunks: deque[list[Any]] = deque()  # [samples, not_before | None]
        self._offset = 0
        self._pending = 0

    @property
    def pending(self) -> int:
        """Samples (per channel) not yet played."""
        with self._lock:
            return self._pending

    def write(
        self, samples: np.ndarray, not_before: float | None = None, *, fade_in: bool = False
    ) -> None:
        mono = np.asarray(samples, dtype=np.int16).reshape(-1).copy()
        if mono.size == 0:
            return
        if fade_in:
            n = min(mono.size, max(1, int(FADE_S * self.rate)))
            mono[:n] = (mono[:n] * (np.arange(n) / n)).astype(np.int16)
        with self._lock:
            self._chunks.append([mono, not_before])
            self._pending += mono.size
            limit = int(self.max_seconds * self.rate)
            while self._pending > limit and len(self._chunks) > 1:
                gone = self._chunks.popleft()[0].size - self._offset
                self._offset = 0
                self._pending -= gone
                self.dropped += gone

    def fade_out_tail(self) -> None:
        """Fade the last few ms not yet played to silence (end of a phrase)."""
        with self._lock:
            n = max(1, int(FADE_S * self.rate))
            done = 0  # samples faded so far, counted back from the end
            for index in range(len(self._chunks) - 1, -1, -1):
                samples = self._chunks[index][0]
                start = self._offset if index == 0 else 0
                take = min(n - done, samples.size - start)
                if take <= 0:
                    break
                distance = np.arange(take - 1, -1, -1) + done  # 0 at the very end
                tail = samples[samples.size - take :]
                samples[samples.size - take :] = (tail * (distance / n)).astype(np.int16)
                done += take
                if done >= n:
                    break

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._offset = 0
            self._pending = 0

    def finish_time(self, now: float | None = None) -> float:
        """When everything buffered will have played, if nothing more arrives."""
        with self._lock:
            t = self._clock() if now is None else now
            for i, (samples, not_before) in enumerate(self._chunks):
                if not_before is not None:
                    t = max(t, not_before)
                left = samples.size - (self._offset if i == 0 else 0)
                t += left / self.rate
            return t

    def read(self, frames: int, now: float | None = None) -> np.ndarray:
        """`frames` mono samples for the device, silence wherever there's
        nothing (yet) to play."""
        out = np.zeros(frames, dtype=np.int16)
        filled = consumed = 0
        lateness: list[float] = []
        with self._lock:
            start = (self._clock() if now is None else now) + self.latency
            while filled < frames and self._chunks:
                head = self._chunks[0]
                if self._offset == 0 and head[1] is not None:
                    wait = head[1] - (start + filled / self.rate)
                    if wait > 0:
                        gap = math.ceil(wait * self.rate - 1e-6)  # float noise ≠ a sample
                        if gap >= frames - filled:
                            break  # not due within this block
                        filled += gap  # silence, then the phrase starts mid-block
                    lateness.append(start + filled / self.rate - head[1])
                    head[1] = None
                samples = head[0]
                take = min(frames - filled, samples.size - self._offset)
                out[filled : filled + take] = samples[self._offset : self._offset + take]
                filled += take
                consumed += take
                self._offset += take
                if self._offset >= samples.size:
                    self._chunks.popleft()
                    self._offset = 0
            self._pending -= consumed
        if self.on_start is not None:
            for late in lateness:
                with contextlib.suppress(Exception):
                    self.on_start(late)
        return out

    def callback(self, outdata: Any, frames: int, time_info: Any, status: Any) -> None:
        """sounddevice RawOutputStream callback. Must never raise."""
        try:
            self.last_read = self._clock()
            mono = self.read(frames)
            data = np.repeat(mono, self.channels) if self.channels > 1 else mono
            outdata[:] = data.astype("<i2", copy=False).tobytes()
        except Exception:  # a broken callback would kill the stream
            outdata[:] = b"\x00" * (frames * self.channels * 2)


def stream_latency(stream: Any) -> float:
    """A stream's reported latency in seconds (0 when unknown)."""
    value = getattr(stream, "latency", 0.0)
    if isinstance(value, tuple):  # duplex streams report (in, out)
        value = value[-1]
    return float(value) if isinstance(value, (int, float)) and value > 0 else 0.0


def candidate_rates(sd: Any, device: int | None, kind: str, preferred: int) -> list[int]:
    rates = [int(preferred)]
    try:
        default = int(sd.query_devices(device, kind)["default_samplerate"])
    except Exception:  # unknown device or no default — just try the usual rates
        default = 0
    for rate in (default, *_FALLBACK_RATES):
        if rate > 0 and rate not in rates:
            rates.append(rate)
    return rates


def open_stream(
    factory: Callable[..., Any],
    rates: list[int],
    **kwargs: Any,
) -> tuple[Any, int, int]:
    """Try each (rate, mono then stereo) until the device accepts one.

    Returns (stream, rate, channels). Raises the last error if none work.
    """
    last_err: Exception | None = None
    for rate in rates:
        for channels in (1, 2):
            try:
                stream = factory(samplerate=rate, channels=channels, dtype="int16", **kwargs)
            except Exception as err:  # PortAudioError, ValueError, …
                last_err = err
                continue
            return stream, rate, channels
    raise RuntimeError(str(last_err) if last_err else "no usable sample rate")


def to_mono(samples: np.ndarray, channels: int) -> np.ndarray:
    if channels <= 1:
        return samples
    usable = samples[: len(samples) - len(samples) % channels]
    return usable.reshape(-1, channels).mean(axis=1).astype(np.int16)
