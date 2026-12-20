"""Hold the virtual-camera video back so lips line up with the changed voice.

The voice changer works phrase by phrase: a phrase is heard about D seconds
after it was spoken (conversion time + a safety margin). The face swap shows
lips almost at once. To line them up we delay the VIDEO by the same amount,
like a broadcast delay — only on the virtual camera the call sees. The local
preview window (and the MP4 recording) stay live.

Frames are stamped when they arrive and released once `arrival + hold <= now`.
If several are due at once only the newest is sent (no bursts). Buffered frames
are kept JPEG-encoded so seconds of 720p video cost a few MB, not hundreds.
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable
from typing import Any

import numpy as np

# How long each engine takes to show lips after the camera saw them, roughly.
# The video already lags by this much, so it needs that much less holding back.
# Vidu measured 2026-12-20 (person jumps, 25 samples): median 1.19 s, p90 1.30 s.
ENGINE_LATENCY_S = {"vidu": 1.2, "eden": 0.5, "decart": 0.3, "fal": 0.3}
DEFAULT_ENGINE_LATENCY_S = 0.3
JPEG_QUALITY = 85
MAX_BYTES = 256 * 1024 * 1024  # hard ceiling on buffered video, whatever the frames
MAX_RAMP_RATE = 0.5  # seconds of hold change per second (≤ 1 s per 2 s)


def video_hold(
    delay_s: float, engine: str | None, offset_s: float = 0.0, measured_s: float | None = None
) -> float:
    """Seconds to hold each frame: max(0, D - engine latency + user offset).
    The engine latency is the one measured during this call (engine_latency.py)
    when there is one, else the per-engine guess. A positive offset makes the
    video later."""
    latency = measured_s
    if latency is None:
        latency = ENGINE_LATENCY_S.get((engine or "").strip().lower(), DEFAULT_ENGINE_LATENCY_S)
    return max(0.0, delay_s - latency + offset_s)


def _encode_jpeg(frame: np.ndarray) -> Any:
    """JPEG bytes, or None if the frame can't be encoded (then the delay line
    stops delaying rather than buffering raw frames — ~2.7 MB each at 720p)."""
    try:
        import cv2

        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        if ok:
            return buf
    except Exception:  # cv2 missing or a frame it can't encode
        pass
    return None


def _decode_jpeg(item: Any) -> np.ndarray | None:
    try:
        import cv2

        return cv2.imdecode(item, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _nbytes(item: Any) -> int:
    return int(getattr(item, "nbytes", 0) or 0)


class FrameDelayLine:
    """A delay line for video frames. Not thread-safe: one caller (the
    virtual-camera worker) pushes and receives frames."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        encode: Callable[[np.ndarray], Any] = _encode_jpeg,
        decode: Callable[[Any], np.ndarray | None] = _decode_jpeg,
        slack_s: float = 1.0,
        max_fps: float = 60.0,
        max_bytes: int = MAX_BYTES,
    ) -> None:
        self._clock = clock
        self._encode = encode
        self._decode = decode
        self._slack_s = slack_s
        self._max_fps = max_fps
        self._max_bytes = max_bytes
        self._frames: deque[tuple[float, Any]] = deque()
        self._bytes = 0
        self.disabled = False  # frames couldn't be encoded: pass through, no delay

    def __len__(self) -> int:
        return len(self._frames)

    @property
    def stored_bytes(self) -> int:
        return self._bytes

    def clear(self) -> None:
        self._frames.clear()
        self._bytes = 0

    def push(self, frame: np.ndarray, hold: float, now: float | None = None) -> np.ndarray | None:
        """Add a frame that arrived at `now` (default: the clock); return the
        newest frame due by then, or None while nothing is due yet. hold <= 0
        passes frames straight through."""
        now = self._clock() if now is None else now
        if hold <= 0 or self.disabled:
            self.clear()
            return frame
        stored = self._encode(frame)
        if stored is None:
            print("[display] can't compress frames — lip-sync video delay is off", flush=True)
            self.disabled = True
            self.clear()
            return frame
        self._frames.append((now, stored))
        self._bytes += _nbytes(stored)
        due: Any = None
        while self._frames and self._frames[0][0] + hold <= now:
            due = self._pop()  # older due frames are skipped, not burst out
        # Memory bound: never more than hold + slack seconds of frames however
        # fast they arrive, nor more than max_bytes however large they are.
        limit = max(1, math.ceil((hold + self._slack_s) * self._max_fps))
        while len(self._frames) > limit or (self._bytes > self._max_bytes and len(self) > 1):
            self._pop()
        return None if due is None else self._decode(due)

    def _pop(self) -> Any:
        _arrived, item = self._frames.popleft()
        self._bytes -= _nbytes(item)
        return item


class HoldRamp:
    """Moves the video hold towards its target gradually (MAX_RAMP_RATE seconds
    of change per second), so the call's video slows down or speeds up a little
    for a few seconds instead of freezing or jumping when voice starts/stops."""

    def __init__(self, rate: float = MAX_RAMP_RATE, clock: Callable[[], float] = time.monotonic):
        self._rate = rate
        self._clock = clock
        self._value = 0.0
        self._last: float | None = None

    def step(self, target: float) -> float:
        now = self._clock()
        elapsed = 0.0 if self._last is None else max(0.0, now - self._last)
        self._last = now
        limit = self._rate * elapsed
        self._value += max(-limit, min(limit, target - self._value))
        return self._value
