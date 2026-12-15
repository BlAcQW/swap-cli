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
ENGINE_LATENCY_S = {"vidu": 0.8, "eden": 0.5, "decart": 0.3, "fal": 0.3}
DEFAULT_ENGINE_LATENCY_S = 0.3
JPEG_QUALITY = 85


def video_hold(delay_s: float, engine: str | None, offset_s: float = 0.0) -> float:
    """Seconds to hold each frame: max(0, D - engine latency + user offset).
    A positive offset makes the video later."""
    latency = ENGINE_LATENCY_S.get((engine or "").strip().lower(), DEFAULT_ENGINE_LATENCY_S)
    return max(0.0, delay_s - latency + offset_s)


def _encode_jpeg(frame: np.ndarray) -> Any:
    try:
        import cv2

        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        if ok:
            return buf
    except Exception:  # cv2 missing or a frame it can't encode
        pass
    return frame.copy()  # fall back to the raw frame rather than lose it


def _decode_jpeg(item: Any) -> np.ndarray | None:
    if isinstance(item, np.ndarray) and item.ndim == 3:
        return item  # stored raw
    try:
        import cv2

        return cv2.imdecode(item, cv2.IMREAD_COLOR)
    except Exception:
        return None


class FrameDelayLine:
    """A delay line for video frames. Not thread-safe: one caller (the
    display loop) pushes and receives frames."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        encode: Callable[[np.ndarray], Any] = _encode_jpeg,
        decode: Callable[[Any], np.ndarray | None] = _decode_jpeg,
        slack_s: float = 1.0,
        max_fps: float = 60.0,
    ) -> None:
        self._clock = clock
        self._encode = encode
        self._decode = decode
        self._slack_s = slack_s
        self._max_fps = max_fps
        self._frames: deque[tuple[float, Any]] = deque()

    def __len__(self) -> int:
        return len(self._frames)

    def clear(self) -> None:
        self._frames.clear()

    def push(self, frame: np.ndarray, hold: float) -> np.ndarray | None:
        """Add a frame that just arrived; return the newest frame now due, or
        None while nothing is due yet. hold <= 0 passes frames straight through."""
        now = self._clock()
        if hold <= 0:
            self._frames.clear()
            return frame
        self._frames.append((now, self._encode(frame)))
        due: Any = None
        while self._frames and self._frames[0][0] + hold <= now:
            due = self._frames.popleft()[1]  # older due frames are skipped, not burst out
        # Memory bound: never keep more than hold + slack seconds of frames,
        # however fast they arrive.
        limit = max(1, math.ceil((hold + self._slack_s) * self._max_fps))
        while len(self._frames) > limit:
            self._frames.popleft()
        return None if due is None else self._decode(due)
