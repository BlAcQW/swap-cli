"""How late the swapped picture is, measured live during the call.

Lip sync holds the virtual camera back by D - engine delay (video_delay.py).
That delay depends on the engine and on the customer's internet, so a fixed
per-engine guess can leave lips a few tenths of a second off. Instead we
compare movement: every camera frame and every swapped frame gets a "how much
changed since the last frame" number, and the time shift that best lines the
two series up is the engine's delay. Background redraws don't matter — only
when things move.

When it can't tell (sitting still, a perfectly regular rhythm, too little of
the call so far) it says None and lip sync uses the per-engine guess.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from contextlib import suppress
from typing import Any

import numpy as np

MOTION_SIZE = (64, 36)  # frames are shrunk to this before comparing
WINDOW_S = 20.0  # history kept for each side
STEP_S = 0.02  # time grid both series are put on
SMOOTH_S = 0.1  # light smoothing so different frame rates line up
MAX_LAG_S = 4.0
MIN_SPAN_S = 8.0  # camera history needed before trusting a match
MIN_MATCH = 0.5  # correlation at the best shift
MIN_MARGIN = 0.1  # …and by how much it must beat any shift SIDE_S away
SIDE_S = 0.3
ESTIMATE_EVERY_S = 2.0
KEEP_READINGS = 5  # the answer is the median of the last few readings
ANNOUNCE_CHANGE_S = 0.1

Series = tuple[np.ndarray, np.ndarray]


def _small_gray(frame: np.ndarray) -> np.ndarray:
    import cv2

    if frame.ndim == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    elif frame.ndim != 2:
        raise ValueError("not an image")
    return cv2.resize(frame, MOTION_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)


class MotionTrace:
    """(time, how much the picture changed since the previous frame), recent only."""

    def __init__(self, window_s: float = WINDOW_S) -> None:
        self._window = window_s
        self._prev: np.ndarray | None = None
        self._points: deque[tuple[float, float]] = deque()

    def add(self, t: float, frame: np.ndarray) -> None:
        small = _small_gray(frame)
        if self._prev is not None:
            self._points.append((t, float(np.abs(small - self._prev).mean())))
            while self._points and self._points[0][0] < t - self._window:
                self._points.popleft()
        self._prev = small

    def series(self) -> Series:
        if not self._points:
            return np.empty(0), np.empty(0)
        times, values = zip(*self._points, strict=True)
        return np.asarray(times, dtype=float), np.asarray(values, dtype=float)


def _smooth(values: np.ndarray, axis: int = -1) -> np.ndarray:
    width = max(1, round(SMOOTH_S / STEP_S))
    kernel = np.ones(width) / width
    return np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="same"), axis, values)


def _normalised(values: np.ndarray) -> np.ndarray | None:
    spread = values.std(axis=-1, keepdims=True)
    if np.any(spread < 1e-6):
        return None
    return (values - values.mean(axis=-1, keepdims=True)) / spread


def estimate_lag(camera: Series, output: Series) -> tuple[float, float] | None:
    """(seconds the output trails the camera, how well they match), or None
    when the movement doesn't pin it down."""
    cam_t, cam_v = camera
    out_t, out_v = output
    if len(cam_t) < 20 or len(out_t) < 20:
        return None
    start = max(cam_t[0], out_t[0])
    end = min(cam_t[-1], out_t[-1] - MAX_LAG_S)
    if end - start < MIN_SPAN_S:
        return None
    grid = np.arange(start, end, STEP_S)
    lags = np.arange(0.0, MAX_LAG_S + STEP_S / 2, STEP_S)
    cam = _normalised(_smooth(np.interp(grid, cam_t, cam_v)))
    shifted = np.interp(grid[None, :] + lags[:, None], out_t, out_v)
    out = _normalised(_smooth(shifted, axis=1))
    if cam is None or out is None:
        return None  # nothing moved
    scores = out @ cam / grid.size
    best = int(np.argmax(scores))
    match = float(scores[best])
    if match < MIN_MATCH:
        return None
    elsewhere = np.abs(lags - lags[best]) > SIDE_S
    if elsewhere.any() and match - float(scores[elsewhere].max()) < MIN_MARGIN:
        return None  # a steady rhythm: several shifts fit as well
    lag = float(lags[best])
    if 0 < best < len(scores) - 1:  # refine between grid points
        left, right = scores[best - 1], scores[best + 1]
        curve = left - 2 * scores[best] + right
        if curve < 0:
            lag += float(np.clip(0.5 * (left - right) / curve, -0.5, 0.5)) * STEP_S
    return lag, match


class LatencyMeter:
    """Fed every camera frame and every swapped frame; `latency()` is cheap and
    re-measures at most every ESTIMATE_EVERY_S seconds."""

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        announce: Callable[[str], None] | None = None,
    ) -> None:
        self.camera = MotionTrace()
        self.output = MotionTrace()
        self._clock = clock
        self._announce = announce
        self._last_run = clock()
        self._readings: deque[float] = deque(maxlen=KEEP_READINGS)
        self._value: float | None = None
        self._announced: float | None = None

    def on_camera(self, frame: Any, t: float | None = None) -> None:
        with suppress(Exception):  # a bad frame must never break the call
            self.camera.add(self._clock() if t is None else t, frame)

    def on_output(self, frame: Any, t: float | None = None) -> None:
        with suppress(Exception):
            self.output.add(self._clock() if t is None else t, frame)

    def latency(self) -> float | None:
        now = self._clock()
        if now - self._last_run < ESTIMATE_EVERY_S:
            return self._value
        self._last_run = now
        found = None
        with suppress(Exception):
            found = estimate_lag(self.camera.series(), self.output.series())
        if found is not None:
            self._readings.append(found[0])
            self._value = float(np.median(self._readings))
            self._tell(found[1])
        return self._value

    def _tell(self, match: float) -> None:
        value = self._value
        if self._announce is None or value is None:
            return
        if self._announced is not None and abs(value - self._announced) < ANNOUNCE_CHANGE_S:
            return
        self._announced = value
        with suppress(Exception):
            self._announce(
                f"[runtime] lip sync: the swapped video is {value:.2f} s behind the camera "
                f"(measured, match {match:.2f})"
            )
