"""Measuring the face-swap engine's real delay during a call.

Lip sync holds the virtual camera back by D - engine delay. The delay depends
on the engine AND the customer's internet, so instead of a fixed guess the app
compares movement in the camera with movement in the swapped picture.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from swap_cli import engine_latency  # noqa: E402
from swap_cli.engine_latency import LatencyMeter, MotionTrace, estimate_lag  # noqa: E402


def _movement(seed: int, duration: float) -> callable:  # type: ignore[valid-type]
    """Irregular bursts of movement (a person talking, nodding, shifting)."""
    rng = np.random.default_rng(seed)
    times = np.cumsum(rng.exponential(0.6, size=int(duration * 3)))
    sizes = rng.uniform(0.5, 2.0, size=times.size)
    widths = rng.uniform(0.08, 0.25, size=times.size)

    def energy(t: float) -> float:
        return float(np.sum(sizes * np.exp(-((t - times) ** 2) / (2 * widths**2))))

    return energy


def _sampled(energy, start: float, end: float, fps: float, seed: int,  # type: ignore[no-untyped-def]
             delay: float = 0.0, noise: float = 0.05, gain: float = 1.0):
    """(times, values) at a jittery frame rate; values show energy `delay` late."""
    rng = np.random.default_rng(seed)
    times, values = [], []
    t = start
    while t < end:
        times.append(t)
        values.append(1.0 + gain * energy(t - delay) + rng.normal(0, noise))
        t += (1 / fps) * rng.uniform(0.7, 1.3)
    return np.array(times), np.array(values)


@pytest.mark.parametrize("delay", [0.35, 1.2, 2.6])
def test_finds_the_engine_delay_from_movement(delay: float) -> None:
    energy = _movement(seed=1, duration=30)
    cam = _sampled(energy, 0, 20, fps=25, seed=2)
    out = _sampled(energy, 0, 20, fps=19, seed=3, delay=delay, noise=0.1, gain=0.6)
    found = estimate_lag(cam, out)
    assert found is not None
    lag, match = found
    assert lag == pytest.approx(delay, abs=0.05)
    assert match > 0.5


def test_unrelated_pictures_give_no_answer() -> None:
    cam = _sampled(_movement(seed=1, duration=30), 0, 20, fps=25, seed=2)
    out = _sampled(_movement(seed=9, duration=30), 0, 20, fps=19, seed=3)
    assert estimate_lag(cam, out) is None


def test_too_little_history_gives_no_answer() -> None:
    energy = _movement(seed=1, duration=30)
    cam = _sampled(energy, 0, 6, fps=25, seed=2)
    out = _sampled(energy, 0, 6, fps=19, seed=3, delay=1.2)
    assert estimate_lag(cam, out) is None


def test_a_steady_rhythm_is_ambiguous_so_no_answer() -> None:
    # Nodding exactly once a second matches at 0.2 s, 1.2 s, 2.2 s… equally well.
    def rhythm(t: float) -> float:
        return 1.0 + np.sin(2 * np.pi * t)

    cam = _sampled(rhythm, 0, 20, fps=25, seed=2, noise=0.01)
    out = _sampled(rhythm, 0, 20, fps=19, seed=3, delay=1.2, noise=0.01)
    assert estimate_lag(cam, out) is None


def test_sitting_still_gives_no_answer() -> None:
    flat = _sampled(lambda _t: 0.0, 0, 20, fps=25, seed=2, noise=0.0)
    assert estimate_lag(flat, flat) is None


# ── frames → motion ───────────────────────────────────────────────────────


def _frame(x: int, size: int = 200) -> np.ndarray:
    img = np.full((720, 1280, 3), 180, np.uint8)
    img[260:260 + size, x:x + size] = 30
    return img


def test_motion_trace_measures_change_between_frames() -> None:
    trace = MotionTrace()
    trace.add(0.0, _frame(100))
    trace.add(0.05, _frame(100))  # nothing moved
    trace.add(0.10, _frame(400))  # the square jumped
    times, values = trace.series()
    assert list(times) == [0.05, 0.10]
    assert values[0] == pytest.approx(0.0, abs=0.01)
    assert values[1] > 5


def test_motion_trace_forgets_old_frames() -> None:
    trace = MotionTrace(window_s=5.0)
    for i in range(200):
        trace.add(i * 0.05, _frame(100 + (i % 7) * 30))
    times, _ = trace.series()
    assert times[0] >= 200 * 0.05 - 5.0 - 0.05


def test_motion_trace_takes_frames_of_any_size() -> None:
    trace = MotionTrace()
    trace.add(0.0, _frame(100))
    trace.add(0.05, np.zeros((768, 1364, 3), np.uint8))  # Vidu's output size
    assert len(trace.series()[0]) == 1


# ── the meter as the app uses it ──────────────────────────────────────────


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def _run_call(meter: LatencyMeter, clock: _Clock, delay: float, seconds: float) -> None:
    """Camera frames now; the same picture comes back `delay` later."""
    rng = np.random.default_rng(5)
    positions = np.cumsum(rng.choice([0, 0, 0, 60, -60, 150, -150], size=4000))
    positions = 300 + np.abs(positions) % 700
    step = 0.05
    for i in range(int(seconds / step)):
        clock.t = i * step
        meter.on_camera(_frame(int(positions[i])), clock.t)
        j = round((clock.t - delay) / step)
        if j >= 0:
            meter.on_output(_frame(int(positions[j])), clock.t + 0.002)
        meter.latency()


def test_meter_measures_a_call() -> None:
    clock = _Clock()
    meter = LatencyMeter(clock=clock)
    _run_call(meter, clock, delay=1.35, seconds=25)
    assert meter.latency() == pytest.approx(1.35, abs=0.06)


def test_meter_has_no_answer_before_enough_of_the_call() -> None:
    clock = _Clock()
    meter = LatencyMeter(clock=clock)
    _run_call(meter, clock, delay=1.2, seconds=5)
    assert meter.latency() is None


def test_meter_works_out_the_delay_only_every_few_seconds(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    calls = []
    real = engine_latency.estimate_lag

    def counting(*args, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(engine_latency, "estimate_lag", counting)
    clock = _Clock()
    meter = LatencyMeter(clock=clock)
    _run_call(meter, clock, delay=1.2, seconds=20)
    # One per ESTIMATE_EVERY_S, not one per frame (400 frames).
    assert len(calls) <= 20 / engine_latency.ESTIMATE_EVERY_S + 1


def test_meter_answer_is_steady_against_one_odd_reading(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    readings = iter([(1.2, 0.8), (1.25, 0.8), (3.9, 0.6), (1.22, 0.8), (1.18, 0.8)])
    monkeypatch.setattr(engine_latency, "estimate_lag", lambda *a, **k: next(readings))
    clock = _Clock()
    meter = LatencyMeter(clock=clock)
    answers = []
    for _ in range(5):
        clock.t += engine_latency.ESTIMATE_EVERY_S
        answers.append(meter.latency())
    assert answers[-1] == pytest.approx(1.22, abs=0.03)
    assert all(a is not None and a < 2.0 for a in answers)


def test_a_broken_frame_never_breaks_the_call() -> None:
    meter = LatencyMeter()
    meter.on_camera(None, 0.0)  # type: ignore[arg-type]
    meter.on_output(np.zeros((2,), np.uint8), 0.0)
    assert meter.latency() is None
