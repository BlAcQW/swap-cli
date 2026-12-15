"""Voice/video sync, video side: the frame delay line and Display's use of it.

The virtual camera (what the call sees) is held back; the preview stays live.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from swap_cli import video_delay  # noqa: E402
from swap_cli.video_delay import FrameDelayLine, video_hold  # noqa: E402


class Clock:
    def __init__(self, t: float = 100.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def _frame(n: int) -> np.ndarray:
    return np.full((2, 2, 3), n, dtype=np.uint8)


def _line(clock: Clock, **kw) -> FrameDelayLine:  # type: ignore[no-untyped-def]
    return FrameDelayLine(clock=clock, encode=lambda f: f.copy(), decode=lambda f: f, **kw)


STEP = 0.125  # 8 fps; an exact binary fraction so the fake clock doesn't drift


def test_frames_come_out_exactly_hold_seconds_later() -> None:
    clock = Clock()
    line = _line(clock)
    out = []
    for n in range(24):  # 8 fps for 3 s
        got = line.push(_frame(n), hold=1.0)
        out.append(None if got is None else int(got[0, 0, 0]))
        clock.t += STEP
    assert out[:8] == [None] * 8  # nothing new for the first second
    assert out[8:] == list(range(16))  # then each frame, 1 s late, in order


def test_only_the_newest_due_frame_is_sent_when_several_are_due() -> None:
    clock = Clock()
    line = _line(clock)
    for n in range(5):  # a burst of 5 frames at once
        line.push(_frame(n), hold=1.0)
    clock.t += 2.0
    got = line.push(_frame(99), hold=1.0)
    assert int(got[0, 0, 0]) == 4  # not 0,1,2,3,4 in a burst
    assert len(line) == 1  # only the frame that isn't due yet


def test_zero_hold_passes_frames_straight_through_and_empties_the_line() -> None:
    clock = Clock()
    line = _line(clock)
    line.push(_frame(1), hold=1.0)
    frame = _frame(2)
    assert line.push(frame, hold=0.0) is frame
    assert len(line) == 0


def test_memory_is_capped_to_hold_plus_slack() -> None:
    clock = Clock()
    line = _line(clock, slack_s=1.0, max_fps=10)
    for n in range(500):  # a stalled clock: nothing ever becomes due
        line.push(_frame(n % 255), hold=2.0)
    assert len(line) == 30  # (2 s + 1 s) x 10 fps


def test_hold_changes_are_followed_frame_by_frame() -> None:
    clock = Clock()
    line = _line(clock)
    for n in range(10):
        line.push(_frame(n), hold=5.0)
        clock.t += STEP
    # The user drags the fine-tune: hold shrinks, the backlog that's now due
    # collapses to its newest frame (a jump, never a burst).
    got = line.push(_frame(10), hold=0.5)
    assert int(got[0, 0, 0]) == 6  # arrived 0.5 s before frame 10


def test_frames_are_stored_compressed() -> None:
    cv2 = pytest.importorskip("cv2")
    if not hasattr(cv2, "imencode"):
        pytest.skip("cv2 is stubbed in this run")
    rng = np.random.default_rng(0)
    frame = (rng.random((180, 320, 3)) * 40 + 100).astype(np.uint8)
    stored = video_delay._encode_jpeg(frame)
    assert stored.nbytes < frame.nbytes / 2
    back = video_delay._decode_jpeg(stored)
    assert back.shape == frame.shape
    assert np.abs(back.astype(int) - frame.astype(int)).mean() < 12


def test_encoding_falls_back_to_raw_frames_without_cv2(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "cv2", MagicMock(imencode=MagicMock(side_effect=OSError)))
    frame = _frame(7)
    stored = video_delay._encode_jpeg(frame)
    assert stored is not frame and np.array_equal(stored, frame)
    assert video_delay._decode_jpeg(stored) is stored
    monkeypatch.setitem(sys.modules, "cv2", MagicMock(imdecode=MagicMock(side_effect=OSError)))
    assert video_delay._decode_jpeg(np.zeros(10, np.uint8)) is None


@pytest.mark.parametrize(
    "engine,offset,expected",
    [("vidu", 0.0, 4.2), ("eden", 0.0, 4.5), ("decart", 0.0, 4.7), ("fal", 0.0, 4.7),
     ("unknown", 0.0, 4.7), (None, 0.0, 4.7), ("VIDU", 0.5, 4.7), ("eden", -1.5, 3.0)],
)
def test_hold_is_delay_minus_engine_latency_plus_offset(engine, offset, expected) -> None:  # type: ignore[no-untyped-def]
    assert video_hold(5.0, engine, offset) == pytest.approx(expected)


def test_hold_is_never_negative() -> None:
    assert video_hold(0.5, "vidu", -1.5) == 0.0


# ── Display: delay only on the virtual camera ─────────────────────────────


class _Vcam:
    def __init__(self) -> None:
        self.sent: list[int] = []

    def send(self, bgr: np.ndarray) -> None:
        self.sent.append(int(bgr[0, 0, 0]))

    def close(self) -> None:
        pass


def _display(hold: float | None, frames: int, clock: Clock):  # type: ignore[no-untyped-def]
    from swap_cli.display import Display

    previews: list[int] = []
    sequence = iter(range(frames))

    class _Track:
        async def recv(self):  # type: ignore[no-untyped-def]
            n = next(sequence)
            clock.t += STEP
            if n == frames - 1:
                disp._stopped.set()
            if disp.latest_frame() is not None:
                previews.append(int(disp.latest_frame()[0, 0, 0]))
            frame = MagicMock()
            frame.to_ndarray.return_value = _frame(n)
            return frame

    disp = Display(
        track=_Track(), virtual_camera=True, show_window=False,
        video_delay=None if hold is None else (lambda: hold),
    )
    disp._vcam = _Vcam()
    disp._vcam_kind = "droidcam"  # send(bgr) without colour conversion
    if hold is not None:
        disp._delay_line = _line(clock)
    asyncio.run(disp._loop())
    return disp, previews


def test_display_holds_the_virtual_camera_but_not_the_preview() -> None:
    clock = Clock()
    disp, previews = _display(hold=1.0, frames=30, clock=clock)
    assert disp._vcam.sent == list(range(22))  # each frame 1 s (8 frames) late
    assert previews == list(range(29))  # the preview showed every frame at once
    assert int(disp.latest_frame()[0, 0, 0]) == 29


def test_display_without_sync_is_unchanged() -> None:
    disp, _ = _display(hold=None, frames=12, clock=Clock())
    assert disp._vcam.sent == list(range(12))
    assert disp._delay_line is None  # nothing encoded, nothing buffered


def test_display_with_zero_hold_never_builds_a_delay_line() -> None:
    from swap_cli.display import Display

    disp = Display(track=MagicMock(), video_delay=lambda: 0.0)
    frame = _frame(3)
    assert disp._delayed_for_vcam(frame) is frame
    assert disp._delay_line is None


def test_a_broken_delay_hook_means_no_delay() -> None:
    from swap_cli.display import Display

    def boom() -> float:
        raise RuntimeError("nope")

    disp = Display(track=MagicMock(), video_delay=boom)
    frame = _frame(4)
    assert disp._delayed_for_vcam(frame) is frame
