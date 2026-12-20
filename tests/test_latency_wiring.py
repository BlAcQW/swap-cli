"""The live engine-delay meter sees every camera frame and every swapped frame."""

from __future__ import annotations

import asyncio
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from swap_cli import camera as camera_mod  # noqa: E402
from swap_cli import display as disp_mod  # noqa: E402
from swap_cli.display import Display  # noqa: E402


class _Frame:
    def __init__(self, value: int) -> None:
        self.bgr = np.full((72, 128, 3), value, np.uint8)

    def to_ndarray(self, format: str) -> np.ndarray:
        assert format == "bgr24"
        return self.bgr


def test_display_shows_each_swapped_frame_to_the_meter(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    for fn in ("namedWindow", "resizeWindow", "imshow", "waitKey",
               "destroyAllWindows", "setWindowProperty"):
        monkeypatch.setattr(disp_mod.cv2, fn, lambda *a, **k: 0, raising=False)
    frames = [_Frame(10), _Frame(200)]

    async def recv():  # type: ignore[no-untyped-def]
        if frames:
            return frames.pop(0)
        raise RuntimeError("")  # stream ended

    track = MagicMock()
    track.recv = recv
    seen: list = []
    disp = Display(track=track, show_window=False,
                   motion_tap=lambda bgr, t: seen.append((int(bgr[0, 0, 0]), t)))
    disp._clock = lambda: 42.0
    asyncio.run(disp._loop())
    assert seen == [(10, 42.0), (200, 42.0)]


def test_a_broken_meter_never_stops_the_picture(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    for fn in ("namedWindow", "resizeWindow", "imshow", "waitKey",
               "destroyAllWindows", "setWindowProperty"):
        monkeypatch.setattr(disp_mod.cv2, fn, lambda *a, **k: 0, raising=False)
    frames = [_Frame(10), _Frame(200)]

    async def recv():  # type: ignore[no-untyped-def]
        if frames:
            return frames.pop(0)
        raise RuntimeError("")

    def boom(_bgr, _t) -> None:  # type: ignore[no-untyped-def]
        raise ValueError("meter broke")

    track = MagicMock()
    track.recv = recv
    disp = Display(track=track, show_window=False, motion_tap=boom)
    asyncio.run(disp._loop())
    assert disp.latest_frame() is not None and int(disp.latest_frame()[0, 0, 0]) == 200


class _FakeCapture:
    def __init__(self, *_a, **_k) -> None:
        self.frame = np.full((72, 128, 3), 77, np.uint8)

    def isOpened(self) -> bool:  # noqa: N802 — cv2's name
        return True

    def set(self, *_a) -> bool:
        return True

    def read(self):  # type: ignore[no-untyped-def]
        return True, self.frame

    def release(self) -> None:
        pass


def _fake_cv2(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Other tests may stub cv2 out; the camera only needs these bits."""
    fake = types.SimpleNamespace(
        VideoCapture=_FakeCapture, CAP_DSHOW=700, CAP_AVFOUNDATION=1200, CAP_V4L2=200,
        CAP_PROP_FRAME_WIDTH=3, CAP_PROP_FRAME_HEIGHT=4, CAP_PROP_FPS=5,
        COLOR_BGR2RGB=4, cvtColor=lambda frame, _code: frame[..., ::-1].copy(),
    )
    monkeypatch.setattr(camera_mod, "cv2", fake)

    class _VideoFrame:
        @staticmethod
        def from_ndarray(array, format):  # type: ignore[no-untyped-def]
            frame = types.SimpleNamespace(height=array.shape[0], width=array.shape[1])
            return frame

    monkeypatch.setattr(camera_mod, "av", types.SimpleNamespace(VideoFrame=_VideoFrame))


def test_camera_shows_each_captured_frame_to_the_meter(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    _fake_cv2(monkeypatch)
    seen: list = []
    track = camera_mod.CameraTrack(device=0, width=128, height=72, fps=20,
                                   on_frame=lambda bgr, t: seen.append((int(bgr[0, 0, 0]), t)))
    asyncio.run(track.recv())
    assert len(seen) == 1
    assert seen[0][0] == 77
    assert isinstance(seen[0][1], float)


def test_a_broken_meter_never_stops_the_camera(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    _fake_cv2(monkeypatch)

    def boom(_bgr, _t) -> None:  # type: ignore[no-untyped-def]
        raise ValueError("meter broke")

    track = camera_mod.CameraTrack(device=0, width=128, height=72, fps=20, on_frame=boom)
    frame = asyncio.run(track.recv())
    assert frame.width == 128
