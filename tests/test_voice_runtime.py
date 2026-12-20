"""runtime._maybe_start_voice: the voice changer is started with exactly the
options the caller chose, and nothing about it can stop the video session."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import ClassVar

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def _install_stubs() -> None:
    """runtime pulls camera → aiortc/cv2/av at import; stub them like the
    sibling runtime tests so this runs without the native media stack."""
    import types
    from unittest.mock import MagicMock

    for name, attrs in (
        ("cv2", {"VideoWriter_fourcc": MagicMock(), "VideoWriter": MagicMock()}),
        ("av", {}),
        ("aiortc", {"VideoStreamTrack": type("X", (object,), {})}),
        ("decart", {"DecartClient": MagicMock(), "models": MagicMock()}),
        ("decart.realtime", {"RealtimeClient": MagicMock(), "RealtimeConnectOptions": MagicMock()}),
        ("decart.types", {"ModelState": MagicMock(), "Prompt": MagicMock()}),
    ):
        if name not in sys.modules:
            module = types.ModuleType(name)
            for key, value in attrs.items():
                setattr(module, key, value)
            sys.modules[name] = module


_install_stubs()

from swap_cli import runtime, voice_track  # noqa: E402


class FakeTrack:
    created: ClassVar[list[FakeTrack]] = []

    def __init__(self, opts: voice_track.VoiceTrackOptions) -> None:
        self.opts = opts
        self.started_with: tuple | None = None
        FakeTrack.created.append(self)

    def start(self, on_status=None, on_wallet=None) -> None:  # type: ignore[no-untyped-def]
        self.started_with = (on_status, on_wallet)


@pytest.fixture(autouse=True)
def _fake_track(monkeypatch):  # type: ignore[no-untyped-def]
    FakeTrack.created = []
    monkeypatch.setattr(voice_track, "VoiceTrack", FakeTrack)


def _opts(**kwargs):  # type: ignore[no-untyped-def]
    base = dict(decart_api_key="", reference=None, prompt="p")
    return runtime.RunOptions(**{**base, **kwargs})


async def test_every_voice_option_reaches_the_track() -> None:
    notices: list[str] = []
    on_wallet = notices.append
    opts = _opts(
        reference_voice="v-aria",
        voice_name="Aria",
        microphone_device=3,
        voice_output_device=7,
        voice_remove_noise=True,
        on_voice_wallet=on_wallet,
    )
    track = await runtime._maybe_start_voice(opts, notices.append)
    assert isinstance(track, FakeTrack)
    assert track.opts == voice_track.VoiceTrackOptions(
        voice_id="v-aria",
        voice_name="Aria",
        microphone_device=3,
        output_device=7,
        remove_noise=True,
    )
    assert track.started_with == (notices.append, on_wallet)


async def test_no_voice_means_video_only() -> None:
    assert await runtime._maybe_start_voice(_opts(), lambda _m: None) is None
    assert FakeTrack.created == []


async def test_no_virtual_cable_keeps_voice_off_instead_of_spending_minutes() -> None:
    notices: list[str] = []
    opts = _opts(reference_voice="v-aria", microphone_device=1, voice_output_device=None)
    assert await runtime._maybe_start_voice(opts, notices.append) is None
    assert FakeTrack.created == []
    assert "virtual audio cable" in notices[0]


async def test_a_voice_that_fails_to_start_never_raises(monkeypatch) -> None:
    def boom(_opts):  # type: ignore[no-untyped-def]
        raise RuntimeError("no audio")

    monkeypatch.setattr(voice_track, "VoiceTrack", boom)
    notices: list[str] = []
    opts = _opts(reference_voice="v", voice_output_device=1)
    assert await runtime._maybe_start_voice(opts, notices.append) is None
    assert notices == ["Voice off — couldn't start (no audio)"]


def test_default_microphone_is_allowed() -> None:
    """The GUI passes None when no mic was detected: the system default."""
    opts = _opts(reference_voice="v", voice_output_device=4)
    assert opts.microphone_device is None


# ── voice/video sync wiring ───────────────────────────────────────────────


class _Alive:
    finished = False
    running = True


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def ramp_clock(monkeypatch):  # type: ignore[no-untyped-def]
    """Drive the video-hold ramp with a fake clock."""
    from swap_cli import video_delay

    clock = _Clock()
    real = video_delay.HoldRamp
    monkeypatch.setattr(video_delay, "HoldRamp", lambda: real(clock=clock))
    return clock


def _settled(hold, clock):  # type: ignore[no-untyped-def]
    """Read the hold after the ramp has had time to arrive."""
    hold()
    clock.t += 60.0
    return hold()


def _sync_opts(**kwargs):  # type: ignore[no-untyped-def]
    base = dict(reference_voice="v", voice_output_device=3, voice_sync=True,
                voice_sync_delay=5.0, provider="vidu")
    return _opts(**{**base, **kwargs})


async def test_sync_delay_reaches_the_track_only_when_sync_applies() -> None:
    track = await runtime._maybe_start_voice(_sync_opts(), lambda _m: None)
    assert track.opts.sync_delay == 5.0
    off = await runtime._maybe_start_voice(_sync_opts(voice_sync=False), lambda _m: None)
    assert off.opts.sync_delay is None


def test_sync_needs_voice_and_a_cable() -> None:
    assert runtime._sync_delay(_sync_opts()) == 5.0
    assert runtime._sync_delay(_sync_opts(voice_sync_delay=60)) == 10.0  # clamped
    assert runtime._sync_delay(_sync_opts(reference_voice=None)) is None
    assert runtime._sync_delay(_sync_opts(voice_output_device=None)) is None
    assert runtime._sync_delay(_sync_opts(voice_sync=False)) is None


def test_no_sync_means_no_video_delay_hook_at_all() -> None:
    assert runtime._video_delay_for(_sync_opts(voice_sync=False), [None]) is None
    assert runtime._video_delay_for(_opts(), [None]) is None


def test_video_is_held_only_while_the_voice_track_runs(ramp_clock) -> None:  # type: ignore[no-untyped-def]
    box: list = [None]
    hold = runtime._video_delay_for(_sync_opts(), box)
    assert _settled(hold, ramp_clock) == 0.0  # voice hasn't started yet
    box[0] = _Alive()
    box[0].running = False  # track exists, devices not open yet (review #6)
    assert _settled(hold, ramp_clock) == 0.0
    box[0].running = True
    # Vidu shows lips ~1.2 s late already (measured 2026-12-20).
    assert _settled(hold, ramp_clock) == pytest.approx(5.0 - 1.2)
    box[0].running = False  # voice stopped for good: back to live video
    assert _settled(hold, ramp_clock) == 0.0


def test_the_hold_eases_in_rather_than_freezing_the_video(ramp_clock) -> None:  # type: ignore[no-untyped-def]
    box: list = [_Alive()]
    hold = runtime._video_delay_for(_sync_opts(provider="eden"), box)
    assert hold() == 0.0
    ramp_clock.t += 2.0
    assert hold() == pytest.approx(1.0)  # ≤ 1 s of hold per 2 s
    ramp_clock.t += 2.0
    assert hold() == pytest.approx(2.0)


def test_lip_sync_uses_the_measured_engine_delay_once_there_is_one(ramp_clock) -> None:  # type: ignore[no-untyped-def]
    box: list = [_Alive()]
    reading: dict = {"s": None}
    hold = runtime._video_delay_for(_sync_opts(), box, measured=lambda: reading["s"])
    assert _settled(hold, ramp_clock) == pytest.approx(5.0 - 1.2)  # not measured yet: the guess
    reading["s"] = 1.45  # e.g. a slower home connection than our test server
    assert _settled(hold, ramp_clock) == pytest.approx(5.0 - 1.45)


def test_a_broken_meter_falls_back_to_the_guess(ramp_clock) -> None:  # type: ignore[no-untyped-def]
    def boom() -> float:
        raise RuntimeError("meter broke")

    hold = runtime._video_delay_for(_sync_opts(), [_Alive()], measured=boom)
    assert _settled(hold, ramp_clock) == pytest.approx(5.0 - 1.2)


def test_the_delay_is_only_measured_when_lip_sync_is_on() -> None:
    from swap_cli.engine_latency import LatencyMeter

    assert isinstance(runtime._latency_meter_for(_sync_opts()), LatencyMeter)
    assert runtime._latency_meter_for(_sync_opts(voice_sync=False)) is None
    assert runtime._latency_meter_for(_opts()) is None


def test_engine_latency_and_offsets(ramp_clock) -> None:  # type: ignore[no-untyped-def]
    box: list = [_Alive()]
    eden = runtime._video_delay_for(_sync_opts(provider="eden"), box)
    assert _settled(eden, ramp_clock) == pytest.approx(4.5)
    fixed = runtime._video_delay_for(_sync_opts(provider="decart", voice_sync_offset=0.5), box)
    assert _settled(fixed, ramp_clock) == pytest.approx(5.2)
    live = {"offset": -0.3}
    hold = runtime._video_delay_for(
        _sync_opts(provider="decart", voice_sync_offset_live=lambda: live["offset"]), box
    )
    assert _settled(hold, ramp_clock) == pytest.approx(4.4)
    live["offset"] = 9.0  # clamped to +1.5
    assert _settled(hold, ramp_clock) == pytest.approx(6.2)
