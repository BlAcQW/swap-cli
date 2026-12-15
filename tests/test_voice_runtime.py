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


def test_video_is_held_only_while_the_voice_track_runs() -> None:
    box: list = [None]
    hold = runtime._video_delay_for(_sync_opts(), box)
    assert hold() == 0.0  # voice hasn't started yet
    box[0] = _Alive()
    assert hold() == pytest.approx(5.0 - 0.8)  # Vidu shows lips ~0.8 s late already
    box[0].finished = True
    assert hold() == 0.0  # voice stopped for good: back to live video


def test_engine_latency_and_offsets() -> None:
    box: list = [_Alive()]
    assert runtime._video_delay_for(_sync_opts(provider="eden"), box)() == pytest.approx(4.5)
    fixed = runtime._video_delay_for(_sync_opts(provider="decart", voice_sync_offset=0.5), box)
    assert fixed() == pytest.approx(5.2)
    live = {"offset": -0.3}
    hold = runtime._video_delay_for(
        _sync_opts(provider="decart", voice_sync_offset_live=lambda: live["offset"]), box
    )
    assert hold() == pytest.approx(4.4)
    live["offset"] = 9.0  # clamped to +1.5
    assert hold() == pytest.approx(6.2)
