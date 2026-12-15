"""Voice/video sync, voice side: phrases are scheduled to play D seconds after
they were spoken, never early, late ones at once, never overlapping; sync mode
keeps phrases short and contiguous; persistent lateness is reported once."""

from __future__ import annotations

import asyncio
import itertools
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from voice_fakes import (  # noqa: E402
    FakeAudio,
    Player,
    Reply,
    VoiceServer,
    concat,
    room,
    speech,
    wait_for,
)

from swap_cli import config, voice_devices  # noqa: E402
from swap_cli.voice_audio import OutputBuffer  # noqa: E402
from swap_cli.voice_client import VoiceCatalog, VoiceOption  # noqa: E402
from swap_cli.voice_phrases import PhraseSegmenter, SegmenterConfig, sync_config  # noqa: E402
from swap_cli.voice_track import VoiceTrack, VoiceTrackOptions  # noqa: E402
from swap_cli.voice_wallet import VoiceWallet  # noqa: E402

RATE = 1000  # an easy output rate for the scheduler tests: 1 sample = 1 ms


class Clock:
    def __init__(self, t: float = 50.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def _buffer(clock: Clock) -> tuple[OutputBuffer, list[float]]:
    starts: list[float] = []
    buf = OutputBuffer(rate=RATE, clock=clock)
    buf.on_start = starts.append
    return buf, starts


# ── the scheduler (OutputBuffer with not_before) ──────────────────────────


def test_scheduled_audio_is_silent_until_due_then_starts_on_the_sample() -> None:
    clock = Clock(50.0)
    buf, starts = _buffer(clock)
    buf.write(np.full(100, 7, np.int16), not_before=50.250)
    assert not buf.read(200).any()  # 50.000 to 50.200: before its slot
    clock.t = 50.200
    block = buf.read(100)  # 50.200 to 50.300: starts 50 ms in
    assert not block[:50].any() and (block[50:] == 7).all()
    assert starts == [pytest.approx(0.0, abs=0.002)]


def test_late_audio_plays_immediately_and_is_reported_late() -> None:
    clock = Clock(51.0)
    buf, starts = _buffer(clock)
    buf.write(np.full(10, 3, np.int16), not_before=50.5)
    assert (buf.read(10) == 3).all()  # never dropped for being late
    assert starts == [pytest.approx(0.5)]


def test_phrases_never_overlap() -> None:
    """The next phrase's slot falls while the previous one is still playing:
    it starts right after, not on top."""
    clock = Clock(50.0)
    buf, starts = _buffer(clock)
    buf.write(np.full(300, 1, np.int16), not_before=50.0)
    buf.write(np.full(100, 2, np.int16), not_before=50.1)
    out = buf.read(400)
    assert out.tolist() == [1] * 300 + [2] * 100
    assert starts[1] == pytest.approx(0.2)  # 200 ms after its slot


def test_follow_on_chunks_of_a_phrase_are_not_rescheduled() -> None:
    clock = Clock(50.0)
    buf, starts = _buffer(clock)
    buf.write(np.full(50, 1, np.int16), not_before=50.1)
    buf.write(np.full(50, 2, np.int16))  # second chunk of the same phrase
    out = buf.read(300)
    assert out[:100].tolist() == [0] * 100
    assert out[100:200].tolist() == [1] * 50 + [2] * 50
    assert len(starts) == 1


def test_output_latency_is_taken_into_account() -> None:
    clock = Clock(50.0)
    buf, _ = _buffer(clock)
    buf.latency = 0.040
    buf.write(np.full(10, 9, np.int16), not_before=50.1)
    out = buf.read(100)  # this block leaves the speaker at 50.040 to 50.140
    assert out.tolist().index(9) == 60


def test_finish_time_includes_waiting_for_slots() -> None:
    clock = Clock(50.0)
    buf, _ = _buffer(clock)
    buf.write(np.full(100, 1, np.int16), not_before=52.0)
    buf.write(np.full(100, 1, np.int16))
    assert buf.finish_time() == pytest.approx(52.2)
    assert OutputBuffer(rate=RATE, clock=clock).finish_time() == 50.0


def test_unscheduled_audio_still_plays_at_once() -> None:
    buf, starts = _buffer(Clock())
    buf.write(np.full(5, 4, np.int16))
    assert buf.read(5).tolist() == [4] * 5 and starts == []


# ── sync-mode segmentation ────────────────────────────────────────────────


def test_sync_config_caps_phrases_at_two_and_a_half_seconds() -> None:
    config_ = sync_config(SegmenterConfig(max_phrase_s=15.0, min_phrase_s=0.3))
    assert config_.max_phrase_s == 2.5 and config_.soft_max_s == 1.5
    assert config_.cut_search_s == 0.8 and config_.min_phrase_s == 0.3
    assert sync_config(SegmenterConfig(max_phrase_s=2.0)).max_phrase_s == 2.0


def _phrases(audio: np.ndarray, cfg: SegmenterConfig) -> list:  # type: ignore[type-arg]
    seg = PhraseSegmenter(cfg)
    return [p for i in range(0, len(audio), 320) for p in seg.push(audio[i : i + 320])]


def test_sync_phrases_are_short_contiguous_and_lose_nothing() -> None:
    cfg = sync_config(SegmenterConfig())
    # A 7 s monologue: words with the short gaps real speech has (a pure
    # unbroken tone is learned as background noise, like a fan).
    words = [part for _ in range(14) for part in (speech(0.45), room(0.05))]
    audio = concat(room(1.0), *words, room(1.0))
    phrases = _phrases(audio, cfg)
    assert len(phrases) >= 3
    assert all(p.duration <= 2.4 + 1e-9 for p in phrases)
    for prev, nxt in itertools.pairwise(phrases):
        # The next phrase starts exactly where the previous ended: no pre-roll
        # overlap (nothing played twice) and no gap (nothing lost).
        assert nxt.start_sample == prev.start_sample + len(prev.samples)
    sent = sum(int((np.abs(p.samples) > 1000).sum()) for p in phrases)
    assert sent >= 0.99 * int((np.abs(audio) > 1000).sum())


def test_after_one_and_a_half_seconds_a_short_pause_ends_the_phrase() -> None:
    cfg = sync_config(SegmenterConfig())
    # 1.7 s of speech, a 60 ms breath (too short to end a phrase normally),
    # then more speech.
    audio = concat(room(1.0), speech(1.7), room(0.06), speech(1.0), room(1.0))
    first = _phrases(audio, cfg)[0]
    loud = np.abs(first.samples) > 1000
    assert 1.6 <= first.duration <= 2.0  # cut in the breath, not at the 2.4 s cap
    assert not loud[-1]


def test_a_pause_before_one_and_a_half_seconds_does_not_cut() -> None:
    cfg = sync_config(SegmenterConfig())
    audio = concat(room(1.0), speech(0.8), room(0.06), speech(0.4), room(1.0))
    assert len(_phrases(audio, cfg)) == 1


def test_phrase_start_sample_counts_from_the_first_audio_pushed() -> None:
    audio = concat(room(1.0), speech(0.8), room(1.0))
    seg = PhraseSegmenter()
    phrase = next(p for i in range(0, len(audio), 500) for p in seg.push(audio[i : i + 500]))
    assert phrase.start_sample / 16_000 == pytest.approx(0.8, abs=0.03)  # 0.2 s pre-roll
    assert seg.samples_seen <= len(audio)


# ── the track in sync mode ────────────────────────────────────────────────


CATALOG = VoiceCatalog(voices=(VoiceOption("v1", "Aria"),), wallet=VoiceWallet(600))


@pytest.fixture(autouse=True)
def _licence(monkeypatch, tmp_path):  # type: ignore[no-untyped-def]
    monkeypatch.setattr(config, "config_path", lambda: tmp_path / "config.toml")
    config.update(license_key="SWAP-CLI-AAAA", machine_id="m" * 32)


async def test_each_phrase_is_scheduled_its_delay_after_it_was_spoken(monkeypatch) -> None:
    """The mic clock runs in real time (20 ms per block); the phrase must be
    scheduled for (time its first sample was captured) + D."""
    import time as real_time

    base = real_time.monotonic()
    ticks = {"n": 0}

    def mic_clock() -> float:
        ticks["n"] += 1
        return base + ticks["n"] * 0.02  # each block = 20 ms of capture

    monkeypatch.setattr(voice_devices, "time", types.SimpleNamespace(monotonic=mic_clock))
    audio_dev = FakeAudio()
    server = VoiceServer([Reply(value=5)])
    client = server.client()
    track = VoiceTrack(
        VoiceTrackOptions(voice_id="v1", output_device=1, sync_delay=0.3),
        catalog=CATALOG, client=client, audio=audio_dev,
    )
    statuses: list[str] = []
    scheduled: list[float | None] = []
    write = track._buffer.write
    def spy(samples, not_before=None, **kw):  # type: ignore[no-untyped-def]
        scheduled.append(not_before)
        write(samples, not_before, **kw)

    track._buffer.write = spy  # type: ignore[method-assign]
    track.mic_stall_s = track.output_stall_s = 60.0
    track.start(on_status=statuses.append)
    while not audio_dev.inputs:
        await asyncio.sleep(0.005)
    player = Player(audio_dev.output)
    playing = asyncio.create_task(player.run())
    try:
        audio = concat(room(1.0), speech(0.8), room(0.7))
        for i in range(0, len(audio), 320):
            audio_dev.input.callback(audio[i : i + 320].tobytes(), 320, None, None)
            await asyncio.sleep(0)
        await wait_for(lambda: len(player.nonzero()) >= 2000)
        first = scheduled[0]
        assert first is not None and all(s is None for s in scheduled[1:])
        spoken = first - 0.3
        # Phrase starts ~0.8 s into the audio (1.0 s room minus 0.2 s pre-roll).
        assert spoken - base == pytest.approx(0.8, abs=0.05)
        assert any("in sync with video (0.3 s)" in m for m in statuses)
    finally:
        await track.stop()
        playing.cancel()
        await asyncio.gather(playing, return_exceptions=True)
        await client.aclose()


async def test_without_sync_nothing_is_scheduled() -> None:
    track = VoiceTrack(VoiceTrackOptions(voice_id="v1", sync_delay=0), catalog=CATALOG,
                       audio=FakeAudio())
    assert track.sync_delay is None
    await track.stop()


def _monitor(sync: bool = True):  # type: ignore[no-untyped-def]
    from swap_cli.voice_playback import LateMonitor

    clock = Clock(0.0)
    notices: list[str] = []
    return LateMonitor(notices.append, sync=sync, clock=clock), notices, clock


def test_late_starts_are_reported_and_repeated_but_rate_limited() -> None:
    monitor, notices, clock = _monitor()
    for _ in range(4):
        monitor.started(0.5)
    assert notices == []  # too few phrases to judge yet
    monitor.started(0.5)
    assert len(notices) == 1 and "Increase the sync delay" in notices[0]
    for _ in range(20):
        clock.t += 1.0
        monitor.started(0.5)
    assert len(notices) == 1  # not more often than every 30 s…
    clock.t += 30.0
    monitor.started(0.5)
    assert len(notices) == 2  # …but again while it keeps happening


def test_occasional_late_phrases_are_tolerated() -> None:
    monitor, notices, clock = _monitor()
    for lateness in [0.4] + [0.0] * 9 + [0.1] * 10 + [0.4, 0.0, 0.0, 0.0, 0.0]:
        clock.t += 40.0
        monitor.started(lateness)  # at most 20% late in every window of 10
    assert notices == []


def test_skipped_phrases_are_counted_in_the_notice() -> None:
    monitor, notices, clock = _monitor(sync=False)
    monitor.skipped()
    assert notices == ["Voice is arriving late — skipped 1 late phrase(s) — slow "
                       "connection or busy voice service"]
    monitor.skipped()
    monitor.skipped()
    clock.t += 31.0
    monitor.skipped()
    assert "skipped 3 late phrase(s)" in notices[-1]
    assert monitor.skipped_total == 4
