"""Playback rules from the review: a stalled phrase can't hold up the ones
after it (#1), late phrases are dropped instead of piling up lag (#5), a phrase
starts only once a little of it is buffered (#4), an empty first chunk keeps
the phrase's start time (#7), and phrase edges are faded (#11)."""

from __future__ import annotations

import asyncio
import sys
import time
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
    feed,
    plateaus,
    room,
    speech,
    wait_for,
)

from swap_cli import config, voice_playback  # noqa: E402
from swap_cli.voice_audio import OutputBuffer  # noqa: E402
from swap_cli.voice_client import VoiceCatalog, VoiceOption  # noqa: E402
from swap_cli.voice_convert import END, Job  # noqa: E402
from swap_cli.voice_playback import Playback, deadlines  # noqa: E402
from swap_cli.voice_track import VoiceTrack, VoiceTrackOptions  # noqa: E402
from swap_cli.voice_wallet import VoiceWallet  # noqa: E402

RATE = 1000  # buffer rate for unit tests: 1 sample = 1 ms


def _pcm(value: int, n: int) -> bytes:
    return np.full(n, value, dtype="<i2").tobytes()


class Rig:
    """A Playback over a real OutputBuffer, fed jobs by the test."""

    def __init__(self, *, sync: bool = False) -> None:
        self.buffer = OutputBuffer(rate=RATE)
        self.jobs: asyncio.Queue[Job | None] = asyncio.Queue()
        self.cancelled: list[int] = []
        self.notices: list[str] = []
        self.playback = Playback(
            self.buffer, self.jobs, sync=sync, notify=self.notices.append,
            cancel=lambda job: self.cancelled.append(job.seq),
        )
        self.task = asyncio.create_task(self.playback.run())

    def job(self, seq: int, *, due: float | None = None, spoken_ago: float = 0.0,
            duration: float = 0.1) -> Job:
        job = Job(seq, b"", due=due, spoken_at=time.monotonic() - spoken_ago,
                  duration=duration, sample_rate=RATE)
        self.jobs.put_nowait(job)
        return job

    def written(self) -> list[int]:
        return self.buffer.read(self.buffer.pending + 2000, now=time.monotonic() + 100).tolist()

    def phrases(self) -> list[int]:
        """The steady value of each phrase written, in order."""
        return plateaus([v for v in self.written() if v], min_run=100)

    async def finish(self) -> None:
        self.jobs.put_nowait(None)
        await asyncio.wait_for(self.task, 5)


@pytest.fixture
def short_waits(monkeypatch):  # type: ignore[no-untyped-def]
    monkeypatch.setattr(voice_playback, "LIVE_MAX_WAIT_S", 0.3)
    monkeypatch.setattr(voice_playback, "LIVE_END_GRACE_S", 0.3)


# ── #1 head-of-line blocking ──────────────────────────────────────────────


async def test_a_stalled_phrase_is_skipped_so_the_next_one_plays(short_waits) -> None:  # type: ignore[no-untyped-def]
    rig = Rig()
    rig.job(1)  # its server reply never comes
    second = rig.job(2, spoken_ago=-1.0)  # spoken a moment after the first
    second.chunks.put_nowait(_pcm(222, 300))
    second.chunks.put_nowait(END)
    started = time.monotonic()
    await wait_for(lambda: rig.buffer.pending > 0, timeout=2)
    assert time.monotonic() - started < 1.0  # not the 45 s read timeout
    assert rig.cancelled == [1]  # its request is cancelled, freeing the slot
    assert rig.playback.late.skipped_total == 1
    assert any("arriving late" in n for n in rig.notices)
    await rig.finish()
    assert rig.phrases() == [222]


async def test_a_phrase_that_stalls_mid_stream_is_cut_and_faded(short_waits) -> None:  # type: ignore[no-untyped-def]
    rig = Rig()
    first = rig.job(1, duration=0.05)
    first.chunks.put_nowait(_pcm(111, 300))  # 300 ms of audio, then nothing
    second = rig.job(2, spoken_ago=-1.0)
    second.chunks.put_nowait(_pcm(222, 300))
    second.chunks.put_nowait(END)
    await wait_for(lambda: rig.cancelled == [1], timeout=3)
    await rig.finish()
    played = rig.written()
    assert plateaus([v for v in played if v], min_run=100) == [111, 222]
    assert played[299] == 0  # the cut phrase's last sample faded to silence


async def test_stale_audio_is_dropped_not_played_late(short_waits) -> None:  # type: ignore[no-untyped-def]
    rig = Rig()
    old = rig.job(1, spoken_ago=5.0)  # spoken long ago; its audio only now here
    old.chunks.put_nowait(_pcm(111, 300))
    old.chunks.put_nowait(END)
    fresh = rig.job(2)
    fresh.chunks.put_nowait(_pcm(222, 300))
    fresh.chunks.put_nowait(END)
    await rig.finish()
    assert rig.phrases() == [222]
    assert rig.cancelled == [1]


def test_deadlines() -> None:
    sync_job = Job(1, b"", due=100.0, spoken_at=95.0, duration=2.0)
    assert deadlines(sync_job, sync=True) == (101.5, 104.5)
    live_job = Job(2, b"", spoken_at=50.0, duration=2.0)
    assert deadlines(live_job, sync=False) == (58.0, 62.5)
    assert deadlines(Job(3, b""), sync=False) == (None, None)


# ── #5 lag can't pile up in sync mode ─────────────────────────────────────


async def test_sync_drops_a_phrase_that_would_start_too_late() -> None:
    rig = Rig(sync=True)
    now = time.monotonic()
    rig.buffer.write(np.full(3000, 7, np.int16))  # 3 s already queued ahead of it
    late = rig.job(1, due=now + 0.5)  # would start ~2.5 s after its slot
    late.chunks.put_nowait(_pcm(111, 300))
    late.chunks.put_nowait(END)
    ok = rig.job(2, due=now + 2.0)  # would start ~1 s late: still played
    ok.chunks.put_nowait(_pcm(222, 300))
    ok.chunks.put_nowait(END)
    await rig.finish()
    assert rig.cancelled == [1]
    assert rig.phrases() == [7, 222]  # in order, never overlapping


async def test_sync_phrase_that_never_arrives_is_skipped(monkeypatch) -> None:
    monkeypatch.setattr(voice_playback, "FIRST_AUDIO_LATE_S", 0.2)
    rig = Rig(sync=True)
    rig.job(1, due=time.monotonic())
    await wait_for(lambda: rig.cancelled == [1], timeout=2)
    await rig.finish()


# ── #4 jitter buffer ──────────────────────────────────────────────────────


async def test_an_unscheduled_phrase_waits_for_a_quarter_second_of_audio() -> None:
    rig = Rig()
    job = rig.job(1)
    job.chunks.put_nowait(_pcm(5, 50))  # 50 ms: too little to start on
    await asyncio.sleep(0.05)
    assert rig.buffer.pending == 0
    job.chunks.put_nowait(_pcm(5, 250))  # now 300 ms buffered
    await wait_for(lambda: rig.buffer.pending == 300)
    job.chunks.put_nowait(END)
    await rig.finish()


async def test_a_short_phrase_starts_when_it_has_fully_arrived() -> None:
    rig = Rig()
    job = rig.job(1)
    job.chunks.put_nowait(_pcm(5, 100))
    await asyncio.sleep(0.05)
    assert rig.buffer.pending == 0
    job.chunks.put_nowait(END)
    await wait_for(lambda: rig.buffer.pending == 100)
    await rig.finish()


async def test_a_phrase_scheduled_ahead_is_written_at_once() -> None:
    rig = Rig(sync=True)
    job = rig.job(1, due=time.monotonic() + 1.0)
    job.chunks.put_nowait(_pcm(5, 50))
    await wait_for(lambda: rig.buffer.pending == 50)
    job.chunks.put_nowait(END)
    await rig.finish()


# ── #7 an empty first chunk keeps the start time ──────────────────────────


async def test_an_empty_first_chunk_does_not_lose_the_schedule() -> None:
    rig = Rig(sync=True)
    due = time.monotonic() + 1.0
    scheduled: list[float | None] = []
    write = rig.buffer.write

    def spy(samples, not_before=None, **kw):  # type: ignore[no-untyped-def]
        scheduled.append(not_before)
        write(samples, not_before, **kw)

    rig.buffer.write = spy  # type: ignore[method-assign]
    job = rig.job(1, due=due)
    job.chunks.put_nowait(b"")  # e.g. a chunk that resampled to nothing
    job.chunks.put_nowait(_pcm(5, 300))
    job.chunks.put_nowait(END)
    await rig.finish()
    assert scheduled[0] == due


# ── #11 fades at phrase edges ─────────────────────────────────────────────


async def test_phrases_fade_in_and_out() -> None:
    rig = Rig()
    job = rig.job(1)
    job.chunks.put_nowait(_pcm(1000, 300))
    job.chunks.put_nowait(END)
    await rig.finish()
    played = rig.written()[:300]
    fade = 8  # 8 ms at 1 kHz
    assert played[0] == 0 and played[fade - 1] < 1000 and played[fade] == 1000
    assert played[-1] == 0 and played[-fade] < 1000 and played[-fade - 1] == 1000


def test_fade_out_spans_chunks_and_skips_what_already_played() -> None:
    buf = OutputBuffer(rate=RATE)
    buf.write(np.full(10, 800, np.int16))
    buf.write(np.full(4, 800, np.int16))
    buf.read(3, now=0.0)  # the first 3 samples already went to the device
    buf.fade_out_tail()
    rest = buf.read(11, now=0.0).tolist()
    assert rest[:3] == [800, 800, 800]
    assert rest[-1] == 0 and rest[3] < 800  # the last 8 samples ramp down
    assert rest[3:] == sorted(rest[3:], reverse=True)


# ── end to end: the stall no longer blocks a real track ───────────────────


@pytest.fixture
def _licence(monkeypatch, tmp_path):  # type: ignore[no-untyped-def]
    monkeypatch.setattr(config, "config_path", lambda: tmp_path / "config.toml")
    config.update(license_key="SWAP-CLI-AAAA", machine_id="m" * 32)


async def test_track_keeps_talking_past_a_stalled_reply(_licence, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    # Test audio is fed faster than real time, so phrases look ~1.4 s old the
    # moment they're cut; give the healthy one a budget that covers that.
    monkeypatch.setattr(voice_playback, "LIVE_MAX_WAIT_S", 2.0)
    never = asyncio.Event()
    server = VoiceServer([Reply(value=111, gate=never), Reply(value=222)])
    audio = FakeAudio()
    client = server.client()
    catalog = VoiceCatalog(voices=(VoiceOption("v1", "Aria"),), wallet=VoiceWallet(600))
    track = VoiceTrack(VoiceTrackOptions(voice_id="v1", output_device=1), catalog=catalog,
                       client=client, audio=audio)
    track.mic_stall_s = track.output_stall_s = 60.0
    statuses: list[str] = []
    track.start(on_status=statuses.append)
    await wait_for(lambda: bool(audio.inputs))
    player = Player(audio.output)
    pumping = asyncio.create_task(player.run())
    try:
        await feed(audio.input, concat(room(1.0), speech(0.8), room(0.7)))
        # The reply never comes: playback gives up on it at its deadline,
        # cancels the request (freeing its slot) and says so.
        await wait_for(lambda: any("arriving late" in m for m in statuses), timeout=5)
        await wait_for(lambda: server.active == 0)
        await feed(audio.input, concat(speech(0.6), room(0.7)))
        await wait_for(lambda: 222 in plateaus(player.nonzero().tolist()), timeout=5)
        assert 111 not in plateaus(player.nonzero().tolist())
        assert not track.finished  # voice carries on
    finally:
        await track.stop()
        pumping.cancel()
        await asyncio.gather(pumping, return_exceptions=True)
        await client.aclose()
