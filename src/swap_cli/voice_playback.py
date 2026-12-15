"""Playing converted phrases: in the order they were spoken, on time, never stale.

Jobs come in spoken order, each filling its chunk queue as the server streams.
Playback takes them one at a time, but never waits forever on one:

* every job has deadlines — for its first audio, and for all of it. A job that
  misses one is abandoned (its request cancelled, so later phrases proceed)
  and counted as late. The server may still charge for it.
* sync mode: a phrase that would start more than FIRST_AUDIO_LATE_S after its
  slot is dropped, so lag can't pile up behind the fixed video delay.
* a phrase that isn't scheduled ahead starts only once JITTER_S of it is
  buffered (or it has fully arrived), so it doesn't underrun mid-word.
* phrase edges are faded in and out (no clicks).

Lateness is reported through a rate-limited notice that repeats while voice
keeps arriving late.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections import deque
from collections.abc import Callable
from typing import Any

import numpy as np

from .voice_audio import LinearResampler, OutputBuffer
from .voice_convert import END, Job

FIRST_AUDIO_LATE_S = 1.5  # sync: drop a phrase that would start this late
SYNC_END_GRACE_S = 2.5  # sync: all of a phrase by due + its length + this
LIVE_MAX_WAIT_S = 6.0  # no sync: first audio within this after the phrase ended
LIVE_END_GRACE_S = 2.5
JITTER_S = 0.25
LATE_TOLERANCE_S = 0.15
LATE_WINDOW = 10
LATE_MIN_SAMPLES = 5
LATE_SHARE = 0.2
NOTICE_INTERVAL_S = 30.0

_TIMEOUT = object()


def deadlines(job: Job, sync: bool) -> tuple[float | None, float | None]:
    """(first audio by, all audio by) in monotonic time; None = no limit."""
    if sync and job.due is not None:
        return job.due + FIRST_AUDIO_LATE_S, job.due + job.duration + SYNC_END_GRACE_S
    if job.spoken_at is None:
        return None, None
    first = job.spoken_at + job.duration + LIVE_MAX_WAIT_S
    return first, first + job.duration + LIVE_END_GRACE_S


class LateMonitor:
    """Counts late and skipped phrases; tells the user at most every
    NOTICE_INTERVAL_S while it keeps happening."""

    def __init__(self, notify: Callable[[str], None], *, sync: bool,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._notify = notify
        self._sync = sync
        self._clock = clock
        self._recent: deque[bool] = deque(maxlen=LATE_WINDOW)
        self._skipped = 0
        self.skipped_total = 0
        self._last_notice: float | None = None

    def started(self, lateness: float) -> None:
        self._recent.append(lateness > LATE_TOLERANCE_S)
        self._maybe_notice()

    def skipped(self) -> None:
        self._skipped += 1
        self.skipped_total += 1
        self._recent.append(True)
        self._maybe_notice()

    def _maybe_notice(self) -> None:
        now = self._clock()
        if self._last_notice is not None and now - self._last_notice < NOTICE_INTERVAL_S:
            return
        enough = len(self._recent) >= LATE_MIN_SAMPLES
        often = enough and sum(self._recent) / len(self._recent) > LATE_SHARE
        if not (self._skipped or often):
            return
        skipped = f" — skipped {self._skipped} late phrase(s)" if self._skipped else ""
        if self._sync:
            message = (f"Voice is arriving late for the video{skipped}. Increase the sync "
                       "delay (e.g. `swap gui --voice-sync-delay 7`)")
        else:
            message = (f"Voice is arriving late{skipped} — slow connection or busy "
                       "voice service")
        self._last_notice = now
        self._skipped = 0
        self._notify(message)


class Playback:
    def __init__(
        self,
        buffer: OutputBuffer,
        jobs: asyncio.Queue[Job | None],
        *,
        sync: bool,
        notify: Callable[[str], None],
        cancel: Callable[[Job], None],
        test_mode: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._buffer = buffer
        self._jobs = jobs
        self._sync = sync
        self._notify = notify
        self._cancel = cancel
        self._test_mode = test_mode
        self._clock = clock
        self.late = LateMonitor(notify, sync=sync, clock=clock)

    def on_start_from_audio_thread(
        self, loop: asyncio.AbstractEventLoop
    ) -> Callable[[float], None]:
        """The OutputBuffer hook: a scheduled phrase started `lateness` s late."""
        def _hook(lateness: float) -> None:
            with contextlib.suppress(RuntimeError):  # loop already closed
                loop.call_soon_threadsafe(self.late.started, lateness)
        return _hook

    async def run(self) -> None:
        while (job := await self._jobs.get()) is not None:
            await self._play(job)

    async def _next(self, job: Job, deadline: float | None) -> Any:
        if not job.chunks.empty():
            return job.chunks.get_nowait()  # already here: no reason to refuse it
        if deadline is None:
            return await job.chunks.get()
        remaining = deadline - self._clock()
        if remaining <= 0:
            return _TIMEOUT
        try:
            return await asyncio.wait_for(job.chunks.get(), remaining)
        except TimeoutError:
            return _TIMEOUT

    def _too_late(self, job: Job, first_by: float | None) -> bool:
        now = self._clock()
        if self._sync and job.due is not None:
            starts = max(now + self._buffer.latency, self._buffer.finish_time(now))
            return starts - job.due > FIRST_AUDIO_LATE_S
        return first_by is not None and now > first_by

    def _abandon(self, job: Job, started: bool) -> None:
        self._cancel(job)
        if started:
            self._buffer.fade_out_tail()
        self.late.skipped()
        print(f"[voice] phrase {job.seq} skipped: too late", flush=True)

    async def _play(self, job: Job) -> None:
        first_by, all_by = deadlines(job, self._sync)
        resampler: LinearResampler | None = None
        held: list[np.ndarray] = []
        started = False
        while True:
            item = await self._next(job, all_by if started else first_by)
            if item is _TIMEOUT:
                self._abandon(job, started)
                return
            if item is END:
                break
            samples = np.frombuffer(item, dtype="<i2")
            rate = job.sample_rate or self._buffer.rate
            if rate != self._buffer.rate:
                resampler = resampler or LinearResampler(rate, self._buffer.rate)
                samples = resampler.process(samples)
            if samples.size == 0:
                continue  # nothing to play yet — keep the phrase's start time
            if started:
                self._buffer.write(samples)
                continue
            if not held and self._too_late(job, first_by):
                self._abandon(job, started=False)
                return
            held.append(samples)
            if self._ready(job, held):
                self._start(job, held)
                held, started = [], True
        if held:  # the whole phrase arrived before the jitter buffer filled
            self._start(job, held)
            started = True
        if started:
            self._buffer.fade_out_tail()

    def _ready(self, job: Job, held: list[np.ndarray]) -> bool:
        if job.due is not None and job.due - self._clock() > JITTER_S:
            return True  # scheduled ahead: the rest arrives while it waits
        return sum(h.size for h in held) >= JITTER_S * self._buffer.rate

    def _start(self, job: Job, held: list[np.ndarray]) -> None:
        self._buffer.write(np.concatenate(held), job.due, fade_in=True)
        if self._test_mode:
            self._notify("Voice test: playing it back…")
