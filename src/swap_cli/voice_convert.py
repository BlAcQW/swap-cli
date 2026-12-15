"""Conversion workers for the voice changer.

Each phrase becomes a Job: sent to the server with at most MAX_IN_FLIGHT
requests open at once, its streamed reply pushed chunk by chunk into the job's
queue (ending with END), so the player can start on the first chunk and still
play jobs strictly in the order they were spoken.

Failures follow the server contract: transient codes skip the phrase, codes
that mean voice can't continue stop it, and unknown errors are skipped until
MAX_UNKNOWN_FAILURES arrive in a row. A failed phrase is never played raw —
its job simply ends.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from . import voice_client
from .credits import CreditsError
from .voice_client import Failure
from .voice_wallet import VoiceWallet

MAX_IN_FLIGHT = voice_client.MAX_IN_FLIGHT
MAX_UNKNOWN_FAILURES = 3

END = object()  # end of one job's audio


@dataclass
class Job:
    seq: int
    pcm: bytes
    due: float | None = None  # monotonic time its playback should start (sync mode)
    spoken_at: float | None = None  # monotonic time its first sample was captured
    duration: float = 0.0  # seconds of speech sent
    chunks: asyncio.Queue[Any] = field(default_factory=asyncio.Queue)
    sample_rate: int = 0
    task: asyncio.Task[None] | None = field(default=None, repr=False)


class Converter:
    def __init__(
        self,
        client: Any,
        *,
        voice_id: str,
        remove_noise: bool,
        default_rate: int,
        on_wallet: Callable[[VoiceWallet], None],
        on_skip: Callable[[str], None],
        on_stop: Callable[[str, str], None],
    ) -> None:
        self._client = client
        self._voice_id = voice_id
        self._remove_noise = remove_noise
        self._default_rate = default_rate
        self._on_wallet = on_wallet
        self._on_skip = on_skip
        self._on_stop = on_stop
        self._sem = asyncio.Semaphore(MAX_IN_FLIGHT)
        self._tasks: set[asyncio.Task[None]] = set()
        self._unknown_failures = 0
        self.stopped = False  # set once voice is stopping: no new jobs, no more notices

    async def submit(
        self,
        seq: int,
        pcm: bytes,
        due: float | None,
        *,
        spoken_at: float | None = None,
        duration: float = 0.0,
    ) -> Job | None:
        """Wait for a free slot, then start converting. None if voice stopped
        while waiting."""
        await self._sem.acquire()
        if self.stopped:
            self._sem.release()
            return None
        job = Job(seq, pcm, due, spoken_at, duration)
        job.task = asyncio.create_task(self._run(job))
        self._tasks.add(job.task)
        job.task.add_done_callback(self._tasks.discard)
        return job

    @staticmethod
    def cancel(job: Job) -> None:
        """Give up on a job (too late to be useful): frees its slot at once.
        The server may still charge for it."""
        if job.task is not None and not job.task.done():
            job.task.cancel()

    async def cancel_all(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

    async def _run(self, job: Job) -> None:
        started = time.perf_counter()
        try:
            async with voice_client.convert_phrase(
                self._client,
                self._voice_id,
                job.pcm,
                remove_noise=self._remove_noise,
                default_rate=self._default_rate,
            ) as stream:
                job.sample_rate = stream.sample_rate
                if stream.wallet is not None:
                    self._on_wallet(stream.wallet)
                async for chunk in stream.chunks():
                    job.chunks.put_nowait(chunk)
            self._unknown_failures = 0
            print(
                f"[voice] phrase {job.seq}: {len(job.pcm) // 2} samples, "
                f"{time.perf_counter() - started:.2f}s round trip",
                flush=True,
            )
            if stream.wallet is not None and stream.wallet.seconds <= 0:
                self._on_stop("insufficient_voice_credit", "")
        except CreditsError as err:
            self._failed(err)
        except Exception as err:  # a bug here must not end the call
            self._failed(CreditsError("server_error", str(err)))
        finally:
            job.chunks.put_nowait(END)
            self._sem.release()

    def _failed(self, err: CreditsError) -> None:
        print(f"[voice] phrase failed: {err.code}", flush=True)
        if self.stopped:
            return  # already stopping; one notice is enough
        kind = voice_client.failure_kind(err.code)
        if kind is Failure.UNKNOWN:
            self._unknown_failures += 1
            if self._unknown_failures >= MAX_UNKNOWN_FAILURES:
                kind = Failure.STOP
        if kind is Failure.STOP:
            self._on_stop(err.code, f"Voice off — {err}")
        else:
            self._on_skip(f"Voice: skipped a phrase — {err}")
