"""The live voice changer: microphone → phrases → our server → virtual cable.

    mic (16 kHz mono) ─► PhraseSegmenter ─► waiting phrases (≤2)
        ─► conversions (≤2 in flight, each streamed back)
        ─► playback strictly in phrase order ─► OutputBuffer ─► output device

Rules that shape it:

* The caller's real voice is never played: the output only carries converted
  audio and is silent otherwise. A failed phrase is dropped with a notice.
* Voice problems never end the video session: this runs as its own task, every
  failure is caught here and surfaced through the status callback.
* A phrase that can't be sent promptly is skipped, not queued forever.
* Sync mode (alongside video): each phrase starts exactly `sync_delay` seconds
  after it was spoken and the call's video is held back as much (video_delay.py),
  so lips and voice line up. Phrases are kept short; a late one plays at once.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import voice_client
from .credits import CreditsError
from .license import explain
from .voice_audio import LinearResampler, OutputBuffer, load_sounddevice
from .voice_client import VoiceCatalog
from .voice_convert import END, Converter, Job
from .voice_devices import VoiceDevices
from .voice_phrases import Phrase, PhraseSegmenter, SegmenterConfig, sync_config
from .voice_wallet import VoiceWallet

MAX_WAITING_PHRASES = 2
MIC_QUEUE_BLOCKS = 500  # plenty of mic audio if the loop ever stalls
DRAIN_GRACE_S = 1.0
DRAIN_POLL_S = 0.05
# Sync mode: a phrase starting more than this after its slot counts as late;
# if over 20% of the last 10 (at least 5) were late, say so once.
LATE_TOLERANCE_S = 0.15
LATE_WINDOW = 10
LATE_MIN_SAMPLES = 5
LATE_SHARE = 0.2


def _ignore(*_args: Any) -> None:
    return None


@dataclass(frozen=True)
class VoiceTrackOptions:
    voice_id: str  # a voice assigned to this licence (from /voice/list)
    voice_name: str = ""
    microphone_device: int | None = None  # None = the system's default mic
    output_device: int | None = None  # None = the system's default speakers
    remove_noise: bool = False
    # Test mode: stop after this many phrases have been converted and played.
    # None = live, until stop().
    max_phrases: int | None = None
    # Sync with video: play each phrase this many seconds after it was spoken
    # (the video is held back by the same amount). None = play as soon as ready.
    sync_delay: float | None = None


class VoiceTrack:
    """Lifecycle: VoiceTrack(opts) → start() → … → stop() (or wait() in test mode)."""

    def __init__(
        self,
        opts: VoiceTrackOptions,
        *,
        catalog: VoiceCatalog | None = None,
        client: Any = None,
        audio: Any = None,
    ) -> None:
        self.opts = opts
        self._catalog = catalog
        self._client = client
        self._owns_client = client is None
        self._audio = audio  # the sounddevice module (or a test double)
        self._on_status: Callable[[str], None] = _ignore
        self._on_wallet: Callable[[VoiceWallet], None] = _ignore
        self._task: asyncio.Task[None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._done = asyncio.Event()
        self._wallet: VoiceWallet | None = catalog.wallet if catalog else None
        self._name = opts.voice_name or opts.voice_id
        self.stop_code: str | None = None
        self._halted = False
        self._draining = False
        self._cleaned = False
        self._queued = 0
        self._converter: Converter | None = None
        # Mic blocks with the monotonic time their last sample was captured.
        self._mic_q: asyncio.Queue[tuple[np.ndarray, float] | None] = asyncio.Queue(
            maxsize=MIC_QUEUE_BLOCKS
        )
        self._phrase_q: asyncio.Queue[tuple[Phrase, float | None] | None] = asyncio.Queue()
        self._starts: deque[bool] = deque(maxlen=LATE_WINDOW)
        self._late_warned = False
        self._jobs_q: asyncio.Queue[Job | None] = asyncio.Queue()
        self._buffer = OutputBuffer()
        self._devices: VoiceDevices | None = None

    # ── public ────────────────────────────────────────────────────────

    @property
    def wallet(self) -> VoiceWallet | None:
        return self._wallet

    @property
    def finished(self) -> bool:
        return self._done.is_set()

    @property
    def is_test(self) -> bool:
        return self.opts.max_phrases is not None

    @property
    def sync_delay(self) -> float | None:
        delay = self.opts.sync_delay
        return delay if delay is not None and delay > 0 else None

    def start(
        self,
        on_status: Callable[[str], None] | None = None,
        on_wallet: Callable[[VoiceWallet], None] | None = None,
    ) -> None:
        if on_status is not None:
            self._on_status = on_status
        if on_wallet is not None:
            self._on_wallet = on_wallet
        self._loop = asyncio.get_running_loop()
        self._task = asyncio.create_task(self._run(), name="voice-track")

    async def wait(self) -> None:
        await self._done.wait()

    async def stop(self) -> None:
        task = self._task
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        await self._cleanup()
        self._done.set()

    # ── run ───────────────────────────────────────────────────────────

    async def _run(self) -> None:
        try:
            catalog = await self._prepare()
            if catalog is not None:
                await self._pipeline(catalog)
        except asyncio.CancelledError:
            raise
        except Exception as err:  # voice must never take anything else down
            print(f"[voice] stopped: {err}", flush=True)
            self._halt("audio_error", f"Voice stopped — {err}")
        finally:
            await self._cleanup()
            self._done.set()

    async def _prepare(self) -> VoiceCatalog | None:
        """Check the voice and the minutes before touching any device."""
        if self._client is None:
            self._client = voice_client.make_client()
        catalog = self._catalog
        if catalog is None:
            try:
                catalog = await voice_client.list_voices(self._client)
            except CreditsError as err:
                self._halt(err.code, f"Voice off — {err}")
                return None
        self._set_wallet(catalog.wallet)
        voice = catalog.find(self.opts.voice_id)
        if voice is None:
            self._halt("voice_not_assigned" if catalog.voices else "no_voices_assigned")
            return None
        if not catalog.wallet.usable():
            expired = catalog.wallet.is_expired()
            self._halt("voice_credit_expired" if expired else "insufficient_voice_credit")
            return None
        self._name = self.opts.voice_name or voice.name
        return catalog

    async def _pipeline(self, catalog: VoiceCatalog) -> None:
        if self.sync_delay is not None:
            self._buffer.on_start = self._phrase_started
        self._devices = VoiceDevices(
            self._audio or load_sounddevice(),
            microphone=self.opts.microphone_device,
            output=self.opts.output_device,
            buffer=self._buffer,
        )
        assert self._loop is not None
        self._devices.open(
            input_rate=catalog.input_sample_rate,
            output_rate=catalog.output_sample_rate,
            loop=self._loop,
            on_block=self._on_mic_block,
        )
        seg_config = SegmenterConfig(
            sample_rate=catalog.input_sample_rate,
            min_phrase_s=catalog.min_phrase_seconds,
            max_phrase_s=catalog.max_phrase_seconds,
        )
        if self.sync_delay is not None:
            seg_config = sync_config(seg_config)
        segmenter = PhraseSegmenter(seg_config)
        self._devices.start()
        if self.is_test:
            self._notify("Voice test: say a sentence, then pause (uses voice minutes)…")
        elif self.sync_delay is not None:
            self._notify(f"Voice on · {self._name} · in sync with video ({self.sync_delay:g} s)")
        else:
            self._notify(f"Voice on · {self._name}")
        workers = [
            asyncio.create_task(self._capture_loop(segmenter)),
            asyncio.create_task(self._dispatch_loop(catalog)),
        ]
        try:
            await self._playback_loop()
            await self._wait_for_output_drain()
        finally:
            for worker in workers:
                worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)

    def _on_mic_block(self, samples: np.ndarray, captured: float) -> None:
        """Event loop: a mono block at the input rate, captured until `captured`."""
        if self._draining:
            return
        if self._mic_q.full():  # the loop fell behind: lose the oldest audio
            self._mic_q.get_nowait()
        self._mic_q.put_nowait((samples, captured))

    # ── capture → dispatch → playback ─────────────────────────────────

    async def _capture_loop(self, segmenter: PhraseSegmenter) -> None:
        rate = segmenter.config.sample_rate
        try:
            while not self._draining:
                item = await self._mic_q.get()
                if item is None:
                    break
                block, captured = item
                for phrase in segmenter.push(block):
                    # The newest block ended at `captured`; count back to the
                    # phrase's first sample (pre-roll included).
                    behind = (segmenter.samples_seen - phrase.start_sample) / rate
                    self._queue_phrase(phrase, captured - behind)
                    if self._draining:
                        break
        finally:
            self._phrase_q.put_nowait(None)

    def _queue_phrase(self, phrase: Phrase, spoken_at: float | None = None) -> None:
        if self._draining:
            return
        while self._phrase_q.qsize() >= MAX_WAITING_PHRASES:
            self._phrase_q.get_nowait()
            self._notify("Voice: falling behind — skipped a phrase")
        self._phrase_q.put_nowait((phrase, spoken_at))
        self._queued += 1
        if self.opts.max_phrases is not None and self._queued >= self.opts.max_phrases:
            self._begin_drain(discard=False)

    async def _dispatch_loop(self, catalog: VoiceCatalog) -> None:
        self._converter = Converter(
            self._client,
            voice_id=self.opts.voice_id,
            remove_noise=self.opts.remove_noise,
            default_rate=catalog.output_sample_rate,
            on_wallet=self._set_wallet,
            on_skip=self._notify,
            on_stop=lambda code, message: self._halt(code, message or None),
        )
        seq = 0
        try:
            while (item := await self._phrase_q.get()) is not None:
                phrase, spoken_at = item
                due = None
                if self.sync_delay is not None and spoken_at is not None:
                    due = spoken_at + self.sync_delay
                job = await self._converter.submit(seq + 1, phrase.to_bytes(), due)
                if job is None:
                    continue  # voice stopped while this phrase waited
                seq += 1
                self._jobs_q.put_nowait(job)
                if self.is_test:
                    self._notify("Voice test: converting…")
        finally:
            self._jobs_q.put_nowait(None)

    async def _playback_loop(self) -> None:
        while True:
            job = await self._jobs_q.get()
            if job is None:
                return
            resampler: LinearResampler | None = None
            first = True
            while (item := await job.chunks.get()) is not END:
                samples = np.frombuffer(item, dtype="<i2")
                rate = job.sample_rate or self._buffer.rate
                if rate != self._buffer.rate:
                    resampler = resampler or LinearResampler(rate, self._buffer.rate)
                    samples = resampler.process(samples)
                # Only the phrase's first audio is scheduled; the rest follows on.
                self._buffer.write(samples, job.due if first else None)
                if first and self.is_test:
                    self._notify("Voice test: playing it back…")
                first = False

    async def _wait_for_output_drain(self) -> None:
        if self._devices is None:
            return
        deadline = self._buffer.finish_time() + DRAIN_GRACE_S  # includes scheduled starts
        while self._buffer.pending > 0 and time.monotonic() < deadline:
            await asyncio.sleep(DRAIN_POLL_S)
        await asyncio.sleep(0.2)  # let the device play its last block

    def _phrase_started(self, lateness: float) -> None:
        """Audio thread: a scheduled phrase began playing `lateness` s late."""
        loop = self._loop
        if loop is not None:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._record_start, lateness)

    def _record_start(self, lateness: float) -> None:
        self._starts.append(lateness > LATE_TOLERANCE_S)
        if self._late_warned or len(self._starts) < LATE_MIN_SAMPLES:
            return
        if sum(self._starts) / len(self._starts) > LATE_SHARE:
            self._late_warned = True
            self._notify(
                "Voice is arriving late for the video — increase the sync delay "
                "(e.g. `swap gui --voice-sync-delay 7`)"
            )

    # ── state ─────────────────────────────────────────────────────────

    def _set_wallet(self, wallet: VoiceWallet) -> None:
        self._wallet = wallet
        with contextlib.suppress(Exception):
            self._on_wallet(wallet)

    def _notify(self, message: str) -> None:
        with contextlib.suppress(Exception):
            self._on_status(message)

    def _halt(self, code: str, message: str | None = None) -> None:
        """Stop for good: no new phrases; what's already converting may still
        finish and play. One notice, the first reason wins."""
        if self._halted:
            return
        self._halted = True
        if self._converter is not None:
            self._converter.stopped = True
        self.stop_code = code
        self._notify(message or f"Voice off — {explain(code)}")
        self._begin_drain(discard=True)

    def _begin_drain(self, *, discard: bool) -> None:
        if discard:
            while not self._phrase_q.empty():
                if self._phrase_q.get_nowait() is None:
                    self._phrase_q.put_nowait(None)
                    break
        if self._draining:
            return
        self._draining = True
        if self._devices is not None:
            self._devices.close_input()
        if self._mic_q.full():
            self._mic_q.get_nowait()
        self._mic_q.put_nowait(None)

    async def _cleanup(self) -> None:
        if self._cleaned:
            return
        self._cleaned = True
        self._draining = True
        if self._converter is not None:
            await self._converter.cancel_all()
        if self._devices is not None:
            self._devices.close()
        self._buffer.clear()
        if self._owns_client and self._client is not None:
            with contextlib.suppress(Exception):
                await self._client.aclose()
        self._client = None
