"""The live voice changer: microphone → phrases → our server → virtual cable.

    mic (16 kHz mono) ─► PhraseSegmenter ─► waiting phrases (≤2)
        ─► conversions (≤2 in flight, each streamed back)
        ─► playback strictly in phrase order ─► OutputBuffer ─► output device

* The caller's real voice is never played: the output carries only converted
  audio, silence otherwise. A failed or too-late phrase is dropped with a notice.
* Voice problems never end the video session: this runs as its own task and
  reports every failure through the status callback; a dead device stops voice.
* Sync mode: each phrase starts `sync_delay` s after it was spoken while the
  call's video is held back as much (video_delay.py), so lips and voice match.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import voice_client
from .credits import CreditsError
from .license import explain
from .voice_audio import OutputBuffer, load_sounddevice
from .voice_client import VoiceCatalog
from .voice_convert import Converter, Job
from .voice_devices import VoiceDevices
from .voice_phrases import Phrase, PhraseSegmenter, SegmenterConfig, sync_config
from .voice_playback import Playback
from .voice_wallet import VoiceWallet

MAX_WAITING_PHRASES = 2
MIC_QUEUE_BLOCKS = 500  # plenty of mic audio if the loop ever stalls
DRAIN_GRACE_S = 1.0
DRAIN_POLL_S = 0.05
MIC_STALL_S = 2.0  # no microphone audio for this long = the mic is gone
OUTPUT_STALL_S = 1.0  # output device not asking for audio for this long = gone
MAX_FILL_S = 10.0  # most silence inserted for lost microphone audio in one go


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
        # Mic blocks: (samples, monotonic time the last one was captured,
        # samples lost just before it — replaced by silence to keep time true).
        self._mic_q: asyncio.Queue[tuple[np.ndarray, float, int] | None] = asyncio.Queue(
            maxsize=MIC_QUEUE_BLOCKS
        )
        self._phrase_q: asyncio.Queue[tuple[Phrase, float | None] | None] = asyncio.Queue()
        self._jobs_q: asyncio.Queue[Job | None] = asyncio.Queue()
        self._buffer = OutputBuffer()
        self._devices: VoiceDevices | None = None
        self._playback: Playback | None = None
        self._running = False
        self._in_rate = 16_000
        self._lost = 0
        self._last_captured: float | None = None
        self.mic_stall_s = MIC_STALL_S
        self.output_stall_s = OUTPUT_STALL_S

    # ── public ────────────────────────────────────────────────────────

    @property
    def wallet(self) -> VoiceWallet | None:
        return self._wallet

    @property
    def finished(self) -> bool:
        return self._done.is_set()

    @property
    def running(self) -> bool:
        """Devices open and converting — what the video delay waits for."""
        return self._running and not self._halted and not self._done.is_set()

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
        assert self._loop is not None
        self._playback = Playback(
            self._buffer, self._jobs_q, sync=self.sync_delay is not None,
            notify=self._notify, cancel=Converter.cancel, test_mode=self.is_test,
        )
        if self.sync_delay is not None:
            self._buffer.on_start = self._playback.on_start_from_audio_thread(self._loop)
        self._in_rate = catalog.input_sample_rate
        self._devices = VoiceDevices(
            self._audio or load_sounddevice(),
            microphone=self.opts.microphone_device,
            output=self.opts.output_device,
            buffer=self._buffer,
        )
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
        self._running = True
        if self.is_test:
            self._notify("Voice test: say a sentence, then pause (uses voice minutes)…")
        elif self.sync_delay is not None:
            self._notify(f"Voice on · {self._name} · in sync with video ({self.sync_delay:g} s)")
        else:
            self._notify(f"Voice on · {self._name}")
        workers = [
            asyncio.create_task(self._capture_loop(segmenter)),
            asyncio.create_task(self._dispatch_loop(catalog)),
            asyncio.create_task(self._devices.watch(
                self._device_lost, mic_stall_s=self.mic_stall_s,
                output_stall_s=self.output_stall_s,
            )),
        ]
        try:
            await self._playback.run()
            await self._wait_for_output_drain()
        finally:
            for worker in workers:
                worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)

    def _on_mic_block(self, samples: np.ndarray, captured: float, overflow: bool = False) -> None:
        """Event loop: a mono block at the input rate, captured until `captured`.
        Audio lost on the way (PortAudio overflow, our queue overflowing) is
        counted so silence can stand in for it and sample time stays true."""
        if self._draining:
            return
        if overflow and self._last_captured is not None:
            gap = round((captured - self._last_captured) * self._in_rate) - samples.size
            self._lost += max(0, gap)
        self._last_captured = captured
        if self._mic_q.full():  # the loop fell behind: lose the oldest audio
            dropped = self._mic_q.get_nowait()
            if dropped is not None:
                self._lost += dropped[0].size + dropped[2]
        self._mic_q.put_nowait((samples, captured, self._lost))
        self._lost = 0

    # ── capture → dispatch → playback ─────────────────────────────────

    async def _capture_loop(self, segmenter: PhraseSegmenter) -> None:
        rate = segmenter.config.sample_rate
        try:
            while not self._draining:
                item = await self._mic_q.get()
                if item is None:
                    break
                block, captured, lost = item
                parts = [(block, captured)]
                if lost:  # silence in place of lost audio, ending where the block starts
                    fill = np.zeros(min(lost, int(MAX_FILL_S * rate)), np.int16)
                    parts.insert(0, (fill, captured - block.size / rate))
                for part, ends_at in parts:
                    for phrase in segmenter.push(part):
                        # This part ended at `ends_at`; count back to the
                        # phrase's first sample (pre-roll included).
                        behind = (segmenter.samples_seen - phrase.start_sample) / rate
                        self._queue_phrase(phrase, ends_at - behind)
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
                job = await self._converter.submit(
                    seq + 1, phrase.to_bytes(), due,
                    spoken_at=spoken_at, duration=phrase.duration,
                )
                if job is None:
                    continue  # voice stopped while this phrase waited
                seq += 1
                self._jobs_q.put_nowait(job)
                if self.is_test:
                    self._notify("Voice test: converting…")
        finally:
            self._jobs_q.put_nowait(None)

    async def _wait_for_output_drain(self) -> None:
        if self._devices is None or self.stop_code == "audio_device_lost":
            return
        deadline = self._buffer.finish_time() + DRAIN_GRACE_S  # includes scheduled starts
        while self._buffer.pending > 0 and time.monotonic() < deadline:
            await asyncio.sleep(DRAIN_POLL_S)
        await asyncio.sleep(0.2)  # let the device play its last block

    def _device_lost(self, problem: str) -> None:
        """A device died: stop, rather than convert (and charge) unheard phrases."""
        if problem == "output":
            self._buffer.clear()
        device = "voice output device" if problem == "output" else "microphone"
        self._halt("audio_device_lost", f"Voice off — the {device} stopped working "
                   "(unplugged?). Check it in your sound settings, then start again")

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
