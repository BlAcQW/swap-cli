"""The microphone and output streams of one voice-changer session.

Opens both through sounddevice (or a test double) with rate/channel fallback,
timestamps each microphone block on PortAudio's thread with time.monotonic()
(the clock voice/video sync runs on), turns it into mono at the server's input
rate on the event loop, and hands it on. Output is fed only from OutputBuffer,
which plays silence when it has nothing — the microphone is never routed there.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from .voice_audio import (
    LinearResampler,
    OutputBuffer,
    candidate_rates,
    open_stream,
    stream_latency,
    to_mono,
)


def _close(stream: Any) -> None:
    if stream is None:
        return
    with contextlib.suppress(Exception):
        stream.abort()
    with contextlib.suppress(Exception):
        stream.close()


class VoiceDevices:
    def __init__(
        self,
        audio: Any,
        *,
        microphone: int | None,
        output: int | None,
        buffer: OutputBuffer,
    ) -> None:
        self._audio = audio
        self._microphone = microphone
        self._output = output
        self._buffer = buffer
        self._in_stream: Any = None
        self._out_stream: Any = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._on_block: Callable[[np.ndarray, float], None] | None = None
        self._channels = 1
        self._resampler: LinearResampler | None = None
        self._in_latency = 0.0
        self._input_open = False

    @property
    def out_rate(self) -> int:
        return self._buffer.rate

    def open(
        self,
        *,
        input_rate: int,
        output_rate: int,
        loop: asyncio.AbstractEventLoop,
        on_block: Callable[[np.ndarray, float], None],
    ) -> None:
        """Output first (no point capturing speech nobody will hear), then the
        mic. Raises RuntimeError naming the device that failed."""
        self._loop = loop
        self._on_block = on_block
        try:
            stream, rate, channels = open_stream(
                self._audio.RawOutputStream,
                candidate_rates(self._audio, self._output, "output", output_rate),
                device=self._output,
                callback=self._buffer.callback,
            )
        except Exception as err:
            raise RuntimeError(f"couldn't open the voice output device ({err})") from err
        self._buffer.channels = channels
        self._buffer.rate = rate
        self._buffer.latency = stream_latency(stream)
        self._out_stream = stream
        try:
            stream, rate, channels = open_stream(
                self._audio.RawInputStream,
                candidate_rates(self._audio, self._microphone, "input", input_rate),
                device=self._microphone,
                callback=self._mic_callback,
            )
        except Exception as err:
            raise RuntimeError(f"couldn't open the microphone ({err})") from err
        self._channels = channels
        self._resampler = None if rate == input_rate else LinearResampler(rate, input_rate)
        self._in_latency = stream_latency(stream)
        self._in_stream = stream
        self._input_open = True

    def start(self) -> None:
        self._out_stream.start()
        self._in_stream.start()

    def close_input(self) -> None:
        """Stop listening now; output keeps playing what's queued."""
        self._input_open = False
        _close(self._in_stream)
        self._in_stream = None

    def close(self) -> None:
        self.close_input()
        _close(self._out_stream)
        self._out_stream = None

    def _mic_callback(self, indata: Any, frames: int, time_info: Any, status: Any) -> None:
        """PortAudio's thread: copy the block, note when its last sample was
        captured, and hand it to the event loop."""
        loop = self._loop
        if loop is None or not self._input_open:
            return
        captured = time.monotonic() - self._in_latency
        data = bytes(indata)
        with contextlib.suppress(RuntimeError):  # loop already closed
            loop.call_soon_threadsafe(self._deliver, data, captured)

    def _deliver(self, data: bytes, captured: float) -> None:
        if not self._input_open or self._on_block is None:
            return
        samples = to_mono(np.frombuffer(data, dtype="<i2"), self._channels)
        if self._resampler is not None:
            samples = self._resampler.process(samples)
        self._on_block(samples, captured)
