"""Test doubles shared by the voice tests.

* FakeAudio — stands in for the sounddevice module (no PortAudio needed).
* Player — drains the fake output device the way PortAudio's callback would.
* VoiceServer — a scripted /api/cli/voice/* on httpx.MockTransport, streaming
  replies chunk by chunk, with optional gates to control timing.
* Synthetic audio: quiet room noise and loud "speech" tones.
"""

from __future__ import annotations

import asyncio
import base64
import json
from dataclasses import dataclass, field
from typing import Any

import httpx
import numpy as np

RATE = 16_000
BLOCK = 320  # 20 ms at 16 kHz


# ── synthetic audio ───────────────────────────────────────────────────────


def room(seconds: float, rate: int = RATE, level: float = 20.0, seed: int = 0) -> np.ndarray:
    """Quiet background noise (~-64 dBFS)."""
    rng = np.random.default_rng(seed)
    return np.clip(rng.normal(0, level, int(seconds * rate)), -32768, 32767).astype(np.int16)


def speech(
    seconds: float, rate: int = RATE, amp: float = 8000.0, freq: float = 220.0
) -> np.ndarray:
    """A loud tone standing in for a voice (~-15 dBFS)."""
    t = np.arange(int(seconds * rate)) / rate
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.int16)


def concat(*parts: np.ndarray) -> np.ndarray:
    return np.concatenate(parts).astype(np.int16)


# ── fake sounddevice ──────────────────────────────────────────────────────


class FakeStream:
    def __init__(self, kind: str, **kwargs: Any) -> None:
        self.kind = kind
        self.kwargs = kwargs
        self.started = self.aborted = self.closed = False

    @property
    def samplerate(self) -> int:
        return int(self.kwargs["samplerate"])

    @property
    def channels(self) -> int:
        return int(self.kwargs["channels"])

    @property
    def callback(self) -> Any:
        return self.kwargs["callback"]

    @property
    def active(self) -> bool:
        """Like sounddevice: running until stopped/aborted (tests may override)."""
        return self.started and not self.aborted and not self.closed

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.started = False

    def abort(self) -> None:
        self.aborted = True

    def close(self) -> None:
        self.closed = True


class FakeAudio:
    """`accept_*` limit which (rate, channels) a device takes; others raise like
    PortAudio's "Invalid sample rate"."""

    def __init__(
        self,
        *,
        input_rates: tuple[int, ...] | None = None,
        output_rates: tuple[int, ...] | None = None,
        output_channels: tuple[int, ...] = (1, 2),
        input_channels: tuple[int, ...] = (1, 2),
        default_rate: int = 48_000,
        broken_output: bool = False,
    ) -> None:
        self.input_rates = input_rates
        self.output_rates = output_rates
        self.output_channels = output_channels
        self.input_channels = input_channels
        self.default_rate = default_rate
        self.broken_output = broken_output
        self.inputs: list[FakeStream] = []
        self.outputs: list[FakeStream] = []

    def _check(self, rates: tuple[int, ...] | None, chans: tuple[int, ...], kw: dict) -> None:
        if rates is not None and kw["samplerate"] not in rates:
            raise ValueError(f"Invalid sample rate {kw['samplerate']}")
        if kw["channels"] not in chans:
            raise ValueError(f"Invalid number of channels {kw['channels']}")

    def RawInputStream(self, **kw: Any) -> FakeStream:  # noqa: N802 — sounddevice's name
        self._check(self.input_rates, self.input_channels, kw)
        stream = FakeStream("input", **kw)
        self.inputs.append(stream)
        return stream

    def RawOutputStream(self, **kw: Any) -> FakeStream:  # noqa: N802 — sounddevice's name
        if self.broken_output:
            raise RuntimeError("Device unavailable")
        self._check(self.output_rates, self.output_channels, kw)
        stream = FakeStream("output", **kw)
        self.outputs.append(stream)
        return stream

    def query_devices(self, device: Any = None, kind: Any = None) -> dict:
        return {"name": "fake", "default_samplerate": float(self.default_rate)}

    @property
    def input(self) -> FakeStream:
        return self.inputs[-1]

    @property
    def output(self) -> FakeStream:
        return self.outputs[-1]


class Player:
    """Drains the output device in real-time-ish steps, recording what played."""

    def __init__(self, stream: FakeStream, frames: int = 2400) -> None:
        self.stream = stream
        self.frames = frames
        self.played = bytearray()

    def pump(self) -> None:
        buf = bytearray(self.frames * self.stream.channels * 2)
        self.stream.callback(buf, self.frames, None, None)
        self.played.extend(buf)

    async def run(self) -> None:
        while True:
            self.pump()
            await asyncio.sleep(0.002)

    def samples(self) -> np.ndarray:
        data = np.frombuffer(bytes(self.played), dtype="<i2")
        if self.stream.channels > 1:
            data = data.reshape(-1, self.stream.channels)[:, 0]
        return data

    def nonzero(self) -> np.ndarray:
        data = self.samples()
        return data[data != 0]


def plateaus(values: list[int] | np.ndarray, min_run: int = 250) -> list[int]:
    """The steady values a played stream holds, in order — each phrase's body,
    ignoring the few ms faded in and out at its edges."""
    out: list[int] = []
    run_value, run = None, 0
    for value in [*list(values), None]:
        if value == run_value:
            run += 1
            continue
        if run_value is not None and run >= min_run and (not out or out[-1] != run_value):
            out.append(int(run_value))
        run_value, run = value, 1
    return out


async def feed(stream: FakeStream, samples: np.ndarray, block: int = BLOCK) -> None:
    """Push mic audio through the input callback, one PortAudio-sized block at
    a time, letting the event loop run in between."""
    channels = stream.channels
    for i in range(0, len(samples), block):
        chunk = samples[i : i + block]
        data = np.repeat(chunk, channels) if channels > 1 else chunk
        stream.callback(data.astype("<i2").tobytes(), len(chunk), None, None)
        await asyncio.sleep(0)
    await asyncio.sleep(0.01)


async def wait_for(predicate: Any, timeout: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("timed out waiting for condition")
        await asyncio.sleep(0.005)


# ── scripted voice server ─────────────────────────────────────────────────


@dataclass
class Reply:
    status: int = 200
    value: int = 1000  # every returned sample has this value, so tests can tell phrases apart
    samples: int = 2400
    chunks: int = 3
    rate: int = 24_000
    seconds_left: int | None = None
    expires_at: str = ""
    error: str | None = None
    details: Any = None
    gate: asyncio.Event | None = None  # hold the reply until set
    exc: Exception | None = None  # raise instead of replying (network failure)
    odd_split: bool = False  # split a sample across two network chunks
    headers: dict[str, str] = field(default_factory=dict)


class VoiceServer:
    def __init__(self, replies: list[Reply] | None = None) -> None:
        self.replies = list(replies or [])
        self.convert_requests: list[dict] = []
        self.list_payload: dict | None = None
        self.list_status = 200
        self.active = 0
        self.max_active = 0
        self.transport = httpx.MockTransport(self.handle)

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=self.transport)

    async def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        if request.url.path.endswith("/voice/list"):
            if self.list_status != 200:
                return httpx.Response(self.list_status, json=self.list_payload)
            return httpx.Response(200, json={"success": True, "data": self.list_payload or {}})
        assert request.url.path.endswith("/voice/convert"), request.url.path
        self.convert_requests.append(body)
        reply = self.replies.pop(0) if self.replies else Reply()
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if reply.gate is not None:
                await reply.gate.wait()
            if reply.exc is not None:
                raise reply.exc
        except BaseException:
            self.active -= 1
            raise
        if reply.status != 200:
            self.active -= 1
            payload = {"success": False, "error": reply.error, "details": reply.details}
            return httpx.Response(reply.status, json=payload)
        headers = {
            "content-type": "application/octet-stream",
            "x-voice-sample-rate": str(reply.rate),
            "x-voice-charged-seconds": "1",
            **reply.headers,
        }
        if reply.seconds_left is not None:
            headers["x-voice-seconds-left"] = str(reply.seconds_left)
            headers["x-voice-expires-at"] = reply.expires_at
        return httpx.Response(200, headers=headers, content=self._body(reply))

    async def _body(self, reply: Reply):  # type: ignore[no-untyped-def]
        data = np.full(reply.samples, reply.value, dtype="<i2").tobytes()
        try:
            if reply.odd_split:
                yield data[:3]
                await asyncio.sleep(0)
                yield data[3:]
                return
            step = max(2, (len(data) // reply.chunks) // 2 * 2)
            for i in range(0, len(data), step):
                yield data[i : i + step]
                await asyncio.sleep(0)
        finally:
            self.active -= 1


def decoded_pcm(request: dict) -> np.ndarray:
    return np.frombuffer(base64.b64decode(request["pcm"]), dtype="<i2")
