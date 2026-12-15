"""Free voice samples: download, decode, cache, and play on the speakers.

A library voice's sample (MP3, a few seconds) is fetched once and kept — in
memory for this run and on disk under the app's data folder — so listening
again is instant. It is decoded with PyAV and played on the computer's default
output device: never the virtual cable, so a sample can't leak into a call.
No voice minutes are needed or spent.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from platformdirs import user_data_dir

from . import voice_client
from .voice_audio import (
    LinearResampler,
    OutputBuffer,
    candidate_rates,
    load_sounddevice,
    open_stream,
)

MEMORY_ITEMS = 32
DISK_MAX_AGE_S = 30 * 24 * 3600  # re-download a sample after a month
FINISH_GRACE_S = 2.0


class PreviewError(RuntimeError):
    """A sample couldn't be played on this computer (the server was fine)."""


def decode_mp3(data: bytes) -> tuple[np.ndarray, int]:
    """MP3 bytes → (int16 mono samples, sample rate)."""
    try:
        import av

        parts: list[np.ndarray] = []
        with av.open(io.BytesIO(data), mode="r", format="mp3") as container:
            stream = next(s for s in container.streams if s.type == "audio")
            rate = int(stream.codec_context.sample_rate or stream.rate)
            resampler = av.AudioResampler(format="s16", layout="mono", rate=rate)
            for frame in container.decode(stream):
                parts.extend(out.to_ndarray().reshape(-1) for out in resampler.resample(frame))
            parts.extend(out.to_ndarray().reshape(-1) for out in resampler.resample(None))
    except Exception as err:  # not MP3, truncated, codec missing, …
        raise PreviewError(f"couldn't read the voice sample ({err})") from err
    if not parts or rate <= 0:
        raise PreviewError("the voice sample is empty")
    return np.concatenate(parts).astype(np.int16), rate


class PreviewCache:
    """voice id → MP3 bytes, in memory (most recent MEMORY_ITEMS) and on disk."""

    def __init__(self, directory: Path | None = None, *, max_age_s: float = DISK_MAX_AGE_S):
        self._directory = directory
        self._max_age_s = max_age_s
        self._memory: OrderedDict[str, bytes] = OrderedDict()
        self._lock = threading.Lock()

    def _path(self, voice_id: str) -> Path | None:
        if self._directory is None:
            return None
        # Hashed: a voice id from the server never becomes part of a path.
        return self._directory / (hashlib.sha256(voice_id.encode()).hexdigest()[:32] + ".mp3")

    def get(self, voice_id: str) -> bytes | None:
        with self._lock:
            if voice_id in self._memory:
                self._memory.move_to_end(voice_id)
                return self._memory[voice_id]
        path = self._path(voice_id)
        try:
            if path is not None and time.time() - path.stat().st_mtime < self._max_age_s:
                data = path.read_bytes()
                self._remember(voice_id, data)
                return data
        except OSError:
            pass  # not cached (or unreadable): download it again
        return None

    def put(self, voice_id: str, data: bytes) -> None:
        self._remember(voice_id, data)
        path = self._path(voice_id)
        if path is None:
            return
        try:  # best effort: a read-only data folder just means no disk cache
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
        except OSError:
            pass

    def _remember(self, voice_id: str, data: bytes) -> None:
        with self._lock:
            self._memory[voice_id] = data
            self._memory.move_to_end(voice_id)
            while len(self._memory) > MEMORY_ITEMS:
                self._memory.popitem(last=False)


_default_cache: PreviewCache | None = None


def default_cache() -> PreviewCache:
    global _default_cache
    if _default_cache is None:
        _default_cache = PreviewCache(Path(user_data_dir("swap-cli")) / "voice-previews")
    return _default_cache


async def load_preview(
    voice_id: str,
    *,
    cache: PreviewCache | None = None,
    client: httpx.AsyncClient | None = None,
) -> bytes:
    """The sample's MP3 bytes, from the cache or the server."""
    cache = cache or default_cache()
    data = cache.get(voice_id)
    if data is None:
        data = await voice_client.fetch_preview(voice_id, client)
        cache.put(voice_id, data)
    return data


def default_output_is_cable(audio: Any) -> bool:
    """True when the computer's default speakers are the virtual cable — then
    a sample would play into the call, so it mustn't play at all."""
    from .voice_router import detect_virtual_cable_in_devices

    try:
        info = dict(audio.query_devices(kind="output"))
    except Exception:  # no default output at all: let opening the stream say so
        return False
    return detect_virtual_cable_in_devices([info]) is not None


class PreviewPlayer:
    """Plays one sample at a time on the default output device."""

    def __init__(self, audio: Any = None) -> None:
        self._audio = audio
        self._stream: Any = None
        self._buffer: OutputBuffer | None = None
        self._ends_at = 0.0
        self._lock = threading.Lock()

    def play(self, pcm: np.ndarray, rate: int) -> None:
        """Start playing (returns at once). Stops any sample already playing."""
        self.stop()
        audio = self._audio or load_sounddevice()
        if default_output_is_cable(audio):
            raise PreviewError(
                "your default speakers are the virtual cable — pick your real speakers "
                "as the default output to listen"
            )
        buffer = OutputBuffer()
        try:
            stream, out_rate, channels = open_stream(
                audio.RawOutputStream, candidate_rates(audio, None, "output", rate),
                device=None, callback=buffer.callback,
            )
        except Exception as err:
            raise PreviewError(f"couldn't open your speakers ({err})") from err
        buffer.channels, buffer.rate = channels, out_rate
        samples = pcm if rate == out_rate else LinearResampler(rate, out_rate).process(pcm)
        buffer.write(samples, fade_in=True)
        buffer.fade_out_tail()
        with self._lock:
            self._stream, self._buffer = stream, buffer
            self._ends_at = time.monotonic() + samples.size / out_rate + FINISH_GRACE_S
        stream.start()

    @property
    def playing(self) -> bool:
        with self._lock:
            if self._stream is None or self._buffer is None:
                return False
            # A device that stopped asking for audio would never drain: give up
            # a little after the sample should have ended.
            return self._buffer.pending > 0 and time.monotonic() < self._ends_at

    def wait(self, timeout: float | None = None) -> None:
        deadline = None if timeout is None else time.monotonic() + timeout
        while self.playing and (deadline is None or time.monotonic() < deadline):
            time.sleep(0.05)
        time.sleep(0.15)  # the device's last block

    def stop(self) -> None:
        with self._lock:
            stream, self._stream, self._buffer = self._stream, None, None
        if stream is not None:
            for close in (stream.abort, stream.close):
                with contextlib.suppress(Exception):  # already closed / device gone
                    close()
