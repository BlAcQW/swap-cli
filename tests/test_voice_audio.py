"""voice_audio: resampling, the playback buffer and device opening fallbacks."""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from voice_fakes import FakeAudio  # noqa: E402

from swap_cli import voice_audio  # noqa: E402
from swap_cli.voice_audio import (  # noqa: E402
    LinearResampler,
    OutputBuffer,
    candidate_rates,
    open_stream,
    to_mono,
)

# ── resampler ─────────────────────────────────────────────────────────────


def _sine(rate: int, seconds: float, freq: float = 440.0) -> np.ndarray:
    t = np.arange(int(rate * seconds)) / rate
    return (10000 * np.sin(2 * np.pi * freq * t)).astype(np.int16)


@pytest.mark.parametrize("src,dst", [(24_000, 48_000), (24_000, 44_100), (48_000, 16_000)])
def test_resampled_length_follows_the_rate_ratio(src: int, dst: int) -> None:
    out = LinearResampler(src, dst).process(_sine(src, 1.0))
    assert abs(len(out) - dst) <= 2


def test_resampling_preserves_the_waveform() -> None:
    src = _sine(24_000, 0.5)
    out = LinearResampler(24_000, 48_000).process(src)
    expected = _sine(48_000, 0.5)
    n = min(len(out), len(expected)) - 4
    assert np.max(np.abs(out[:n].astype(int) - expected[:n].astype(int))) < 200


def test_chunked_resampling_matches_one_shot() -> None:
    """No clicks at chunk boundaries: pieces give the same output as a whole."""
    src = _sine(24_000, 0.3)
    whole = LinearResampler(24_000, 44_100).process(src)
    pieces = LinearResampler(24_000, 44_100)
    parts = [pieces.process(src[i : i + 777]) for i in range(0, len(src), 777)]
    chunked = np.concatenate(parts)
    n = min(len(whole), len(chunked))
    assert abs(len(whole) - len(chunked)) <= 1
    assert np.max(np.abs(whole[:n].astype(int) - chunked[:n].astype(int))) <= 1


def test_tiny_and_empty_chunks() -> None:
    resampler = LinearResampler(48_000, 16_000)
    assert resampler.process(np.zeros(0, dtype=np.int16)).size == 0
    total = sum(resampler.process(np.full(1, 100, dtype=np.int16)).size for _ in range(30))
    assert 9 <= total <= 11


def test_same_rate_is_a_copy() -> None:
    src = np.array([1, 2, 3], dtype=np.int16)
    out = LinearResampler(16_000, 16_000).process(src)
    assert out.tolist() == [1, 2, 3] and out is not src


def test_resampler_rejects_bad_rates() -> None:
    with pytest.raises(ValueError):
        LinearResampler(0, 16_000)


# ── output buffer ─────────────────────────────────────────────────────────


def test_empty_buffer_plays_silence() -> None:
    buf = OutputBuffer()
    out = bytearray(8)
    buf.callback(out, 4, None, None)
    assert bytes(out) == b"\x00" * 8


def test_buffer_plays_in_order_then_pads_with_silence() -> None:
    buf = OutputBuffer()
    buf.write(np.array([1, 2, 3], dtype=np.int16))
    buf.write(np.array([4, 5], dtype=np.int16))
    assert buf.pending == 5
    assert buf.read(4).tolist() == [1, 2, 3, 4]
    assert buf.read(4).tolist() == [5, 0, 0, 0]
    assert buf.pending == 0


def test_stereo_devices_get_the_voice_on_both_channels() -> None:
    buf = OutputBuffer(channels=2)
    buf.write(np.array([7, -7], dtype=np.int16))
    out = bytearray(2 * 2 * 2)
    buf.callback(out, 2, None, None)
    assert np.frombuffer(bytes(out), dtype="<i2").tolist() == [7, 7, -7, -7]


def test_clear_and_empty_writes() -> None:
    buf = OutputBuffer()
    buf.write(np.zeros(0, dtype=np.int16))
    assert buf.pending == 0
    buf.write(np.ones(10, dtype=np.int16))
    buf.clear()
    assert buf.pending == 0 and buf.read(3).tolist() == [0, 0, 0]


def test_callback_never_raises() -> None:
    buf = OutputBuffer(channels=1)
    buf.write(np.ones(4, dtype=np.int16))

    class Exploding(bytearray):
        calls = 0

        def __setitem__(self, key, value):  # type: ignore[no-untyped-def]
            Exploding.calls += 1
            if Exploding.calls == 1:
                raise ValueError("wrong size")
            super().__setitem__(key, value)

    out = Exploding(8)
    buf.callback(out, 4, None, None)  # must not raise
    assert bytes(out) == b"\x00" * 8


def test_buffer_is_safe_across_threads() -> None:
    buf = OutputBuffer()
    total = 20_000

    def writer() -> None:
        for _ in range(total // 100):
            buf.write(np.ones(100, dtype=np.int16))

    thread = threading.Thread(target=writer)
    thread.start()
    got = 0
    while thread.is_alive() or buf.pending:
        got += int(buf.read(256).sum())
    thread.join()
    assert got == total


# ── devices ───────────────────────────────────────────────────────────────


def test_candidate_rates_preferred_then_device_default_then_common() -> None:
    audio = FakeAudio(default_rate=44_100)
    assert candidate_rates(audio, 3, "output", 24_000) == [24_000, 44_100, 48_000]
    assert candidate_rates(audio, 3, "output", 48_000) == [48_000, 44_100]


def test_candidate_rates_survive_an_unknown_device() -> None:
    class Broken:
        def query_devices(self, *a):  # type: ignore[no-untyped-def]
            raise ValueError("no such device")

    assert candidate_rates(Broken(), 99, "input", 16_000) == [16_000, 48_000, 44_100]


def test_open_stream_falls_back_to_a_rate_the_device_accepts() -> None:
    audio = FakeAudio(output_rates=(48_000,))
    stream, rate, channels = open_stream(
        audio.RawOutputStream, [24_000, 48_000], device=5, callback=lambda *a: None
    )
    assert (rate, channels) == (48_000, 1)
    assert stream.kwargs["device"] == 5 and stream.kwargs["dtype"] == "int16"


def test_open_stream_tries_stereo_when_mono_is_refused() -> None:
    audio = FakeAudio(output_channels=(2,))
    _stream, rate, channels = open_stream(audio.RawOutputStream, [24_000], callback=None)
    assert (rate, channels) == (24_000, 2)


def test_open_stream_reports_the_last_error() -> None:
    audio = FakeAudio(output_rates=(8_000,))
    with pytest.raises(RuntimeError, match="Invalid"):
        open_stream(audio.RawOutputStream, [24_000, 48_000], callback=None)
    with pytest.raises(RuntimeError, match="no usable"):
        open_stream(audio.RawOutputStream, [], callback=None)


def test_to_mono_averages_channels() -> None:
    stereo = np.array([10, 20, -4, 4, 7], dtype=np.int16)  # odd tail is dropped
    assert to_mono(stereo, 2).tolist() == [15, 0]
    mono = np.array([1, 2], dtype=np.int16)
    assert to_mono(mono, 1) is mono


def test_missing_portaudio_reads_as_a_sentence(monkeypatch) -> None:
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):  # type: ignore[no-untyped-def]
        if name == "sounddevice":
            raise OSError("PortAudio library not found")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "sounddevice", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="libportaudio2"):
        voice_audio.load_sounddevice()


def test_load_sounddevice_returns_the_module(monkeypatch) -> None:
    import types

    fake = types.ModuleType("sounddevice")
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    assert voice_audio.load_sounddevice() is fake
