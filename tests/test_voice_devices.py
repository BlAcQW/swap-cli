"""Devices that die mid-call (#2) and lost microphone audio (#8)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from voice_fakes import FakeAudio, Player, VoiceServer, concat, room, speech, wait_for  # noqa: E402

from swap_cli import config  # noqa: E402
from swap_cli.voice_audio import OutputBuffer  # noqa: E402
from swap_cli.voice_client import VoiceCatalog, VoiceOption  # noqa: E402
from swap_cli.voice_devices import VoiceDevices  # noqa: E402
from swap_cli.voice_phrases import PhraseSegmenter  # noqa: E402
from swap_cli.voice_track import VoiceTrack, VoiceTrackOptions  # noqa: E402
from swap_cli.voice_wallet import VoiceWallet  # noqa: E402

CATALOG = VoiceCatalog(voices=(VoiceOption("v1", "Aria"),), wallet=VoiceWallet(600))


@pytest.fixture(autouse=True)
def _licence(monkeypatch, tmp_path):  # type: ignore[no-untyped-def]
    monkeypatch.setattr(config, "config_path", lambda: tmp_path / "config.toml")
    config.update(license_key="SWAP-CLI-AAAA", machine_id="m" * 32)


# ── the output buffer can't grow without bound ────────────────────────────


def test_buffer_is_capped_and_drops_the_oldest() -> None:
    buf = OutputBuffer(rate=1000)
    for value in range(1, 41):  # 40 s of audio, 1 s per write, nobody playing
        buf.write(np.full(1000, value, np.int16))
    assert buf.pending == 30_000
    assert buf.dropped == 10_000
    assert buf.read(1, now=0.0).tolist() == [11]  # the oldest 10 s went


def test_the_callback_records_when_the_device_last_asked() -> None:
    clock_value = [5.0]
    buf = OutputBuffer(rate=1000, clock=lambda: clock_value[0])
    assert buf.last_read is None
    buf.callback(bytearray(20), 10, None, None)
    assert buf.last_read == 5.0


# ── VoiceDevices.problem ──────────────────────────────────────────────────


def _devices() -> tuple[VoiceDevices, FakeAudio, OutputBuffer]:
    audio = FakeAudio()
    buf = OutputBuffer()
    devices = VoiceDevices(audio, microphone=1, output=2, buffer=buf)
    loop = asyncio.new_event_loop()
    devices.open(input_rate=16_000, output_rate=24_000, loop=loop,
                 on_block=lambda *a: None)
    loop.close()
    devices.start()
    return devices, audio, buf


def test_healthy_devices_report_nothing() -> None:
    devices, _audio, buf = _devices()
    now = devices._started_at
    buf.last_read = now + 0.5
    devices._last_mic = now + 0.5
    assert devices.problem(now + 0.9, mic_stall_s=2, output_stall_s=1) is None


def test_an_output_that_stopped_asking_for_audio_is_dead() -> None:
    devices, _audio, buf = _devices()
    now = devices._started_at
    devices._last_mic = now + 5
    buf.last_read = now + 1.0
    assert devices.problem(now + 2.5, mic_stall_s=10, output_stall_s=1) == "output"


def test_an_inactive_stream_is_dead() -> None:
    devices, audio, _buf = _devices()
    now = devices._started_at
    audio.output.aborted = True  # PortAudio stopped it (device unplugged)
    assert devices.problem(now, mic_stall_s=10, output_stall_s=10) == "output"
    devices2, audio2, buf2 = _devices()
    buf2.last_read = devices2._started_at
    audio2.input.aborted = True
    assert devices2.problem(devices2._started_at, mic_stall_s=10,
                            output_stall_s=10) == "microphone"


def test_a_silent_microphone_is_dead_but_only_while_listening() -> None:
    devices, _audio, buf = _devices()
    now = devices._started_at
    buf.last_read = now + 3
    assert devices.problem(now + 3, mic_stall_s=2, output_stall_s=10) == "microphone"
    devices.close_input()  # e.g. test mode after its one phrase
    assert devices.problem(now + 3, mic_stall_s=2, output_stall_s=10) is None


def test_nothing_is_judged_before_the_devices_start() -> None:
    devices = VoiceDevices(FakeAudio(), microphone=None, output=None, buffer=OutputBuffer())
    assert devices.problem(1e9, mic_stall_s=0, output_stall_s=0) is None


def test_mic_callback_reports_input_overflow() -> None:
    devices = VoiceDevices(FakeAudio(), microphone=None, output=None, buffer=OutputBuffer())
    got: list[tuple] = []
    loop = asyncio.new_event_loop()
    devices.open(input_rate=16_000, output_rate=24_000, loop=loop,
                 on_block=lambda s, t, overflow: got.append((s.size, overflow)))

    class _Flags:
        input_overflow = True

    devices._mic_callback(np.zeros(320, "<i2").tobytes(), 320, None, _Flags())
    devices._mic_callback(np.zeros(320, "<i2").tobytes(), 320, None, None)
    loop.run_until_complete(asyncio.sleep(0))
    loop.close()
    assert got == [(320, True), (320, False)]


# ── the track stops voice when a device dies ──────────────────────────────


async def _running_track(**limits):  # type: ignore[no-untyped-def]
    audio = FakeAudio()
    server = VoiceServer()
    client = server.client()
    track = VoiceTrack(VoiceTrackOptions(voice_id="v1", output_device=1), catalog=CATALOG,
                       client=client, audio=audio)
    track.mic_stall_s = limits.get("mic", 60.0)
    track.output_stall_s = limits.get("out", 60.0)
    statuses: list[str] = []
    track.start(on_status=statuses.append)
    await wait_for(lambda: bool(audio.inputs))
    return track, audio, statuses, client


async def test_a_dead_output_stops_voice_with_a_clear_reason() -> None:
    track, _audio, statuses, client = await _running_track(out=0.3)
    try:
        assert track.running
        # Nobody drains the output (no Player): the device is gone.
        await asyncio.wait_for(track.wait(), timeout=3)
        assert track.stop_code == "audio_device_lost"
        assert any("voice output device stopped working" in m for m in statuses)
        assert not track.running
        assert track._buffer.pending == 0
    finally:
        await track.stop()
        await client.aclose()


async def test_a_dead_microphone_stops_voice_with_a_clear_reason() -> None:
    track, audio, statuses, client = await _running_track(mic=0.3)
    player = Player(audio.output)
    pumping = asyncio.create_task(player.run())
    try:
        await asyncio.wait_for(track.wait(), timeout=3)
        assert track.stop_code == "audio_device_lost"
        assert any("microphone stopped working" in m for m in statuses)
    finally:
        await track.stop()
        pumping.cancel()
        await asyncio.gather(pumping, return_exceptions=True)
        await client.aclose()


# ── #8 lost microphone audio keeps sample time honest ─────────────────────


def _track() -> VoiceTrack:
    return VoiceTrack(VoiceTrackOptions(voice_id="v1"), catalog=CATALOG, audio=FakeAudio())


async def test_input_overflow_is_counted_as_lost_audio() -> None:
    track = _track()
    block = np.zeros(320, np.int16)
    track._on_mic_block(block, 10.00)
    track._on_mic_block(block, 10.52, overflow=True)  # 0.5 s more than one block
    track._mic_q.get_nowait()
    _samples, _t, lost = track._mic_q.get_nowait()
    assert lost == round(0.52 * 16_000) - 320
    await track.stop()


async def test_queue_overflow_is_counted_as_lost_audio() -> None:
    track = _track()
    track._mic_q = asyncio.Queue(maxsize=2)
    for i in range(3):
        track._on_mic_block(np.zeros(320, np.int16), 10 + i * 0.02)
    first = track._mic_q.get_nowait()
    second = track._mic_q.get_nowait()
    assert first[2] == 0 and second[2] == 320  # the dropped block, in silence
    await track.stop()


async def test_lost_audio_is_replaced_by_silence_so_phrases_are_timed_right() -> None:
    """1 s of room, then 0.5 s lost, then speech: the phrase must be timed at
    its true wall-clock start, not 0.5 s off."""
    track = _track()
    rate = 16_000
    base = 1000.0
    room_audio = room(1.0)
    rest = concat(speech(0.8), room(0.7))
    for i in range(0, len(room_audio), 320):
        track._mic_q.put_nowait((room_audio[i : i + 320], base + (i + 320) / rate, 0))
    lost = int(0.5 * rate)
    for i in range(0, len(rest), 320):
        ends = base + (len(room_audio) + lost + i + 320) / rate
        track._mic_q.put_nowait((rest[i : i + 320], ends, lost if i == 0 else 0))
    track._mic_q.put_nowait(None)
    seg = PhraseSegmenter()
    await track._capture_loop(seg)
    _phrase, spoken_at = track._phrase_q.get_nowait()
    # Speech starts at 1.5 s of wall time; the phrase keeps 0.2 s of pre-roll.
    assert spoken_at - base == pytest.approx(1.3, abs=0.03)
    assert seg.samples_seen == len(room_audio) + lost + len(rest)
    await track.stop()


async def test_running_means_devices_open_and_converting() -> None:
    """Review #6: the video delay waits for this, not for the track to exist."""
    track = _track()
    assert not track.running  # created, not started
    track2, _audio, _statuses, client = await _running_track()
    assert track2.running
    await track2.stop()
    assert not track2.running
    await client.aclose()
    await track.stop()
