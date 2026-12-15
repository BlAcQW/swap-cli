"""VoiceTrack end to end: fake microphone and output device, scripted server.

The promises under test: only converted audio is ever played (silence
otherwise), phrases play in the order they were spoken, at most two are
converting at once, transient failures skip a phrase, fatal ones stop voice
cleanly, and the voice balance stays live from the reply headers.
"""

from __future__ import annotations

import asyncio
import sys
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
    decoded_pcm,
    feed,
    plateaus,
    room,
    speech,
    wait_for,
)

from swap_cli import config, voice_client  # noqa: E402
from swap_cli.voice_client import VoiceCatalog, VoiceOption  # noqa: E402
from swap_cli.voice_phrases import Phrase  # noqa: E402
from swap_cli.voice_track import VoiceTrack, VoiceTrackOptions  # noqa: E402
from swap_cli.voice_wallet import VoiceWallet  # noqa: E402

CATALOG = VoiceCatalog(voices=(VoiceOption("v1", "Aria"),), wallet=VoiceWallet(600))
FADE = 192  # samples faded in and out at each phrase edge (8 ms at 24 kHz)
FIRST = concat(room(1.0), speech(0.8), room(0.7))  # calibration + one phrase
NEXT = concat(speech(0.6, freq=300), room(0.7))  # one more phrase


@pytest.fixture(autouse=True)
def _licence(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "config_path", lambda: tmp_path / "config.toml")
    config.update(license_key="SWAP-CLI-AAAA", machine_id="m" * 32)


class Session:
    """A started track plus everything a test wants to look at."""

    def __init__(self, server: VoiceServer, audio: FakeAudio | None = None,
                 catalog: VoiceCatalog | None = CATALOG, **opts) -> None:  # type: ignore[no-untyped-def]
        self.server = server
        self.audio = audio or FakeAudio()
        self.client = server.client()
        options = {"voice_id": "v1", "microphone_device": 2, "output_device": 7, **opts}
        self.track = VoiceTrack(VoiceTrackOptions(**options), catalog=catalog,
                                client=self.client, audio=self.audio)
        # A fake mic only produces audio while a test speaks; don't let the
        # dead-device watchdog mistake the pauses for an unplugged mic.
        self.track.mic_stall_s = self.track.output_stall_s = 60.0
        self.statuses: list[str] = []
        self.wallets: list[VoiceWallet] = []
        self.player: Player | None = None
        self._player_task: asyncio.Task | None = None

    async def start(self, wait_for_devices: bool = True) -> Session:
        self.track.start(on_status=self.statuses.append, on_wallet=self.wallets.append)
        if wait_for_devices:
            await wait_for(lambda: bool(self.audio.inputs) or self.track.finished)
            if self.audio.outputs:
                self.player = Player(self.audio.output)
                self._player_task = asyncio.create_task(self.player.run())
        return self

    async def say(self, *parts: np.ndarray) -> None:
        for part in parts:
            await feed(self.audio.input, part)

    def played(self) -> list[int]:
        return self.player.nonzero().tolist() if self.player else []

    async def close(self) -> None:
        await self.track.stop()
        if self._player_task is not None:
            self._player_task.cancel()
            await asyncio.gather(self._player_task, return_exceptions=True)
        await self.client.aclose()


# ── the happy path ────────────────────────────────────────────────────────


async def test_only_converted_audio_is_played_never_the_real_voice() -> None:
    s = await Session(VoiceServer([Reply(value=1000, samples=4800)])).start()
    try:
        await s.say(FIRST)
        await wait_for(lambda: s.played().count(1000) >= 4800 - 2 * FADE)
        played = s.played()
        # Only converted audio (1000, faded in/out at the edges) — the mic's
        # ±8000 tone never reaches the output.
        assert plateaus(played) == [1000] and all(0 < v <= 1000 for v in played)
        pcm = decoded_pcm(s.server.convert_requests[0])
        assert np.abs(pcm).max() > 7000  # …but it is what was sent for conversion
        assert 0.8 <= len(pcm) / 16_000 <= 1.15
        assert "Voice on · Aria" in s.statuses
        silence = s.player.samples()[:2400]  # type: ignore[union-attr]
        assert not silence.any()  # silent while the first phrase was converting
    finally:
        await s.close()


async def test_phrases_play_in_spoken_order_even_if_replies_arrive_out_of_order() -> None:
    gate = asyncio.Event()
    server = VoiceServer([Reply(value=111, gate=gate), Reply(value=222)])
    s = await Session(server).start()
    try:
        await s.say(FIRST, NEXT)
        await wait_for(lambda: len(server.convert_requests) == 2 and server.active == 1)
        await asyncio.sleep(0.05)
        assert s.played() == []  # phrase 2 is ready but waits for phrase 1
        gate.set()
        await wait_for(lambda: plateaus(s.played()) == [111, 222])
        assert s.played().count(222) >= 2400 - 2 * FADE
    finally:
        await s.close()


async def test_at_most_two_conversions_in_flight() -> None:
    gates = [asyncio.Event() for _ in range(3)]
    server = VoiceServer([Reply(value=v, gate=g) for v, g in zip((1, 2, 3), gates, strict=True)])
    s = await Session(server).start()
    try:
        await s.say(FIRST, NEXT, NEXT)
        await wait_for(lambda: len(server.convert_requests) == 2)
        await asyncio.sleep(0.05)
        assert len(server.convert_requests) == 2  # the third phrase waits its turn
        gates[0].set()
        await wait_for(lambda: len(server.convert_requests) == 3)
        gates[1].set()
        gates[2].set()
        await wait_for(lambda: plateaus(s.played()) == [1, 2, 3])
        assert server.max_active <= 2
    finally:
        await s.close()


async def test_voice_balance_stays_live_from_reply_headers() -> None:
    server = VoiceServer([Reply(seconds_left=540, expires_at="2027-01-14T12:00:00Z")])
    s = await Session(server).start()
    try:
        await s.say(FIRST)
        await wait_for(lambda: len(s.wallets) >= 2)
        assert s.wallets[0] == CATALOG.wallet  # shown at start
        assert s.wallets[-1].seconds == 540
        assert s.track.wallet == s.wallets[-1]
    finally:
        await s.close()


async def test_options_reach_the_request() -> None:
    server = VoiceServer([Reply()])
    s = await Session(server, remove_noise=True).start()
    try:
        await s.say(FIRST)
        await wait_for(lambda: bool(server.convert_requests))
        body = server.convert_requests[0]
        assert body["voiceId"] == "v1" and body["removeNoise"] is True
        assert s.audio.input.kwargs["device"] == 2
        assert s.audio.output.kwargs["device"] == 7
        assert s.audio.input.samplerate == 16_000
        assert s.audio.output.samplerate == 24_000
    finally:
        await s.close()


# ── failures ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "reply",
    [
        Reply(status=503, error="voice_engine_busy"),
        Reply(status=429, error="rate_limited"),
        Reply(status=429, error="voice_busy"),
        Reply(status=400, error="invalid_input"),
        Reply(exc=__import__("httpx").ConnectError("down")),
    ],
)
async def test_transient_failures_skip_the_phrase_and_carry_on(reply: Reply) -> None:
    server = VoiceServer([reply, Reply(value=333)])
    s = await Session(server).start()
    try:
        await s.say(FIRST)
        await wait_for(lambda: any("skipped a phrase" in m for m in s.statuses))
        await s.say(NEXT)
        await wait_for(lambda: s.played().count(333) >= 2400 - 2 * FADE)
        # The failed phrase was dropped, never played raw.
        assert plateaus(s.played()) == [333] and max(s.played()) == 333
        assert not s.track.finished and s.track.stop_code is None
    finally:
        await s.close()


@pytest.mark.parametrize(
    "status,code",
    [
        (402, "insufficient_voice_credit"),
        (402, "voice_credit_expired"),
        (403, "voice_not_assigned"),
        (404, "voice_missing"),
        (502, "voice_unavailable"),
        (403, "license_revoked"),
    ],
)
async def test_fatal_failures_stop_voice_cleanly(status: int, code: str) -> None:
    server = VoiceServer([Reply(status=status, error=code)])
    s = await Session(server).start()
    mic = s.audio.input
    try:
        await s.say(FIRST)
        await wait_for(lambda: s.track.finished)
        assert s.track.stop_code == code
        assert sum(m.startswith("Voice off") for m in s.statuses) == 1
        assert mic.aborted and mic.closed  # nothing more is captured
        assert s.audio.output.closed
        assert s.played() == []
    finally:
        await s.close()


async def test_repeated_unknown_errors_give_up_after_three() -> None:
    server = VoiceServer([Reply(status=500, error="server_error") for _ in range(3)])
    s = await Session(server).start()
    try:
        await s.say(FIRST, NEXT, NEXT)
        await wait_for(lambda: s.track.finished)
        assert s.track.stop_code == "server_error"
        assert sum("skipped a phrase" in m for m in s.statuses) == 2
    finally:
        await s.close()


async def test_a_success_resets_the_unknown_error_count() -> None:
    replies = [Reply(status=500, error="boom"), Reply(status=500, error="boom"), Reply(),
               Reply(status=500, error="boom"), Reply(status=500, error="boom")]
    server = VoiceServer(replies)
    s = await Session(server).start()
    try:
        await s.say(FIRST, NEXT, NEXT, NEXT, NEXT)
        await wait_for(lambda: len(server.convert_requests) == 5)
        await asyncio.sleep(0.05)
        assert not s.track.finished
    finally:
        await s.close()


async def test_running_out_of_minutes_plays_the_last_phrase_then_stops() -> None:
    server = VoiceServer([Reply(value=444, seconds_left=0)])
    s = await Session(server).start()
    try:
        await s.say(FIRST)
        await wait_for(lambda: s.track.finished, timeout=5)
        assert plateaus(s.played()) == [444] and 2400 - 2 * FADE <= len(s.played()) <= 2400
        assert s.track.stop_code == "insufficient_voice_credit"
        assert any("redeem a voice voucher" in m for m in s.statuses)
    finally:
        await s.close()


# ── before any device is opened ───────────────────────────────────────────


@pytest.mark.parametrize(
    "catalog,code",
    [
        (VoiceCatalog(voices=(VoiceOption("other", "Bo"),), wallet=VoiceWallet(60)),
         "voice_not_assigned"),
        (VoiceCatalog(voices=(), wallet=VoiceWallet(60)), "no_voices_assigned"),
        (VoiceCatalog(voices=CATALOG.voices, wallet=VoiceWallet(0)),
         "insufficient_voice_credit"),
        (VoiceCatalog(voices=CATALOG.voices,
                      wallet=VoiceWallet(60, __import__("datetime").datetime(
                          2020, 1, 1, tzinfo=__import__("datetime").UTC))),
         "voice_credit_expired"),
    ],
)
async def test_nothing_is_opened_when_voice_cannot_run(catalog, code) -> None:  # type: ignore[no-untyped-def]
    s = Session(VoiceServer(), catalog=catalog)
    await s.start(wait_for_devices=False)
    await s.track.wait()
    assert s.track.stop_code == code
    assert s.audio.inputs == [] and s.audio.outputs == []
    assert s.statuses and s.statuses[0].startswith("Voice off")
    await s.close()


async def test_the_catalog_is_fetched_when_not_given() -> None:
    server = VoiceServer([Reply(value=55)])
    server.list_payload = {"voices": [{"voiceId": "v1", "name": "Aria"}],
                           "voice": {"seconds": 99, "expiresAt": None}}
    s = await Session(server, catalog=None).start()
    try:
        await s.say(FIRST)
        await wait_for(lambda: s.played().count(55) >= 2400 - 2 * FADE)
        assert s.wallets[0].seconds == 99
    finally:
        await s.close()


async def test_a_licence_problem_on_the_list_call_stops_voice() -> None:
    server = VoiceServer()
    server.list_status = 403
    server.list_payload = {"success": False, "error": "license_revoked"}
    s = Session(server, catalog=None)
    await s.start(wait_for_devices=False)
    await s.track.wait()
    assert s.track.stop_code == "license_revoked"
    assert s.audio.inputs == []
    await s.close()


# ── devices ───────────────────────────────────────────────────────────────


async def test_a_broken_output_device_stops_voice_with_a_reason() -> None:
    s = Session(VoiceServer(), audio=FakeAudio(broken_output=True))
    await s.start(wait_for_devices=False)
    await s.track.wait()
    assert s.track.stop_code == "audio_error"
    assert any("couldn't open the voice output device" in m for m in s.statuses)
    assert s.audio.inputs == []  # the mic is never opened for nothing
    await s.close()


async def test_a_broken_microphone_closes_the_output_again() -> None:
    audio = FakeAudio(input_rates=(1,))
    s = Session(VoiceServer(), audio=audio)
    await s.start(wait_for_devices=False)
    await s.track.wait()
    assert any("couldn't open the microphone" in m for m in s.statuses)
    assert audio.output.closed


async def test_output_that_refuses_24k_gets_resampled_audio() -> None:
    audio = FakeAudio(output_rates=(48_000,))
    s = await Session(VoiceServer([Reply(value=500, samples=2400)]), audio=audio).start()
    try:
        assert audio.output.samplerate == 48_000
        await s.say(FIRST)
        await wait_for(lambda: s.played().count(500) >= 4790 - 4 * FADE)
        await asyncio.sleep(0.05)
        # Twice the samples at twice the rate (minus the faded edges).
        assert 4790 - 4 * FADE <= len(s.played()) <= 4802
    finally:
        await s.close()


async def test_stereo_only_output_and_stereo_microphone() -> None:
    audio = FakeAudio(output_channels=(2,), input_channels=(2,))
    s = await Session(VoiceServer([Reply(value=9)]), audio=audio).start()
    try:
        assert audio.output.channels == 2 and audio.input.channels == 2
        await s.say(FIRST)
        await wait_for(lambda: s.played().count(9) >= 2000)
        stereo = np.frombuffer(bytes(s.player.played), dtype="<i2").reshape(-1, 2)  # type: ignore[union-attr]
        assert (stereo[:, 0] == stereo[:, 1]).all()
    finally:
        await s.close()


async def test_microphone_that_refuses_16k_is_resampled_down() -> None:
    audio = FakeAudio(input_rates=(48_000,), default_rate=48_000)
    server = VoiceServer([Reply()])
    s = await Session(server, audio=audio).start()
    try:
        assert audio.input.samplerate == 48_000
        loud = concat(room(1.0, rate=48_000), speech(0.8, rate=48_000), room(0.7, rate=48_000))
        await feed(audio.input, loud, block=960)
        await wait_for(lambda: bool(server.convert_requests))
        sent = decoded_pcm(server.convert_requests[0])
        assert 0.8 <= len(sent) / 16_000 <= 1.15  # sent at the server's 16 kHz
    finally:
        await s.close()


# ── test mode and shutdown ────────────────────────────────────────────────


async def test_test_mode_converts_one_phrase_plays_it_and_finishes() -> None:
    server = VoiceServer([Reply(value=77)])
    s = await Session(server, output_device=None, max_phrases=1).start()
    try:
        await s.say(FIRST, NEXT)
        await asyncio.wait_for(s.track.wait(), timeout=5)
        assert len(server.convert_requests) == 1
        assert plateaus(s.played()) == [77]
        assert s.track.stop_code is None
        assert s.audio.output.kwargs["device"] is None  # the speakers
        assert any("converting" in m for m in s.statuses)
        assert any("playing it back" in m for m in s.statuses)
    finally:
        await s.close()


async def test_stop_mid_conversion_is_prompt_and_releases_everything() -> None:
    gate = asyncio.Event()
    s = await Session(VoiceServer([Reply(gate=gate)])).start()
    await s.say(FIRST)
    await wait_for(lambda: bool(s.server.convert_requests))
    await asyncio.wait_for(s.track.stop(), timeout=2)
    assert s.track.finished
    assert s.audio.input.closed and s.audio.output.closed
    await s.track.stop()  # twice is fine
    await s.close()


async def test_an_owned_client_is_closed_on_stop(monkeypatch) -> None:
    server = VoiceServer()
    client = server.client()
    monkeypatch.setattr(voice_client, "make_client", lambda: client)
    track = VoiceTrack(VoiceTrackOptions(voice_id="v1", output_device=1),
                       catalog=CATALOG, audio=FakeAudio())
    track.start()
    await asyncio.sleep(0.05)
    await track.stop()
    assert client.is_closed


async def test_falling_behind_drops_the_oldest_waiting_phrase() -> None:
    track = VoiceTrack(VoiceTrackOptions(voice_id="v1"), catalog=CATALOG, audio=FakeAudio())
    notices: list[str] = []
    track._on_status = notices.append
    phrase = Phrase(np.ones(16_000, dtype=np.int16), 16_000)
    for _ in range(3):
        track._queue_phrase(phrase)
    assert track._phrase_q.qsize() == 2
    assert notices == ["Voice: falling behind — skipped a phrase"]
    await track.stop()


async def test_stop_before_start_is_harmless() -> None:
    track = VoiceTrack(VoiceTrackOptions(voice_id="v1"), catalog=CATALOG, audio=FakeAudio())
    await track.stop()
    assert track.finished and track.is_test is False
