"""voice_client: /api/cli/voice/list and /api/cli/voice/convert over a mocked
transport — envelope parsing, streaming, headers, and every error code."""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import httpx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from voice_fakes import Reply, VoiceServer  # noqa: E402

from swap_cli import config, credits, license, voice_client  # noqa: E402
from swap_cli.credits import CreditsError  # noqa: E402
from swap_cli.voice_client import Failure, VoiceCatalog, VoiceOption  # noqa: E402
from swap_cli.voice_wallet import VoiceWallet  # noqa: E402

LIST_DATA = {
    "voices": [{"voiceId": "v-aria", "name": "Aria"}, {"voiceId": "v-bo", "name": "Bo"}],
    "voice": {"seconds": 1080, "expiresAt": "2027-01-14T12:00:00Z"},
    "maxPhraseSeconds": 15,
    "minPhraseSeconds": 0.3,
    "inputSampleRate": 16000,
    "outputSampleRate": 24000,
}


@pytest.fixture(autouse=True)
def _licence(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "config_path", lambda: tmp_path / "config.toml")
    config.update(license_key="SWAP-CLI-AAAA", machine_id="m" * 32)


def _client(handler) -> httpx.AsyncClient:  # type: ignore[no-untyped-def]
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


# ── list ──────────────────────────────────────────────────────────────────


async def test_list_parses_voices_wallet_and_limits() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"success": True, "data": LIST_DATA})

    async with _client(handler) as client:
        catalog = await voice_client.list_voices(client)

    assert seen["path"] == "/api/cli/voice/list"
    assert seen["body"] == {"licenseKey": "SWAP-CLI-AAAA", "machineId": "m" * 32}
    assert [v.name for v in catalog.voices] == ["Aria", "Bo"]
    assert catalog.wallet.seconds == 1080
    assert catalog.wallet.expires_at is not None
    assert catalog.max_phrase_seconds == 15
    assert catalog.min_phrase_seconds == 0.3
    assert (catalog.input_sample_rate, catalog.output_sample_rate) == (16000, 24000)


async def test_list_tolerates_missing_and_garbled_fields() -> None:
    data = {"voices": [{"voiceId": "x"}, {"name": "no id"}, "junk"], "maxPhraseSeconds": "abc"}
    catalog = voice_client.parse_catalog(data)
    assert catalog.voices == (VoiceOption("x", "x"),)
    assert catalog.wallet == VoiceWallet(0)
    assert catalog.max_phrase_seconds == 15.0
    assert catalog.output_sample_rate == 24000
    assert voice_client.parse_catalog({"maxPhraseSeconds": 999}).max_phrase_seconds == 60.0
    assert voice_client.parse_catalog({"voices": None}).voices == ()


async def test_list_error_keeps_the_server_code() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"success": False, "error": "license_revoked"})

    async with _client(handler) as client:
        with pytest.raises(CreditsError) as excinfo:
            await voice_client.list_voices(client)
    assert excinfo.value.code == "license_revoked"
    assert excinfo.value.status == 403
    assert str(excinfo.value) == license.explain("license_revoked")


async def test_a_server_without_the_voice_changer_says_so() -> None:
    # An older server has no voice routes: Next.js answers with its HTML 404 page.
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="<!DOCTYPE html><html>404</html>")

    async with _client(handler) as client:
        with pytest.raises(CreditsError) as excinfo:
            await voice_client.list_voices(client)
    assert excinfo.value.code == "voice_unsupported"
    assert "doesn't have the voice changer" in str(excinfo.value)


async def test_a_crashing_server_is_a_plain_try_again() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="")

    async with _client(handler) as client:
        with pytest.raises(CreditsError) as excinfo:
            await voice_client.list_voices(client)
    assert excinfo.value.code == "server_error"
    assert str(excinfo.value) == license.explain("server_error")


async def test_list_registers_a_new_device_then_retries(monkeypatch) -> None:
    calls = {"list": 0, "validate": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["list"] += 1
        if calls["list"] == 1:
            return httpx.Response(403, json={"success": False, "error": "machine_not_registered"})
        return httpx.Response(200, json={"success": True, "data": LIST_DATA})

    async def fake_validate(*, force_online: bool = False) -> license.LicenseStatus:
        calls["validate"] += 1
        return license.LicenseStatus(valid=True, reason="ok", mode="managed")

    monkeypatch.setattr(license, "validate", fake_validate)
    async with _client(handler) as client:
        catalog = await voice_client.list_voices(client)
    assert len(catalog.voices) == 2
    assert calls == {"list": 2, "validate": 1}


async def test_list_network_failure_is_reported() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route")

    async with _client(handler) as client:
        with pytest.raises(CreditsError) as excinfo:
            await voice_client.list_voices(client)
    assert excinfo.value.code == "network"


def test_catalog_find_by_id_then_name() -> None:
    catalog = VoiceCatalog(
        voices=(VoiceOption("v1", "Aria"), VoiceOption("v2", "Deep Bo")), wallet=VoiceWallet(5)
    )
    assert catalog.find("v2").name == "Deep Bo"  # type: ignore[union-attr]
    assert catalog.find("  deep bo ").voice_id == "v2"  # type: ignore[union-attr]
    assert catalog.find("nobody") is None
    assert catalog.find(None) is None


# ── convert ───────────────────────────────────────────────────────────────


async def _convert(server: VoiceServer, pcm: bytes = b"\x01\x00" * 4800, **kw):  # type: ignore[no-untyped-def]
    async with (
        server.client() as client,
        voice_client.convert_phrase(client, "v-aria", pcm, **kw) as stream,
    ):
        chunks = [chunk async for chunk in stream.chunks()]
    return stream, chunks


async def test_convert_sends_the_contract_body() -> None:
    server = VoiceServer([Reply()])
    pcm = np.arange(-50, 50, dtype="<i2").tobytes()
    await _convert(server, pcm, remove_noise=True)
    body = server.convert_requests[0]
    assert body["licenseKey"] == "SWAP-CLI-AAAA"
    assert body["machineId"] == "m" * 32
    assert body["voiceId"] == "v-aria"
    assert body["removeNoise"] is True
    assert base64.b64decode(body["pcm"]) == pcm


async def test_convert_request_has_a_content_length_and_is_not_chunked() -> None:
    """The server refuses a convert without Content-Length (411)."""
    seen: dict = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.update(request.headers)
        return httpx.Response(200, headers={"content-type": "application/octet-stream"},
                              content=b"\x00\x00")

    async with (
        _client(handler) as client,
        voice_client.convert_phrase(client, "v", b"\x00\x00" * 10) as stream,
    ):
        [c async for c in stream.chunks()]
    assert int(seen["content-length"]) > 0
    assert "transfer-encoding" not in seen


def test_a_maximum_length_phrase_fits_the_server_body_limit() -> None:
    """The server refuses bodies over ~650 KB (413). The segmenter's longest
    phrase (max 15 s minus its safety margin) must stay under that."""
    from swap_cli.voice_phrases import PhraseSegmenter, SegmenterConfig

    config = SegmenterConfig(max_phrase_s=15.0)
    samples = PhraseSegmenter(config)._max_frames * config.frame_samples
    body = json.dumps({
        "licenseKey": "SWAP-CLI-" + "X" * 40, "machineId": "m" * 32, "voiceId": "v" * 40,
        "pcm": base64.b64encode(b"\x00\x00" * samples).decode(), "removeNoise": False,
    })
    assert len(body.encode()) < 650_000


async def test_convert_streams_chunks_and_reads_the_headers() -> None:
    server = VoiceServer([Reply(samples=4800, chunks=4, seconds_left=1075,
                                expires_at="2027-01-14T12:00:00Z")])
    stream, chunks = await _convert(server)
    assert len(chunks) >= 3  # arrived in pieces, not one blob
    audio = np.frombuffer(b"".join(chunks), dtype="<i2")
    assert audio.size == 4800 and set(audio.tolist()) == {1000}
    assert stream.sample_rate == 24000
    assert stream.charged_seconds == 1
    assert stream.wallet is not None and stream.wallet.seconds == 1075
    assert stream.wallet.expires_at is not None


async def test_chunks_never_split_a_sample() -> None:
    server = VoiceServer([Reply(samples=10, odd_split=True)])
    _stream, chunks = await _convert(server)
    assert all(len(c) % 2 == 0 for c in chunks)
    assert np.frombuffer(b"".join(chunks), dtype="<i2").tolist() == [1000] * 10


async def test_missing_headers_fall_back_to_defaults() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "application/octet-stream"},
                              content=b"\x01\x00")

    async with (
        _client(handler) as client,
        voice_client.convert_phrase(client, "v", b"\x00\x00", default_rate=22050) as stream,
    ):
        [c async for c in stream.chunks()]
    assert stream.sample_rate == 22050
    assert stream.wallet is None
    assert stream.charged_seconds is None


async def test_empty_expiry_header_means_no_expiry() -> None:
    server = VoiceServer([Reply(seconds_left=30, expires_at="")])
    stream, _ = await _convert(server)
    assert stream.wallet == VoiceWallet(30, None)


@pytest.mark.parametrize(
    "status,code,kind",
    [
        (400, "invalid_input", Failure.SKIP),
        (403, "voice_not_assigned", Failure.STOP),
        (402, "insufficient_voice_credit", Failure.STOP),
        (402, "voice_credit_expired", Failure.STOP),
        (429, "rate_limited", Failure.SKIP),
        (429, "voice_busy", Failure.SKIP),
        (503, "voice_engine_busy", Failure.SKIP),
        (404, "voice_missing", Failure.STOP),
        (502, "voice_unavailable", Failure.STOP),
        (403, "license_revoked", Failure.STOP),
        (403, "license_expired", Failure.STOP),
        (403, "machine_not_registered", Failure.STOP),
        (500, "server_error", Failure.UNKNOWN),
        (418, "something_new", Failure.UNKNOWN),
    ],
)
async def test_every_error_code_is_raised_and_classified(status, code, kind) -> None:  # type: ignore[no-untyped-def]
    details = {"required": 4, "available": 1} if code == "insufficient_voice_credit" else None
    server = VoiceServer([Reply(status=status, error=code, details=details)])
    with pytest.raises(CreditsError) as excinfo:
        await _convert(server)
    err = excinfo.value
    assert err.code == code
    assert err.status == status
    assert err.details == details
    assert voice_client.failure_kind(code) is kind
    # Every voice code reads as English, not as the raw code.
    if code != "something_new":
        assert code not in str(err)


async def test_non_json_error_page_becomes_an_http_code() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, content=b"<html>Bad gateway</html>")

    async with _client(handler) as client:
        with pytest.raises(CreditsError) as excinfo:
            async with voice_client.convert_phrase(client, "v", b"\x00\x00"):
                pass
    assert excinfo.value.code == "http_502"
    assert voice_client.failure_kind("http_502") is Failure.UNKNOWN


async def test_a_json_200_is_not_played() -> None:
    async def failing(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"success": False, "error": "voice_unavailable"})

    async def odd(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"success": True, "data": {}})

    for handler, code in ((failing, "voice_unavailable"), (odd, "server_error")):
        async with _client(handler) as client:
            with pytest.raises(CreditsError) as excinfo:
                async with voice_client.convert_phrase(client, "v", b"\x00\x00"):
                    pass
        assert excinfo.value.code == code


async def test_network_failure_and_timeout_are_transient() -> None:
    server = VoiceServer([Reply(exc=httpx.ConnectError("down"))])
    with pytest.raises(CreditsError) as excinfo:
        await _convert(server)
    assert excinfo.value.code == "network"
    assert voice_client.failure_kind("network") is Failure.SKIP

    server = VoiceServer([Reply(exc=httpx.ReadTimeout("slow"))])
    with pytest.raises(CreditsError) as excinfo:
        await _convert(server)
    assert excinfo.value.code == "timeout"
    assert voice_client.failure_kind("timeout") is Failure.SKIP


async def test_a_drop_mid_stream_surfaces_as_a_network_error() -> None:
    async def body():  # type: ignore[no-untyped-def]
        yield b"\x01\x00\x01\x00"
        raise httpx.ReadError("connection reset")

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "application/octet-stream"},
                              content=body())

    got: list[bytes] = []
    async with _client(handler) as client:
        with pytest.raises(CreditsError) as excinfo:
            async with voice_client.convert_phrase(client, "v", b"\x00\x00") as stream:
                async for chunk in stream.chunks():
                    got.append(chunk)
    assert excinfo.value.code == "network"
    assert got == [b"\x01\x00\x01\x00"]


def test_make_client_pools_connections() -> None:
    client = voice_client.make_client()
    try:
        assert isinstance(client, httpx.AsyncClient)
    finally:
        import asyncio

        asyncio.run(client.aclose())


@pytest.mark.parametrize(
    "code,phrase",
    [
        ("insufficient_voice_credit", "redeem a voice voucher"),
        ("voice_credit_expired", "expired"),
        ("voice_not_assigned", "pick another voice"),
        ("no_voices_assigned", "contact support"),
        ("voice_missing", "contact support"),
        ("voice_engine_busy", "skipped"),
        ("app_update_required", "update the app"),
    ],
)
def test_new_codes_have_plain_english(code: str, phrase: str) -> None:
    assert phrase in license.explain(code)


def test_credits_error_keeps_status_and_details() -> None:
    err = credits.CreditsError("insufficient_voice_credit", status=402,
                               details={"required": 3, "available": 0})
    assert err.status == 402 and err.details == {"required": 3, "available": 0}
    assert credits.CreditsError("x").status is None


@pytest.mark.parametrize("header", ["1000000", "4000", "inf", "abc", "0"])
async def test_an_absurd_sample_rate_header_falls_back_to_the_catalog_rate(header: str) -> None:
    """Review #9: an out-of-range X-Voice-Sample-Rate must never reach the resampler."""
    server = VoiceServer([Reply(headers={"x-voice-sample-rate": header})])
    stream, _ = await _convert(server, default_rate=22050)
    assert stream.sample_rate == 22050


async def test_a_sensible_sample_rate_header_is_used() -> None:
    server = VoiceServer([Reply(rate=44100)])
    stream, _ = await _convert(server)
    assert stream.sample_rate == 44100
