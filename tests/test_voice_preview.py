"""Free voice samples: the /voice/preview client, MP3 decoding, the cache and
the speakers-only player. HTTP is mocked with httpx.MockTransport."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import httpx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from voice_fakes import FakeAudio, Player  # noqa: E402

from swap_cli import config, license, voice_client, voice_preview  # noqa: E402
from swap_cli.credits import CreditsError  # noqa: E402
from swap_cli.voice_preview import PreviewCache, PreviewError, PreviewPlayer  # noqa: E402

MP3_HEADER = b"ID3\x04\x00\x00\x00\x00\x00\x00"


@pytest.fixture(autouse=True)
def _licence(monkeypatch, tmp_path):  # type: ignore[no-untyped-def]
    monkeypatch.setattr(config, "config_path", lambda: tmp_path / "config.toml")
    config.update(license_key="SWAP-CLI-AAAA", machine_id="m" * 32)


def _client(handler) -> httpx.AsyncClient:  # type: ignore[no-untyped-def]
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def _fetch(handler, voice_id: str = "lib-roger") -> bytes:  # type: ignore[no-untyped-def]
    async with _client(handler) as client:
        return await voice_client.fetch_preview(voice_id, client)


# ── the preview client ────────────────────────────────────────────────────


async def test_a_sample_is_fetched_with_licence_auth() -> None:
    seen: dict = {}
    body = MP3_HEADER + b"\xff" * 500

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["json"] = json.loads(request.content)
        return httpx.Response(200, headers={"content-type": "audio/mpeg"}, content=body)

    assert await _fetch(handler) == body
    assert seen["path"] == "/api/cli/voice/preview"
    assert seen["json"] == {"licenseKey": "SWAP-CLI-AAAA", "machineId": "m" * 32,
                            "voiceId": "lib-roger"}


@pytest.mark.parametrize(
    "status,code",
    [(404, "no_preview"), (403, "voice_not_assigned"), (502, "voice_unavailable"),
     (429, "rate_limited"), (403, "license_revoked"), (403, "machine_not_registered")],
)
async def test_every_error_code_is_raised_in_english(status: int, code: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"success": False, "error": code})

    with pytest.raises(CreditsError) as excinfo:
        await _fetch(handler)
    assert excinfo.value.code == code and excinfo.value.status == status
    assert str(excinfo.value) == license.explain(code) and code not in str(excinfo.value)


async def test_a_declared_size_over_two_megabytes_is_refused() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "audio/mpeg",
                                            "content-length": str(3 * 1024 * 1024)},
                              content=b"\x00")

    with pytest.raises(CreditsError) as excinfo:
        await _fetch(handler)
    assert excinfo.value.code == "preview_too_large"


async def test_a_streamed_body_over_two_megabytes_is_cut_off() -> None:
    sent = {"bytes": 0}

    async def body():  # type: ignore[no-untyped-def]
        for _ in range(10):  # 10 x 300 KB, no Content-Length
            sent["bytes"] += 300_000
            yield b"\x00" * 300_000

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "audio/mpeg"}, content=body())

    with pytest.raises(CreditsError) as excinfo:
        await _fetch(handler)
    assert excinfo.value.code == "preview_too_large"
    assert sent["bytes"] < 3_000_000  # stopped reading, didn't take it all


async def test_exactly_two_megabytes_is_fine() -> None:
    data = b"\x01" * voice_client.MAX_PREVIEW_BYTES

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "audio/mpeg"}, content=data)

    assert len(await _fetch(handler)) == voice_client.MAX_PREVIEW_BYTES


@pytest.mark.parametrize(
    "ctype,content,code",
    [
        ("text/html", b"<html>proxy error</html>", "server_error"),
        ("application/json", json.dumps({"success": False, "error": "voice_unavailable"}).encode(),
         "voice_unavailable"),
        ("", b"\x00\x01", "server_error"),
    ],
)
async def test_a_reply_that_is_not_audio_is_an_error(ctype: str, content: bytes, code: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": ctype}, content=content)

    with pytest.raises(CreditsError) as excinfo:
        await _fetch(handler)
    assert excinfo.value.code == code


async def test_audio_with_parameters_in_the_content_type_is_accepted() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "Audio/MPEG; charset=binary"},
                              content=b"\x02\x03")

    assert await _fetch(handler) == b"\x02\x03"


async def test_connection_trouble_is_reported() -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route")

    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    for handler, code in ((down, "network"), (slow, "timeout")):
        with pytest.raises(CreditsError) as excinfo:
            await _fetch(handler)
        assert excinfo.value.code == code


async def test_without_a_client_one_is_made_and_closed(monkeypatch) -> None:
    real = httpx.AsyncClient
    made: list[httpx.AsyncClient] = []

    def factory(*a, **k):  # type: ignore[no-untyped-def]
        client = real(*a, **{**k, "transport": httpx.MockTransport(
            lambda r: httpx.Response(200, headers={"content-type": "audio/mpeg"}, content=b"ok"))})
        made.append(client)
        return client

    monkeypatch.setattr(httpx, "AsyncClient", factory)
    assert await voice_client.fetch_preview("lib-roger") == b"ok"
    assert made and made[0].is_closed


# ── decoding ──────────────────────────────────────────────────────────────


@pytest.fixture
def real_av(monkeypatch):  # type: ignore[no-untyped-def]
    """Some tests stub `av` for the video stack; decoding needs the real one."""
    current = sys.modules.get("av")
    if current is not None and not hasattr(current, "open"):
        monkeypatch.delitem(sys.modules, "av")
    av = pytest.importorskip("av")
    if not hasattr(av, "open"):
        pytest.skip("PyAV isn't available")
    return av


def _make_mp3(av, seconds: float = 0.5, rate: int = 22050) -> bytes:  # type: ignore[no-untyped-def]
    buf = io.BytesIO()
    try:
        with av.open(buf, mode="w", format="mp3") as out:
            stream = out.add_stream("mp3", rate=rate)
            stream.layout = "mono"
            stream.format = "fltp"
            t = np.arange(int(seconds * rate)) / rate
            pcm = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
            size = stream.codec_context.frame_size or 1152
            for i in range(0, len(pcm), size):
                frame = av.AudioFrame.from_ndarray(pcm[i : i + size].reshape(1, -1),
                                                   format="fltp", layout="mono")
                frame.sample_rate = rate
                for packet in stream.encode(frame):
                    out.mux(packet)
            for packet in stream.encode(None):
                out.mux(packet)
    except Exception as err:  # no MP3 encoder in this PyAV build
        pytest.skip(f"can't encode MP3 here: {err}")
    return buf.getvalue()


def test_an_mp3_sample_decodes_to_mono_16_bit(real_av) -> None:  # type: ignore[no-untyped-def]
    data = _make_mp3(real_av)
    pcm, rate = voice_preview.decode_mp3(data)
    assert rate == 22050
    assert pcm.dtype == np.int16 and pcm.ndim == 1
    assert abs(len(pcm) - 0.5 * rate) < 0.1 * rate
    assert 8000 < int(np.abs(pcm).max()) < 11000  # the 0.3 full-scale tone


def test_something_that_is_not_mp3_is_a_clear_error(real_av) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(PreviewError, match="couldn't read the voice sample"):
        voice_preview.decode_mp3(b"<html>not audio</html>" * 20)


# ── the cache ─────────────────────────────────────────────────────────────


def test_cache_keeps_samples_in_memory_and_on_disk(tmp_path) -> None:  # type: ignore[no-untyped-def]
    first = PreviewCache(tmp_path)
    assert first.get("lib-roger") is None
    first.put("lib-roger", b"mp3-bytes")
    assert first.get("lib-roger") == b"mp3-bytes"
    second = PreviewCache(tmp_path)  # a later run of the app
    assert second.get("lib-roger") == b"mp3-bytes"


def test_cache_file_names_never_come_from_the_voice_id(tmp_path) -> None:  # type: ignore[no-untyped-def]
    cache = PreviewCache(tmp_path / "previews")
    cache.put("../../etc/evil", b"x")
    files = list((tmp_path / "previews").iterdir())
    assert len(files) == 1 and files[0].parent == tmp_path / "previews"
    assert files[0].suffix == ".mp3" and "evil" not in files[0].name


def test_old_disk_samples_are_fetched_again(tmp_path) -> None:  # type: ignore[no-untyped-def]
    PreviewCache(tmp_path).put("v", b"old")
    assert PreviewCache(tmp_path, max_age_s=-1).get("v") is None


def test_memory_cache_is_bounded(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(voice_preview, "MEMORY_ITEMS", 3)
    cache = PreviewCache(None)
    for i in range(5):
        cache.put(f"v{i}", b"x")
    assert cache.get("v0") is None and cache.get("v4") == b"x"


def test_an_unwritable_folder_only_loses_the_disk_cache(tmp_path) -> None:  # type: ignore[no-untyped-def]
    blocker = tmp_path / "file"
    blocker.write_text("not a folder")
    cache = PreviewCache(blocker / "previews")
    cache.put("v", b"x")  # must not raise
    assert cache.get("v") == b"x"


async def test_a_second_listen_does_not_download_again(monkeypatch, tmp_path) -> None:  # type: ignore[no-untyped-def]
    calls: list[str] = []

    async def fake_fetch(voice_id, client=None):  # type: ignore[no-untyped-def]
        calls.append(voice_id)
        return b"mp3"

    monkeypatch.setattr(voice_client, "fetch_preview", fake_fetch)
    cache = PreviewCache(tmp_path)
    assert await voice_preview.load_preview("lib-roger", cache=cache) == b"mp3"
    assert await voice_preview.load_preview("lib-roger", cache=cache) == b"mp3"
    assert calls == ["lib-roger"]


def test_default_cache_lives_in_the_app_data_folder(monkeypatch, tmp_path) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(voice_preview, "_default_cache", None)
    monkeypatch.setattr(voice_preview, "user_data_dir", lambda app: str(tmp_path / app))
    cache = voice_preview.default_cache()
    assert cache is voice_preview.default_cache()
    assert cache._directory == tmp_path / "swap-cli" / "voice-previews"


# ── the player: default speakers only ─────────────────────────────────────


def test_a_sample_plays_on_the_default_speakers_and_finishes() -> None:
    audio = FakeAudio(output_rates=(48_000,))
    player = PreviewPlayer(audio)
    pcm = np.full(2205, 1000, np.int16)  # 0.1 s at 22.05 kHz
    player.play(pcm, 22050)
    out = audio.output
    assert out.kwargs["device"] is None  # the default output, never the cable index
    assert out.samplerate == 48_000 and out.started
    assert player.playing
    drain = Player(out, frames=2400)
    for _ in range(4):
        drain.pump()
    assert not player.playing
    played = drain.nonzero()
    assert 4700 < len(played) < 4810  # resampled to the device's rate
    player.stop()
    assert out.closed


def test_playing_another_sample_stops_the_first() -> None:
    audio = FakeAudio()
    player = PreviewPlayer(audio)
    player.play(np.ones(1000, np.int16), 24_000)
    first = audio.output
    player.play(np.ones(1000, np.int16), 24_000)
    assert first.closed and audio.output is not first


def test_a_sample_never_plays_into_the_virtual_cable(monkeypatch) -> None:
    from swap_cli import voice_router

    monkeypatch.setattr(voice_router.sys, "platform", "win32")
    audio = FakeAudio()
    audio.query_devices = lambda device=None, kind=None: {  # type: ignore[method-assign]
        "name": "CABLE Input (VB-Audio Virtual Cable)", "default_samplerate": 48000}
    with pytest.raises(PreviewError, match="virtual cable"):
        PreviewPlayer(audio).play(np.ones(10, np.int16), 24_000)
    assert audio.outputs == []


def test_no_usable_speakers_is_a_clear_error() -> None:
    with pytest.raises(PreviewError, match="couldn't open your speakers"):
        PreviewPlayer(FakeAudio(broken_output=True)).play(np.ones(10, np.int16), 24_000)


def test_a_dead_device_does_not_keep_playing_forever(monkeypatch) -> None:
    monkeypatch.setattr(voice_preview, "FINISH_GRACE_S", -1.0)
    player = PreviewPlayer(FakeAudio())
    player.play(np.ones(24_000, np.int16), 24_000)  # nobody drains it
    assert not player.playing
    player.wait(timeout=0.1)
    player.stop()
    player.stop()  # twice is fine
