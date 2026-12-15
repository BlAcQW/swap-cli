"""CLI: `swap voices list`, `swap voice`, `swap balance`, `swap redeem`."""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def _install_stubs() -> None:
    """`swap_cli.cli` imports runtime → camera → aiortc/cv2/av at load; stub
    them like test_cli_setup so the CLI surface runs without the media stack."""
    import types
    from unittest.mock import MagicMock

    for name, attrs in (
        ("cv2", {"VideoWriter_fourcc": MagicMock(), "VideoWriter": MagicMock()}),
        ("av", {}),
        ("aiortc", {"VideoStreamTrack": type("X", (object,), {})}),
        ("decart", {"DecartClient": MagicMock(), "models": MagicMock()}),
        ("decart.realtime", {"RealtimeClient": MagicMock(), "RealtimeConnectOptions": MagicMock()}),
        ("decart.types", {"ModelState": MagicMock(), "Prompt": MagicMock()}),
    ):
        if name not in sys.modules:
            module = types.ModuleType(name)
            for key, value in attrs.items():
                setattr(module, key, value)
            sys.modules[name] = module


_install_stubs()

from typer.testing import CliRunner  # noqa: E402

from swap_cli import config, credits, license, voice_client, voice_router  # noqa: E402
from swap_cli.cli import app  # noqa: E402
from swap_cli.voice_client import VoiceCatalog, VoiceOption  # noqa: E402
from swap_cli.voice_wallet import VoiceWallet  # noqa: E402

EXPIRY = datetime(2027, 1, 14, 12, tzinfo=UTC)
CATALOG = VoiceCatalog(
    voices=(VoiceOption("v-aria", "Aria"), VoiceOption("v-bo", "Bo")),
    wallet=VoiceWallet(1080, EXPIRY),
)


@pytest.fixture(autouse=True)
def _setup(monkeypatch, tmp_path):  # type: ignore[no-untyped-def]
    monkeypatch.setattr(config, "config_path", lambda: tmp_path / "config.toml")
    config.update(license_key="SWAP-CLI-AAAA")

    async def _valid(*, force_online: bool = False) -> license.LicenseStatus:
        return license.LicenseStatus(valid=True, reason="ok", mode="managed")

    monkeypatch.setattr(license, "validate", _valid)


def _catalog(monkeypatch, catalog=CATALOG, error=None):  # type: ignore[no-untyped-def]
    async def _list(client=None):  # type: ignore[no-untyped-def]
        if error is not None:
            raise error
        return catalog

    monkeypatch.setattr(voice_client, "list_voices", _list)


def _run(*args: str):  # type: ignore[no-untyped-def]
    return CliRunner().invoke(app, list(args))


# ── swap voices list ──────────────────────────────────────────────────────


def test_voices_list_shows_names_and_voice_minutes(monkeypatch) -> None:
    _catalog(monkeypatch)
    result = _run("voices", "list")
    assert result.exit_code == 0, result.output
    assert "Aria" in result.output and "Bo" in result.output
    assert "Voice: 18 min left · expires 14 Jan" in result.output
    assert "v-aria" not in result.output  # ids aren't for people


def test_voices_list_with_no_voice_assigned_points_at_support(monkeypatch) -> None:
    _catalog(monkeypatch, VoiceCatalog(voices=(), wallet=VoiceWallet(0)))
    result = _run("voices", "list")
    assert result.exit_code == 0
    assert "contact support" in result.output


def test_voices_list_error_is_reported(monkeypatch) -> None:
    _catalog(monkeypatch, error=credits.CreditsError("license_revoked"))
    result = _run("voices", "list")
    assert result.exit_code == 1
    assert "revoked" in result.output


def test_old_rvc_commands_are_gone() -> None:
    for old in ("install", "add", "remove", "add-rvc", "catalog", "download", "engine", "fast"):
        assert _run("voices", old).exit_code != 0


def test_voices_devices_marks_the_virtual_cable(monkeypatch) -> None:
    devices = (
        [{"index": 0, "name": "Microsoft Sound Mapper - Input", "default_samplerate": 44100,
          "max_input_channels": 2},
         {"index": 1, "name": "Microphone (USB)", "default_samplerate": 48000,
          "max_input_channels": 1}],
        [{"index": 5, "name": "CABLE Input (VB-Audio)", "default_samplerate": 48000,
          "max_output_channels": 2}],
    )
    monkeypatch.setattr(voice_router, "list_audio_devices", lambda: devices)
    monkeypatch.setattr(voice_router.sys, "platform", "win32")
    result = _run("voices", "devices")
    assert result.exit_code == 0
    assert "virtual cable" in result.output and "shim" in result.output


# ── swap voice ────────────────────────────────────────────────────────────


class _FakeTrack:
    instances: ClassVar[list[_FakeTrack]] = []

    def __init__(self, opts, catalog=None) -> None:  # type: ignore[no-untyped-def]
        self.opts = opts
        self.catalog = catalog
        self.wallet = VoiceWallet(1000, EXPIRY)
        self.stopped = False
        _FakeTrack.instances.append(self)

    def start(self, on_status=None, on_wallet=None) -> None:  # type: ignore[no-untyped-def]
        on_status("Voice on · Aria")

    async def wait(self) -> None:
        return None

    async def stop(self) -> None:
        self.stopped = True


@pytest.fixture
def fake_track(monkeypatch):  # type: ignore[no-untyped-def]
    from swap_cli import voice_track

    _FakeTrack.instances = []
    monkeypatch.setattr(voice_track, "VoiceTrack", _FakeTrack)
    return _FakeTrack


def test_voice_runs_with_the_named_voice_and_devices(monkeypatch, fake_track) -> None:  # type: ignore[no-untyped-def]
    _catalog(monkeypatch)
    monkeypatch.setattr(voice_router, "resolve_voice_devices", lambda mic, out: (mic, 9))
    result = _run("voice", "--voice", "aria", "--mic", "2", "--remove-noise")
    assert result.exit_code == 0, result.output
    track = fake_track.instances[0]
    assert track.opts.voice_id == "v-aria" and track.opts.voice_name == "Aria"
    assert (track.opts.microphone_device, track.opts.output_device) == (2, 9)
    assert track.opts.remove_noise is True
    assert track.catalog is CATALOG and track.stopped
    assert "Voice on · Aria" in result.output


def test_voice_uses_the_saved_noise_setting(monkeypatch, fake_track) -> None:  # type: ignore[no-untyped-def]
    config.update(voice_remove_noise=True)
    _catalog(monkeypatch)
    monkeypatch.setattr(voice_router, "resolve_voice_devices", lambda mic, out: (None, 3))
    assert _run("voice", "-v", "Bo").exit_code == 0
    assert fake_track.instances[0].opts.remove_noise is True


def test_voice_refuses_an_unknown_name(monkeypatch, fake_track) -> None:  # type: ignore[no-untyped-def]
    _catalog(monkeypatch)
    result = _run("voice", "--voice", "Nobody")
    assert result.exit_code == 1
    assert "Aria, Bo" in result.output
    assert fake_track.instances == []


def test_voice_refuses_without_minutes(monkeypatch, fake_track) -> None:  # type: ignore[no-untyped-def]
    _catalog(monkeypatch, VoiceCatalog(voices=CATALOG.voices, wallet=VoiceWallet(0)))
    result = _run("voice", "--voice", "Aria")
    assert result.exit_code == 1
    assert "redeem a voice voucher" in result.output


def test_voice_refuses_without_a_virtual_cable(monkeypatch, fake_track) -> None:  # type: ignore[no-untyped-def]
    _catalog(monkeypatch)
    monkeypatch.setattr(voice_router, "resolve_voice_devices", lambda mic, out: (None, None))
    result = _run("voice", "--voice", "Aria")
    assert result.exit_code == 1
    assert "virtual audio cable" in result.output


def test_voice_refuses_an_invalid_licence(monkeypatch, fake_track) -> None:  # type: ignore[no-untyped-def]
    async def _revoked(*, force_online: bool = False) -> license.LicenseStatus:
        return license.LicenseStatus(valid=False, reason="license_revoked")

    monkeypatch.setattr(license, "validate", _revoked)
    result = _run("voice", "--voice", "Aria")
    assert result.exit_code == 3
    assert "revoked" in result.output


def test_voice_offline_licence_check(monkeypatch, fake_track) -> None:  # type: ignore[no-untyped-def]
    async def _offline(*, force_online: bool = False) -> license.LicenseStatus:
        raise license.LicenseError("unreachable")

    monkeypatch.setattr(license, "validate", _offline)
    assert _run("voice", "--voice", "Aria").exit_code == 3


# ── balance + redeem ──────────────────────────────────────────────────────


def test_balance_shows_both_wallets(monkeypatch) -> None:
    async def _balance() -> credits.Balance:
        return credits.Balance(240, 1.0, 240, VoiceWallet(1080, EXPIRY))

    monkeypatch.setattr(credits, "balance", _balance)
    result = _run("balance")
    assert result.exit_code == 0
    assert "Video: 4m 00s left" in result.output
    assert "Voice: 18 min left · expires 14 Jan" in result.output


def test_balance_error(monkeypatch) -> None:
    async def _balance() -> credits.Balance:
        raise credits.CreditsError("network", "Couldn't reach the credit server: down")

    monkeypatch.setattr(credits, "balance", _balance)
    result = _run("balance")
    assert result.exit_code == 1 and "Couldn't reach" in result.output


def test_redeem_says_which_wallet_was_topped_up(monkeypatch) -> None:
    async def _redeem(code: str) -> credits.Redemption:
        return credits.Redemption(
            "voice", 1200, credits.Balance(240, 1.0, 240, VoiceWallet(1200, EXPIRY))
        )

    monkeypatch.setattr(credits, "redeem", _redeem)
    result = _run("redeem", "SWAP-CR-VOICE")
    assert result.exit_code == 0, result.output
    assert "Added 20 min of voice." in result.output
    assert "Video: 4m 00s left" in result.output
    assert "Voice: 20 min left · expires 14 Jan" in result.output


def test_redeem_error(monkeypatch) -> None:
    async def _redeem(code: str) -> credits.Redemption:
        raise credits.CreditsError("app_update_required")

    monkeypatch.setattr(credits, "redeem", _redeem)
    result = _run("redeem", "SWAP-CR-VOICE")
    assert result.exit_code == 1 and "update the app" in result.output


# ── swap gui sync flags ───────────────────────────────────────────────────


@pytest.fixture
def no_window(monkeypatch):  # type: ignore[no-untyped-def]
    import types

    launched: list[bool] = []
    fake = types.ModuleType("swap_cli.gui")
    fake.launch = lambda voice_only=False: launched.append(voice_only)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "swap_cli.gui", fake)
    return launched


def test_gui_sync_flags_are_saved(no_window) -> None:  # type: ignore[no-untyped-def]
    result = _run("gui", "--no-voice-sync", "--voice-sync-delay", "30")
    assert result.exit_code == 0, result.output
    cfg = config.load()
    assert cfg.voice_sync is False and cfg.voice_sync_delay == 10.0  # clamped
    assert no_window == [False]


def test_gui_without_sync_flags_changes_nothing(no_window) -> None:  # type: ignore[no-untyped-def]
    config.update(voice_sync=False, voice_sync_delay=6.0)
    assert _run("gui", "--voice").exit_code == 0
    cfg = config.load()
    assert cfg.voice_sync is False and cfg.voice_sync_delay == 6.0
    assert no_window == [True]


# ── the voice library ─────────────────────────────────────────────────────

LIBRARY = VoiceCatalog(
    voices=(
        VoiceOption("own-ama", "Ama"),
        VoiceOption("lib-roger", "Roger", "library",
                    "American · male · middle-aged · Laid-back, casual", True),
        VoiceOption("lib-sarah", "Sarah", "library", "British · female", False),
    ),
    wallet=VoiceWallet(0),
)


def test_voices_list_shows_own_voices_then_the_library(monkeypatch) -> None:
    _catalog(monkeypatch, LIBRARY)
    result = _run("voices", "list")
    assert result.exit_code == 0, result.output
    out = result.output
    assert out.index("Your voices") < out.index("★ Ama") < out.index("Library")
    assert out.index("Library") < out.index("Roger") < out.index("Sarah")
    assert "American · male · middle-aged · Laid-back, casual" in out
    assert "swap voices listen" in out and "custom voice" in out


def test_voices_list_without_own_voices_shows_only_the_library(monkeypatch) -> None:
    _catalog(monkeypatch, VoiceCatalog(voices=LIBRARY.voices[1:], wallet=VoiceWallet(0)))
    out = _run("voices", "list").output
    assert "Your voices" not in out and "Library" in out
    assert "contact support" not in out


class _FakePreviewPlayer:
    instances: ClassVar[list[_FakePreviewPlayer]] = []

    def __init__(self) -> None:
        self.played: list[int] = []
        self.stopped = False
        _FakePreviewPlayer.instances.append(self)

    def play(self, pcm, rate) -> None:  # type: ignore[no-untyped-def]
        self.played.append(rate)

    def wait(self, timeout=None) -> None:  # type: ignore[no-untyped-def]
        return None

    def stop(self) -> None:
        self.stopped = True


@pytest.fixture
def fake_preview(monkeypatch):  # type: ignore[no-untyped-def]
    import numpy as np

    from swap_cli import voice_preview

    fetched: list[str] = []

    async def _load(voice_id, **kw):  # type: ignore[no-untyped-def]
        fetched.append(voice_id)
        return b"mp3"

    _FakePreviewPlayer.instances = []
    monkeypatch.setattr(voice_preview, "load_preview", _load)
    monkeypatch.setattr(voice_preview, "decode_mp3", lambda data: (np.zeros(10, np.int16), 22050))
    monkeypatch.setattr(voice_preview, "PreviewPlayer", _FakePreviewPlayer)
    return fetched


def test_listen_plays_a_library_sample_on_the_speakers(monkeypatch, fake_preview) -> None:  # type: ignore[no-untyped-def]
    _catalog(monkeypatch, LIBRARY)  # note: 0 voice minutes
    result = _run("voices", "listen", "roger")
    assert result.exit_code == 0, result.output
    assert fake_preview == ["lib-roger"]
    player = _FakePreviewPlayer.instances[0]
    assert player.played == [22050] and player.stopped
    assert "Roger" in result.output


@pytest.mark.parametrize(
    "name,message",
    [("Ama", "your own voice"), ("Sarah", "no sample"), ("Nobody", "No voice called")],
)
def test_listen_refuses_what_has_no_sample(monkeypatch, fake_preview, name, message) -> None:  # type: ignore[no-untyped-def]
    _catalog(monkeypatch, LIBRARY)
    result = _run("voices", "listen", name)
    assert result.exit_code == 1
    assert message in result.output
    assert fake_preview == []


def test_listen_reports_a_server_refusal(monkeypatch, fake_preview) -> None:  # type: ignore[no-untyped-def]
    from swap_cli import voice_preview

    async def _refused(voice_id, **kw):  # type: ignore[no-untyped-def]
        raise credits.CreditsError("no_preview")

    _catalog(monkeypatch, LIBRARY)
    monkeypatch.setattr(voice_preview, "load_preview", _refused)
    result = _run("voices", "listen", "Roger")
    assert result.exit_code == 1
    assert "has no sample to play" in result.output
