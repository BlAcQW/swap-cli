"""Voice settings in config.toml, including files written by the old
local-voice-cloning versions (voice_engine / voice_fast keys)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from swap_cli import config  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(config, "config_path", lambda: tmp_path / "config.toml")
    return tmp_path


def test_old_rvc_config_loads_and_keeps_the_voice_choices(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text(
        'license_key = "SWAP-CLI-OLD"\n'
        "voice_enabled = true\n"
        'last_voice_id = "rvc-soft-asmr"\n'
        "last_microphone = 2\n"
        "last_voice_output = 9\n"
        'voice_engine = "rvc"\n'
        "voice_fast = true\n"
        'some_future_key = "whatever"\n',
        encoding="utf-8",
    )
    cfg = config.load()
    assert cfg.license_key == "SWAP-CLI-OLD"
    assert cfg.voice_enabled is True
    assert cfg.last_voice_id == "rvc-soft-asmr"  # harmless: not in the server list → first voice
    assert (cfg.last_microphone, cfg.last_voice_output) == (2, 9)
    assert cfg.voice_remove_noise is False
    assert not hasattr(cfg, "voice_engine") and not hasattr(cfg, "voice_fast")


def test_saving_drops_the_old_keys(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text(
        'license_key = "SWAP-CLI-OLD"\nvoice_engine = "rvc"\nvoice_fast = true\n',
        encoding="utf-8",
    )
    config.update(voice_enabled=True)
    text = (tmp_path / "config.toml").read_text("utf-8")
    assert "voice_engine" not in text and "voice_fast" not in text
    assert config.load().license_key == "SWAP-CLI-OLD"


def test_remove_noise_round_trips_and_defaults_off(tmp_path: Path) -> None:
    assert config.load().voice_remove_noise is False
    config.update(voice_remove_noise=True)
    assert "voice_remove_noise = true" in (tmp_path / "config.toml").read_text("utf-8")
    assert config.load().voice_remove_noise is True
    config.update(voice_remove_noise=False)
    assert "voice_remove_noise" not in (tmp_path / "config.toml").read_text("utf-8")
    assert config.load().voice_remove_noise is False


def test_a_non_boolean_remove_noise_value_is_off(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text('voice_remove_noise = "yes"\n', encoding="utf-8")
    assert config.load().voice_remove_noise is False


def test_server_voice_ids_round_trip() -> None:
    config.update(last_voice_id="21m00Tcm4TlvDq8ikWAM", voice_enabled=True)
    cfg = config.load()
    assert cfg.last_voice_id == "21m00Tcm4TlvDq8ikWAM" and cfg.voice_enabled


# ── voice/video sync settings ─────────────────────────────────────────────


def test_sync_defaults_on_with_five_seconds_and_no_offset() -> None:
    cfg = config.load()
    assert cfg.voice_sync is True
    assert cfg.voice_sync_delay == 5.0
    assert cfg.voice_sync_offset == 0.0


@pytest.mark.parametrize(
    "value,expected",
    [(5.0, 5.0), (2.0, 2.0), (10, 10.0), (0.5, 2.0), (30, 10.0), (-1, 2.0),
     ("7", 5.0), (None, 5.0), (True, 5.0), (float("nan"), 5.0)],
)
def test_sync_delay_is_clamped(value: object, expected: float) -> None:
    assert config.clamp_sync_delay(value) == expected


@pytest.mark.parametrize(
    "value,expected",
    [(0.0, 0.0), (0.7, 0.7), (-1.5, -1.5), (2.0, 1.5), (-9, -1.5), ("x", 0.0), (False, 0.0)],
)
def test_sync_offset_is_clamped(value: object, expected: float) -> None:
    assert config.clamp_sync_offset(value) == expected


def test_sync_settings_round_trip_and_only_non_defaults_are_written(tmp_path: Path) -> None:
    config.update(license_key="SWAP-CLI-A")
    text = (tmp_path / "config.toml").read_text("utf-8")
    assert "voice_sync" not in text  # all defaults → nothing written
    config.update(voice_sync=False, voice_sync_delay=7.5, voice_sync_offset=-0.4)
    text = (tmp_path / "config.toml").read_text("utf-8")
    assert "voice_sync = false" in text and "voice_sync_delay = 7.5" in text
    cfg = config.load()
    assert (cfg.voice_sync, cfg.voice_sync_delay, cfg.voice_sync_offset) == (False, 7.5, -0.4)


def test_out_of_range_values_in_the_file_are_clamped_on_load_and_save(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text(
        "voice_sync_delay = 60\nvoice_sync_offset = -4.0\nvoice_sync = \"maybe\"\n",
        encoding="utf-8",
    )
    cfg = config.load()
    assert cfg.voice_sync_delay == 10.0 and cfg.voice_sync_offset == -1.5
    assert cfg.voice_sync is True  # only an explicit false turns it off
    config.update(voice_sync_delay=99.0)
    assert "voice_sync_delay = 10.0" in (tmp_path / "config.toml").read_text("utf-8")
