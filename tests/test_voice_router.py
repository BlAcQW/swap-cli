"""Tests for voice_router device picking (Sprint 14i).

Sprint 14i added a deny list for Windows compatibility shim devices
('Microsoft Sound Mapper - Input', 'Primary Sound', 'Stereo Mix') that
return silent audio. pick_input_device should skip those when
auto-picking.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def test_is_shim_recognises_sound_mapper() -> None:
    from swap_cli import voice_router

    assert voice_router.is_shim_input_device("Microsoft Sound Mapper - Input")
    assert voice_router.is_shim_input_device("Primary Sound Capture Driver")
    assert voice_router.is_shim_input_device("Stereo Mix (Realtek)")
    assert not voice_router.is_shim_input_device("Microphone Array (Intel® Smart Sound)")
    assert not voice_router.is_shim_input_device("Microphone (Realtek HD Audio)")


def test_pick_input_skips_shim(monkeypatch) -> None:
    """When the first device is a shim, auto-pick must skip it."""
    from swap_cli import voice_router

    fake = (
        [
            {"index": 0, "name": "Microsoft Sound Mapper - Input"},
            {"index": 2, "name": "Microphone Array (Intel)"},
        ],
        [],
    )
    monkeypatch.setattr(voice_router, "list_audio_devices", lambda: fake)

    pick = voice_router.pick_input_device()
    assert pick is not None
    assert pick["index"] == 2
    assert "Microphone Array" in pick["name"]


def test_pick_input_honors_explicit_preferred_even_if_shim(monkeypatch) -> None:
    """If the user explicitly asks for the shim, give it to them — they
    might be debugging or have a weird setup."""
    from swap_cli import voice_router

    fake = (
        [
            {"index": 0, "name": "Microsoft Sound Mapper - Input"},
            {"index": 2, "name": "Microphone Array (Intel)"},
        ],
        [],
    )
    monkeypatch.setattr(voice_router, "list_audio_devices", lambda: fake)

    pick = voice_router.pick_input_device(preferred_index=0)
    assert pick is not None
    assert pick["index"] == 0  # explicit pick respected


def test_pick_input_falls_back_to_shim_when_only_choice(monkeypatch) -> None:
    """If every device is a shim, return the first one — better silent
    audio than crashing with no input device."""
    from swap_cli import voice_router

    fake = (
        [
            {"index": 0, "name": "Microsoft Sound Mapper - Input"},
            {"index": 1, "name": "Primary Sound Capture Driver"},
        ],
        [],
    )
    monkeypatch.setattr(voice_router, "list_audio_devices", lambda: fake)

    pick = voice_router.pick_input_device()
    assert pick is not None
    assert pick["index"] == 0  # last-resort fallback


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


# ── never use the virtual cable as the microphone ─────────────────────────


def _devices(*names: str) -> tuple[list[dict], list[dict]]:
    return [{"index": i, "name": n, "max_input_channels": 2} for i, n in enumerate(names)], []


def test_pick_input_never_picks_the_virtual_cable(monkeypatch) -> None:
    from swap_cli import voice_router

    fake = _devices("CABLE Output (VB-Audio Virtual Cable)", "Microphone (Realtek(R) Audio)")
    monkeypatch.setattr(voice_router, "list_audio_devices", lambda: fake)
    monkeypatch.setattr(voice_router, "default_input_index", lambda: None)
    assert voice_router.pick_input_device()["index"] == 1


def test_pick_input_prefers_windows_default_microphone(monkeypatch) -> None:
    from swap_cli import voice_router

    fake = _devices("Microphone (Webcam C920)", "Headset Microphone (Jabra)")
    monkeypatch.setattr(voice_router, "list_audio_devices", lambda: fake)
    monkeypatch.setattr(voice_router, "default_input_index", lambda: 1)
    assert voice_router.pick_input_device()["index"] == 1


def test_pick_input_ignores_a_default_that_is_the_cable(monkeypatch) -> None:
    from swap_cli import voice_router

    fake = _devices("Microphone (Realtek(R) Audio)", "CABLE Output (VB-Audio Virtual Cable)")
    monkeypatch.setattr(voice_router, "list_audio_devices", lambda: fake)
    monkeypatch.setattr(voice_router, "default_input_index", lambda: 1)
    assert voice_router.pick_input_device()["index"] == 0


def test_pick_input_ignores_a_saved_choice_that_is_the_cable(monkeypatch) -> None:
    # An older build could have saved the cable as "last microphone".
    from swap_cli import voice_router

    fake = _devices("CABLE Output (VB-Audio Virtual Cable)", "Microphone (Realtek(R) Audio)")
    monkeypatch.setattr(voice_router, "list_audio_devices", lambda: fake)
    monkeypatch.setattr(voice_router, "default_input_index", lambda: None)
    assert voice_router.pick_input_device(preferred_index=0)["index"] == 1


def test_pick_input_returns_none_when_only_cables_exist(monkeypatch) -> None:
    from swap_cli import voice_router

    fake = _devices("CABLE Output (VB-Audio Virtual Cable)", "BlackHole 2ch")
    monkeypatch.setattr(voice_router, "list_audio_devices", lambda: fake)
    monkeypatch.setattr(voice_router, "default_input_index", lambda: None)
    assert voice_router.pick_input_device() is None


def test_is_virtual_cable_input_names() -> None:
    from swap_cli import voice_router

    for name in ("CABLE Output (VB-Audio Virtual Cable)", "CABLE Output (VB-Audio Virtual ",
                 "BlackHole 2ch", "VoiceMeeter Output (VB-Audio VoiceMeeter VAIO)"):
        assert voice_router.is_virtual_cable_input(name), name
    for name in ("Microphone (Realtek(R) Audio)", "Headset Microphone (Jabra Evolve2)"):
        assert not voice_router.is_virtual_cable_input(name), name
