"""`swap doctor`'s virtual audio cable row: it must say "ready" only when the
cable actually exists as a sound device, because that is what the voice
changer needs — an installed driver does nothing until Windows restarts."""

from __future__ import annotations

from pathlib import Path

import pytest

from swap_cli import driver_checks, voice_router

CABLE = {"index": 7, "name": "CABLE Input (VB-Audio Virtual Cable)", "max_output_channels": 2}
SPEAKERS = {"index": 3, "name": "Speakers (Realtek(R) Audio)", "max_output_channels": 2}


@pytest.fixture
def windows(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(driver_checks.sys, "platform", "win32")
    monkeypatch.setattr(voice_router.sys, "platform", "win32")

    def setup(outputs: list[dict], installed: bool) -> None:
        monkeypatch.setattr(voice_router, "list_audio_devices", lambda: ([], outputs))
        monkeypatch.setattr(
            driver_checks, "_vb_cable_folders", lambda: [Path("/nonexistent/VB/CABLE")]
        )
        monkeypatch.setattr(driver_checks, "_vb_cable_folder_exists", lambda: installed)

    return setup


def test_ready_when_the_cable_device_is_there(windows) -> None:
    windows([SPEAKERS, CABLE], installed=True)
    check = driver_checks.check_audio_cable()
    assert check.ok
    assert "CABLE Input" in check.label


def test_installed_but_not_active_asks_for_a_restart(windows) -> None:
    windows([SPEAKERS], installed=True)
    check = driver_checks.check_audio_cable()
    assert not check.ok
    assert "restart" in check.hint.lower()


def test_not_installed_points_to_the_download(windows) -> None:
    windows([SPEAKERS], installed=False)
    check = driver_checks.check_audio_cable()
    assert not check.ok
    assert check.label == "VB-Cable not installed"
    assert "vb-audio.com/Cable" in check.hint


def test_device_found_even_without_the_usual_folder(windows) -> None:
    # Installed somewhere else, or another cable product with the same name.
    windows([CABLE], installed=False)
    assert driver_checks.check_audio_cable().ok


def test_a_broken_device_query_falls_back_to_the_folder(monkeypatch, windows) -> None:
    windows([], installed=True)

    def boom() -> tuple[list[dict], list[dict]]:
        raise RuntimeError("PortAudio exploded")

    monkeypatch.setattr(voice_router, "list_audio_devices", boom)
    check = driver_checks.check_audio_cable()
    assert check.ok
    assert check.label == "VB-Cable installed"
