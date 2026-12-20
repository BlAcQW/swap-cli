"""Driver checks for `swap doctor`: virtual camera and virtual audio cable.

Filesystem / import-spec probes, plus a read-only list of sound devices for
the audio cable. Nothing here opens a device, and every probe swallows its own
errors, so doctor stays fast and can't crash on a missing driver.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Check:
    ok: bool
    label: str
    hint: str | None = None  # remediation step shown to the user when not ok


def check_obs_vcam() -> Check:
    """Detect both pieces required for swap → Zoom direct camera output:

      1. The native virtual-camera driver (OS-specific).
      2. The pyvirtualcam Python wrapper (pip dep).

    Sprint 14m: previously only checked the driver. A user who pulled
    14k without reinstalling had the driver but no Python lib — silent
    fallback to preview-only. Now we report the exact missing piece.

    Windows: OBS Studio installs `obs-virtualcam-module64.dll` under its
    program dir; the DirectShow filter registers on install.
    macOS: OBS installs a CoreMediaIO plugin under /Library/CoreMediaIO.
    Linux: pyvirtualcam uses v4l2loopback (soft-pass at probe time).
    """
    has_pyvcam = importlib.util.find_spec("pyvirtualcam") is not None

    if sys.platform == "win32":
        # OBS has shipped the virtual camera DLL under several paths over
        # the years:
        #   pre-29:  bin/64bit/obs-virtualcam-module64.dll
        #   29+:     data/obs-plugins/win-dshow/obs-virtualcam-module64.dll
        # Plus future re-shuffles. rglob walks the install tree so we
        # find the DLL regardless of layout. ~50 ms worst case, only
        # runs on `swap doctor` so the cost is fine.
        roots = [
            Path("C:/Program Files/obs-studio"),
            Path("C:/Program Files (x86)/obs-studio"),
        ]
        driver_ok = False
        for root in roots:
            if not root.exists():
                continue
            try:
                if any(root.rglob("obs-virtualcam-module64.dll")):
                    driver_ok = True
                    break
            except (OSError, PermissionError):
                continue
    elif sys.platform == "darwin":
        plugin = Path("/Library/CoreMediaIO/Plug-Ins/DAL/obs-mac-virtualcam.plugin")
        driver_ok = plugin.exists()
    else:
        # Linux: can't cheaply prove v4l2loopback presence; treat driver
        # as soft-OK and let the runtime open() raise if it isn't there.
        driver_ok = True

    # DroidCam is a separate, complementary path: its driver registers as a real
    # camera, so Store/Media Foundation apps (WhatsApp Desktop) enumerate it,
    # which no DirectShow virtual camera can achieve. It needs no pyvirtualcam —
    # we write to its shared buffer ourselves.
    droidcam_ok = False
    if sys.platform == "win32":
        try:
            from .droidcam import is_driver_installed

            droidcam_ok = is_driver_installed()
        except Exception:  # detection must never break doctor
            droidcam_ok = False

    if droidcam_ok and driver_ok and has_pyvcam:
        return Check(ok=True, label="OBS + DroidCam cameras ready")
    if droidcam_ok:
        return Check(
            ok=True,
            label="DroidCam camera ready (works in WhatsApp)",
        )
    if driver_ok and has_pyvcam:
        return Check(
            ok=True,
            label="OBS Virtual Camera + pyvirtualcam ready "
            "(note: WhatsApp needs the DroidCam driver)",
        )
    if driver_ok and not has_pyvcam:
        return Check(
            ok=False,
            label="OBS driver installed, pyvirtualcam Python lib missing",
            hint="run `pip install --upgrade swap-cli` to pull the dep added in Sprint 14k",
        )
    if not driver_ok and has_pyvcam:
        return Check(
            ok=False,
            label="pyvirtualcam ready, OBS Virtual Camera driver missing",
            hint="install OBS Studio (https://obsproject.com/download) — "
            "no need to run the app, the driver is enough",
        )
    return Check(
        ok=False,
        label="neither OBS driver nor pyvirtualcam present",
        hint=(
            "install OBS Studio (https://obsproject.com/download) AND "
            "`pip install --upgrade swap-cli`"
        ),
    )


VB_CABLE_URL = "https://vb-audio.com/Cable/"


def _vb_cable_folders() -> list[Path]:
    return [Path("C:/Program Files/VB/CABLE"), Path("C:/Program Files (x86)/VB/CABLE")]


def _vb_cable_folder_exists() -> bool:
    return any(p.exists() for p in _vb_cable_folders())


def _cable_device_name() -> str | None:
    """The virtual cable as Windows/macOS lists it right now, or None. Raises
    if the device list can't be read at all."""
    from . import voice_router

    _, outputs = voice_router.list_audio_devices()
    cable = voice_router.detect_virtual_cable_in_devices(outputs)
    return str(cable.get("name")) if cable else None


def check_audio_cable() -> Check:
    """Detect a virtual audio cable so the voice changer can route the
    changed voice into Meet / Zoom / WhatsApp.

    "Ready" means the cable is listed as a sound device — what the voice
    changer actually needs. On Windows an installed VB-Cable only appears after
    a restart, so an installed-but-missing cable asks for one.
    """
    if sys.platform == "darwin":
        try:
            name = _cable_device_name()
        except Exception:  # doctor must never crash
            name = None
        if name:
            return Check(ok=True, label=f"{name} ready")
        if Path("/Library/Audio/Plug-Ins/HAL/BlackHole2ch.driver").exists():
            return Check(ok=True, label="BlackHole 2ch installed")
        if Path("/Library/Audio/Plug-Ins/HAL/BlackHole16ch.driver").exists():
            return Check(ok=True, label="BlackHole 16ch installed")
        return Check(
            ok=False,
            label="BlackHole not installed",
            hint="brew install blackhole-2ch",
        )

    if sys.platform == "win32":
        try:
            name = _cable_device_name()
        except Exception:  # can't list devices: fall back to the install folder
            if _vb_cable_folder_exists():
                return Check(ok=True, label="VB-Cable installed")
            return Check(ok=False, label="VB-Cable not installed", hint=VB_CABLE_URL)
        if name:
            return Check(ok=True, label=f"VB-Cable ready ({name})")
        if _vb_cable_folder_exists():
            return Check(
                ok=False,
                label="VB-Cable installed but not active",
                hint="restart Windows so the CABLE Input / CABLE Output devices appear",
            )
        return Check(
            ok=False,
            label="VB-Cable not installed",
            hint=f"{VB_CABLE_URL} — extract the zip, run setup as administrator, restart",
        )

    # Linux: PulseAudio's `module-null-sink` or PipeWire equivalents work.
    # We can't reliably probe without importing pulse-bindings, so we treat
    # this as a soft-pass.
    return Check(ok=True, label="loopback available via pulseaudio")
