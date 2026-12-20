"""Audio device picking for the voice changer.

The changed voice goes to a virtual audio cable (BlackHole / VB-Cable /
pulse-loopback) so Zoom/Meet/Discord can pick it up as a microphone. Streaming
itself happens in voice_track; this module hosts the helpers the GUI/CLI/runtime
use to pick the right devices for the user.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class VirtualCableHint:
    name: str
    install_cmd: str | None  # CLI-friendly install hint
    install_url: str | None  # link for users who'd rather click


def virtual_cable_hint() -> VirtualCableHint:
    """Tell the user how to install a virtual audio cable for their OS."""
    if sys.platform == "darwin":
        return VirtualCableHint(
            name="BlackHole 2ch",
            install_cmd="brew install blackhole-2ch",
            install_url="https://existential.audio/blackhole/",
        )
    if sys.platform == "win32":
        return VirtualCableHint(
            name="VB-Cable",
            install_cmd=None,
            install_url="https://vb-audio.com/Cable/",
        )
    return VirtualCableHint(
        name="PulseAudio loopback",
        install_cmd="pactl load-module module-null-sink sink_name=swap-voice",
        install_url=None,
    )


def detect_virtual_cable_in_devices(output_devices: list[dict]) -> dict | None:
    """Given the list of sounddevice output devices, return the virtual
    cable entry if one is present. Used by the GUI to default the
    'Output' dropdown to the right device.

    output_devices is what `enumerate_audio_outputs()` returns — keep
    this signature dependency-free so unit tests don't need sounddevice.
    """
    candidates_by_platform = {
        "darwin": ("blackhole",),
        "win32": ("vb-cable", "cable input", "vb cable", "cable output"),
        "linux": ("swap-voice", "null sink", "pulse loopback"),
    }
    needles = candidates_by_platform.get(sys.platform, ())
    if not needles:
        return None
    for dev in output_devices:
        name = str(dev.get("name", "")).lower()
        if any(n in name for n in needles):
            return dev
    return None


def list_audio_devices() -> tuple[list[dict], list[dict]]:
    """Return (input_devices, output_devices) by querying sounddevice.

    Each device dict carries at least: index, name, max_input_channels,
    max_output_channels, default_samplerate. Returns ([], []) if audio isn't
    available (sounddevice missing, or PortAudio not installed on Linux).
    """
    try:
        import sounddevice as sd  # type: ignore[import-not-found]
    except (ImportError, OSError):
        return [], []

    inputs: list[dict] = []
    outputs: list[dict] = []
    try:
        for idx, dev in enumerate(sd.query_devices()):
            entry = dict(dev)
            entry["index"] = idx
            if int(dev.get("max_input_channels", 0)) > 0:
                inputs.append(entry)
            if int(dev.get("max_output_channels", 0)) > 0:
                outputs.append(entry)
    except Exception as err:  # a device query must never crash the caller
        print(f"[voice_router] device query failed: {err}", flush=True)
    return inputs, outputs


def pick_output_device(preferred_index: int | None = None) -> dict | None:
    """Best-effort: return the most appropriate output device.

    Order of preference:
      1. preferred_index (if it's still present in the device list)
      2. virtual cable detected in the device list (BlackHole / VB-Cable / …)
      3. None (caller decides whether to fall back to "drop output")
    """
    _inputs, outputs = list_audio_devices()
    if not outputs:
        return None
    if preferred_index is not None:
        for dev in outputs:
            if dev.get("index") == preferred_index:
                return dev
    return detect_virtual_cable_in_devices(outputs)


# Windows ships compatibility shim devices that DO NOT actually capture
# audio (Sprint 14h evidence: 'Microsoft Sound Mapper - Input' returned
# RMS=0.0 across every chunk). Skip them when auto-picking — users can
# still select them manually if they really want to.
_INPUT_SHIM_NEEDLES = (
    "sound mapper",
    "primary sound",
    "stereo mix",
    "what u hear",
)


def is_shim_input_device(name: str) -> bool:
    """True if the device name matches a known no-op compatibility shim."""
    n = name.lower()
    return any(needle in n for needle in _INPUT_SHIM_NEEDLES)


# The recording side of a virtual audio cable carries what swap itself plays
# into the cable. Using it as the microphone would feed the changed voice back
# into the changer (an endless, paid loop) and never hear the customer.
_CABLE_INPUT_NEEDLES = (
    "cable output",
    "vb-audio",
    "blackhole",
    "voicemeeter",
    "virtual cable",
)


def is_virtual_cable_input(name: str) -> bool:
    """True if this input device is a virtual cable's recording side."""
    n = name.lower()
    return any(needle in n for needle in _CABLE_INPUT_NEEDLES)


def default_input_index() -> int | None:
    """The system's default microphone (sounddevice index), or None."""
    try:
        import sounddevice as sd  # type: ignore[import-not-found]

        index = sd.default.device[0]
        return int(index) if index is not None and int(index) >= 0 else None
    except Exception:  # no audio stack, or no default set
        return None


def pick_input_device(preferred_index: int | None = None) -> dict | None:
    """Pick the user's microphone. Never a virtual cable.

    Order of preference:
      1. preferred_index — even if it's a shim, the user explicitly asked for
         it (but never a virtual cable: that is always a mistake).
      2. The system's default microphone, if it is a real one.
      3. First real input device (skips Microsoft Sound Mapper, Primary Sound,
         Stereo Mix, etc. — these route to silence on modern Windows).
      4. Any input that isn't a virtual cable, as a last resort.
    Returns None when the only inputs are virtual cables.
    """
    inputs, _outputs = list_audio_devices()
    usable = [d for d in inputs if not is_virtual_cable_input(str(d.get("name", "")))]
    if not usable:
        return None
    if preferred_index is not None:
        for dev in usable:
            if dev.get("index") == preferred_index:
                return dev

    real_inputs = [d for d in usable if not is_shim_input_device(str(d.get("name", "")))]
    default = default_input_index()
    if default is not None:
        for dev in real_inputs:
            if dev.get("index") == default:
                return dev
    if real_inputs:
        return real_inputs[0]
    return usable[0]


def resolve_voice_devices(
    mic: int | None = None,
    output: int | None = None,
) -> tuple[int | None, int | None]:
    """Pick mic + virtual cable indices, falling back to auto-detect.

    Returns (mic_index, output_index). mic None = the system default mic;
    output None = no virtual cable found (live voice can't start without one).
    """
    mic_idx = mic
    if mic_idx is None:
        picked = pick_input_device(None)
        mic_idx = int(picked["index"]) if picked else None
    out_idx = output
    if out_idx is None:
        picked = pick_output_device(None)
        out_idx = int(picked["index"]) if picked else None
    return mic_idx, out_idx
