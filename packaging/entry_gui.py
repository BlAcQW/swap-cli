"""PyInstaller entry point for the packaged Windows desktop app.

Double-clicking the frozen `.exe` should open the window a non-technical
user expects — the same thing `swap gui` launches — not a CLI prompt.

Kept deliberately tiny: all real logic lives in ``swap_cli.gui``. This file
exists only so PyInstaller has a script to freeze, and so the frozen app has
a clean ``__main__`` guard with ``freeze_support`` (a frozen process can be
re-spawned by libraries that use multiprocessing; without this the child
would re-run the GUI instead of the worker).
"""

from __future__ import annotations

import multiprocessing
import sys


def self_test() -> int:
    """`swap-cli.exe --self-test`: prove the frozen build can load its native
    audio stack (sounddevice + the bundled PortAudio DLL) without opening any
    window. The build workflow runs this so a missing DLL fails the build
    instead of reaching customers."""
    import numpy
    import sounddevice

    import swap_cli.voice_track  # noqa: F401 — the whole voice pipeline imports

    print(f"numpy {numpy.__version__}")
    print(f"sounddevice {sounddevice.__version__} · {sounddevice.get_portaudio_version()[1]}")
    print("self-test ok")
    return 0


def main() -> None:
    if "--self-test" in sys.argv[1:]:
        raise SystemExit(self_test())

    from swap_cli.gui import launch
    from swap_cli.gui_windows import VOICE, first_window

    # `swap-cli.exe --voice` (e.g. a second desktop shortcut) opens the
    # voice-only window, like `swap gui --voice`.
    launch(voice_only=first_window(sys.argv[1:]) == VOICE)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
