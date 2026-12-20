"""Which window `swap gui` shows, and switching between them.

The full app (face swap + voice) and the voice-only window are separate tk
roots. Switching closes one and opens the other in the same process, so only
one of them ever holds the microphone and nothing keeps running unseen.
"""

from __future__ import annotations

import tkinter
from collections.abc import Callable, Sequence
from contextlib import suppress
from typing import Any, Protocol

FULL = "full"
VOICE = "voice"
WINDOWS = (FULL, VOICE)
VOICE_FLAG = "--voice"


class Window(Protocol):
    def mainloop(self) -> None: ...

    def destroy(self) -> None: ...


class SwitchableWindow:
    """Mix into a tk root (before ctk.CTk) that switch_to() may close.

    Worker threads (licence check, voice list, balance) post their results with
    `after`. One that finishes just after its window was swapped out would hit
    a root whose mainloop has ended and print a traceback; drop it instead.
    """

    def after(self, ms: Any, func: Any = None, *args: Any) -> str:
        try:
            return super().after(ms, func, *args)  # type: ignore[misc]
        except (RuntimeError, tkinter.TclError):
            if getattr(self, "next_window", None) is None:
                raise  # a live window: a real problem
            return ""


def first_window(argv: Sequence[str]) -> str:
    """The window the packaged app opens: `swap-cli.exe --voice` → voice only."""
    return VOICE if VOICE_FLAG in argv else FULL


def switch_to(app: Any, window: str) -> None:
    """Close `app` and open `window` next (called from a tk button)."""
    if window not in WINDOWS:
        raise ValueError(f"unknown window: {window}")
    _cancel_timers(app)
    app.next_window = window
    app.destroy()


def _cancel_timers(app: Any) -> None:
    """Drop the closing window's pending `after` callbacks. Tk runs timers per
    thread, not per window, so they would otherwise fire inside the next
    window's mainloop and print "invalid command name …" to the console."""
    tk = getattr(app, "tk", None)
    if tk is None:
        return
    with suppress(Exception):
        for timer in tk.call("after", "info"):
            # Raw Tcl cancel: Misc.after_cancel also deletes the callback's
            # command, which the owning widget's destroy() then deletes again
            # ("can't delete Tcl command").
            with suppress(Exception):
                tk.call("after", "cancel", timer)
    # CustomTkinter's DPI-watch loop was one of those timers; let the next
    # window start its own.
    with suppress(Exception):
        from customtkinter.windows.widgets.scaling import ScalingTracker

        ScalingTracker.update_loop_running = False


def run_windows(first: str, build: Callable[[str], Window]) -> None:
    """Show `first`; whenever a window switches, show the one it asked for.
    Closing a window normally ends the app."""
    window: str | None = first
    while window in WINDOWS:
        app = build(window)
        app.mainloop()
        window = getattr(app, "next_window", None)
