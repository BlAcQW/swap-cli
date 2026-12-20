"""Switching between the full app and the voice-only window.

Testing the voice changer from the full app means pressing Live, which opens a
face-swap session and spends video credit. The voice-only window spends voice
minutes only, so the full app links to it and it links back.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from swap_cli import gui_windows  # noqa: E402


class FakeWindow:
    """Stands in for a tk root: mainloop() 'runs' and the user picks the next window."""

    def __init__(self, kind: str, choices: dict[str, str | None], log: list[str]) -> None:
        self.kind = kind
        self._choice = choices.get(kind)
        self._log = log
        self.destroyed = False

    def mainloop(self) -> None:
        self._log.append(self.kind)
        if self._choice is not None:
            gui_windows.switch_to(self, self._choice)

    def destroy(self) -> None:
        self.destroyed = True


def test_closing_the_window_ends_the_app() -> None:
    log: list[str] = []
    gui_windows.run_windows(gui_windows.FULL, lambda kind: FakeWindow(kind, {}, log))
    assert log == ["full"]


def test_full_app_can_hand_over_to_voice_only_and_back() -> None:
    log: list[str] = []
    seen: list[FakeWindow] = []
    # full → voice → full → closed: a 'back' from voice must not loop forever.
    choices = iter([gui_windows.VOICE, gui_windows.FULL, None])

    def build(kind: str) -> FakeWindow:
        window = FakeWindow(kind, {kind: next(choices)}, log)
        seen.append(window)
        return window

    gui_windows.run_windows(gui_windows.FULL, build)
    assert log == ["full", "voice", "full"]
    assert [w.destroyed for w in seen] == [True, True, False]


def test_voice_only_start_opens_the_voice_window_first() -> None:
    log: list[str] = []
    gui_windows.run_windows(gui_windows.VOICE, lambda kind: FakeWindow(kind, {}, log))
    assert log == ["voice"]


def test_an_unknown_next_window_just_closes() -> None:
    log: list[str] = []
    window = FakeWindow("full", {}, log)
    window.next_window = "settings"  # type: ignore[attr-defined]
    gui_windows.run_windows(gui_windows.FULL, lambda _kind: window)
    assert log == ["full"]


def test_switch_to_rejects_a_window_that_does_not_exist() -> None:
    window = FakeWindow("full", {}, [])
    try:
        gui_windows.switch_to(window, "settings")
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("switch_to accepted an unknown window")
    assert not window.destroyed


class FakeTk:
    def __init__(self, pending: tuple[str, ...]) -> None:
        self.pending = pending
        self.cancelled: list[str] = []

    def call(self, *args: str) -> tuple[str, ...] | None:
        if args == ("after", "info"):
            return self.pending
        assert args[:2] == ("after", "cancel")
        self.cancelled.append(args[2])
        return None


def test_switching_cancels_the_old_windows_timers() -> None:
    # Left running, they fire inside the next window's mainloop and print
    # "invalid command name …" to the console.
    window = FakeWindow("full", {}, [])
    window.tk = FakeTk(("after#3", "after#7"))  # type: ignore[attr-defined]
    gui_windows.switch_to(window, gui_windows.VOICE)
    assert window.tk.cancelled == ["after#3", "after#7"]  # type: ignore[attr-defined]
    assert window.destroyed


class ClosedTkRoot:
    """What tk does when a worker thread schedules onto a root whose mainloop ended."""

    def after(self, ms: int, func=None, *args):
        raise RuntimeError("main thread is not in main loop")

    def destroy(self) -> None:
        pass


class SwitchableRoot(gui_windows.SwitchableWindow, ClosedTkRoot):
    pass


def test_a_late_update_for_a_swapped_out_window_is_dropped() -> None:
    # e.g. the voice list finishes loading just after the user switched windows.
    root = SwitchableRoot()
    gui_windows.switch_to(root, gui_windows.VOICE)
    assert root.after(0, lambda: None) == ""


def test_a_real_scheduling_error_still_surfaces() -> None:
    root = SwitchableRoot()
    try:
        root.after(0, lambda: None)
    except RuntimeError:
        pass
    else:  # pragma: no cover
        raise AssertionError("an error on a live window was swallowed")


def test_the_exe_opens_voice_only_with_the_voice_flag() -> None:
    assert gui_windows.first_window(["--voice"]) == gui_windows.VOICE
    assert gui_windows.first_window(["--self-test", "--voice"]) == gui_windows.VOICE
    assert gui_windows.first_window([]) == gui_windows.FULL
    assert gui_windows.first_window(["--voices"]) == gui_windows.FULL
