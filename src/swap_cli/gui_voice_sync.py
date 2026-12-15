"""The "keep video in sync with voice" controls inside the voice section.

The changed voice is heard a fixed delay after it was spoken, so the call's
video is held back by the same amount. A switch turns that on/off (for the
next session) and a slider fine-tunes the video against the voice live, while
a call is running.
"""

from __future__ import annotations

import tkinter as tk
from typing import Any

import customtkinter as ctk

from . import config


def sync_note(delay_s: float) -> str:
    return f"Everyone on the call sees and hears you about {delay_s:g} seconds late."


def offset_text(offset_s: float) -> str:
    if abs(offset_s) < 0.05:
        return "Lip-sync fine-tune: none"
    side = "later" if offset_s > 0 else "earlier"
    return f"Lip-sync fine-tune: video {abs(offset_s):.1f} s {side}"


class SyncControls:
    """`offset` is read by the running session every frame (plain float, so
    it's safe to read from the session's thread)."""

    def __init__(self, parent: Any) -> None:
        cfg = config.load()
        self.offset = cfg.voice_sync_offset
        box = ctk.CTkFrame(parent, fg_color="transparent")
        box.pack(fill="x", pady=(4, 0))
        self._var = tk.BooleanVar(value=cfg.voice_sync)
        self._switch = ctk.CTkSwitch(
            box, text="Keep video in sync with voice", variable=self._var,
            command=self._on_toggle,
        )
        self._switch.pack(anchor="w")
        self._details = ctk.CTkFrame(box, fg_color="transparent")
        small = {"anchor": "w", "font": ctk.CTkFont(size=10), "text_color": "#6b7280"}
        ctk.CTkLabel(self._details, text=sync_note(cfg.voice_sync_delay), justify="left",
                     wraplength=460, **small).pack(fill="x")
        row = ctk.CTkFrame(self._details, fg_color="transparent")
        row.pack(fill="x")
        ctk.CTkLabel(row, text="◀ voice early", **small).pack(side="left")
        ctk.CTkLabel(row, text="voice late ▶", **small).pack(side="right")
        low, high = config.VOICE_SYNC_OFFSET_RANGE
        self._slider = ctk.CTkSlider(row, from_=low, to=high, number_of_steps=30,
                                     command=self._on_offset)
        self._slider.set(self.offset)
        self._slider.pack(side="left", fill="x", expand=True, padx=6)
        self._offset_label = ctk.CTkLabel(self._details, text=offset_text(self.offset), **small)
        self._offset_label.pack(fill="x")
        self._show_details()

    @property
    def enabled(self) -> bool:
        return bool(self._var.get())

    def _show_details(self) -> None:
        if self.enabled:
            self._details.pack(fill="x")
        else:
            self._details.pack_forget()

    def _on_toggle(self) -> None:
        config.update(voice_sync=self.enabled)
        self._show_details()

    def _on_offset(self, value: float) -> None:
        offset = config.clamp_sync_offset(round(float(value), 1))
        if offset == self.offset:
            return
        self.offset = offset  # the live session picks it up on its next frame
        self._offset_label.configure(text=offset_text(offset))
        config.update(voice_sync_offset=offset)

    def set_session_running(self, running: bool) -> None:
        # The delay is fixed for a session; the fine-tune stays live.
        self._switch.configure(state="disabled" if running else "normal")
