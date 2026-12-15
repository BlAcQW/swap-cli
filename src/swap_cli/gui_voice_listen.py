"""The ▶ Listen button: play a library voice's free sample on the speakers.

Downloading and decoding happen on a worker thread and playback runs in the
audio device's own callback, so the window never stalls. One sample at a time;
pressing again stops it. Disabled for the licence's own voices (they have no
sample) and while a call or a voice test holds the microphone.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

import customtkinter as ctk

from .voice_choices import OWN_TEST_HINT, info_text, listen_state
from .voice_client import VoiceOption

POLL_MS = 200


class ListenControl:
    """`button_parent` gets the button (caller places `self.button`);
    `info_parent` gets the line describing the voice and what Listen does."""

    def __init__(
        self,
        button_parent: Any,
        info_parent: Any,
        *,
        schedule: Callable[[Callable[[], None]], None],
        set_status: Callable[[str], None],
        own_hint: str = OWN_TEST_HINT,
    ) -> None:
        from .voice_preview import PreviewPlayer

        self._schedule = schedule
        self._set_status = set_status
        self._own_hint = own_hint
        self._player = PreviewPlayer()
        self._voice: VoiceOption | None = None
        self._busy = False
        self._active = False  # loading or playing
        self._token = 0  # bumps on every stop, so a late download is ignored
        self._lock = threading.Lock()
        self.button = ctk.CTkButton(button_parent, text="▶ Listen", width=84, height=30,
                                    command=self._on_click)
        self._info = ctk.CTkLabel(info_parent, text="", anchor="w", justify="left",
                                  wraplength=460, text_color="#9ca3af",
                                  font=ctk.CTkFont(size=10))
        self._info.pack(fill="x")
        self._refresh()

    def set_voice(self, voice: VoiceOption | None) -> None:
        if voice != self._voice:
            self.stop()
        self._voice = voice
        self._refresh()

    def set_busy(self, busy: bool) -> None:
        """A call or a voice test is using the microphone."""
        self._busy = busy
        if busy:
            self.stop()
        self._refresh()

    def stop(self) -> None:
        with self._lock:
            self._token += 1
            self._active = False
        self._player.stop()
        self._refresh()

    def _refresh(self) -> None:
        state, text, hint = listen_state(self._voice, busy=self._busy, active=self._active,
                                         own_hint=self._own_hint)
        self.button.configure(state=state, text=text)
        self._info.configure(text=info_text(self._voice, hint))

    def _on_click(self) -> None:
        if self._active:
            self.stop()
            return
        voice = self._voice
        if voice is None or not voice.preview or self._busy:
            return
        with self._lock:
            self._token += 1
            token = self._token
            self._active = True
        self._refresh()
        self._set_status(f"Loading the {voice.name} sample…")
        threading.Thread(target=self._load_and_play, args=(voice, token), daemon=True).start()

    def _load_and_play(self, voice: VoiceOption, token: int) -> None:
        """Worker thread."""
        from . import voice_preview
        from .gui_voice import run_async

        try:
            data = run_async(lambda: voice_preview.load_preview(voice.voice_id))
            pcm, rate = voice_preview.decode_mp3(data)
            with self._lock:
                if token != self._token:
                    return  # stopped (or another sample picked) while loading
                self._player.play(pcm, rate)
        except Exception as err:  # CreditsError / PreviewError read as English
            message = f"Couldn't play the sample: {err}"
            self._schedule(lambda: self._finished(token, message))
            return
        self._schedule(lambda: self._started(token, voice))

    def _started(self, token: int, voice: VoiceOption) -> None:
        if token != self._token:
            return
        self._set_status(f"Playing the {voice.name} sample on your speakers…")
        self.button.after(POLL_MS, lambda: self._poll(token))

    def _poll(self, token: int) -> None:
        if token != self._token:
            return
        if self._player.playing:
            self.button.after(POLL_MS, lambda: self._poll(token))
        else:
            self._finished(token, "")

    def _finished(self, token: int, message: str) -> None:
        if token != self._token:
            return
        self.stop()
        if message:
            self._set_status(message)
