"""Voice changer section of the main window, plus helpers the voice-only
window shares.

The voices come from the server: the licence's own custom voices first, then
the shared library (each with a free ▶ Listen sample). The panel also shows the
voice minutes and offers "Test voice", which records one phrase and plays it
back converted through the speakers — it spends voice minutes like any phrase.
"""

from __future__ import annotations

import asyncio
import threading
import tkinter as tk
from collections.abc import Awaitable, Callable
from typing import Any

import customtkinter as ctk

from . import config
from .license import explain
from .voice_choices import CUSTOM_VOICE_HINT, default_label, voice_labels
from .voice_client import VoiceCatalog, VoiceOption
from .voice_wallet import VoiceWallet

NO_VOICES = "(no voices yet)"
LOADING = "Loading voices…"
TEST_HINT = (
    "Test voice: say one sentence and hear it back through your speakers. "
    "Uses voice minutes."
)
VOICE_ONLY_LINK = "Voice only (no video) →"

# ── pure helpers (unit-tested) ────────────────────────────────────────────


def wallet_colour(wallet: VoiceWallet | None) -> str:
    if wallet is None:
        return "#9ca3af"
    if not wallet.usable():
        return "#ef4444"
    return "#f59e0b" if wallet.seconds < 120 else "#22c55e"


def blocked_reason(catalog: VoiceCatalog | None, voice: VoiceOption | None) -> str | None:
    """Why voice can't run right now, in words for the status bar — or None."""
    if catalog is None:
        return "voice list not loaded yet"
    if not catalog.voices:
        return explain("no_voices_assigned")
    if voice is None:
        return "pick a voice first"
    if not catalog.wallet.usable():
        code = "voice_credit_expired" if catalog.wallet.is_expired() else (
            "insufficient_voice_credit"
        )
        return explain(code)
    return None


def run_async(factory: Callable[[], Awaitable[Any]]) -> Any:
    """Run one coroutine on a private event loop in the calling (worker) thread."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(factory())
    finally:
        loop.close()


def fetch_catalog() -> VoiceCatalog:
    from . import voice_client

    return run_async(voice_client.list_voices)


# ── the main window's voice section ───────────────────────────────────────


class VoicePanel:
    """Builds and drives the voice section inside `parent`.

    `schedule` runs a function on the tk main thread (app.after(0, fn));
    `set_status` writes the main status bar; `is_live` says whether a video
    session holds the mic; `on_testing` lets the window lock Live during a test.
    """

    def __init__(
        self,
        parent: Any,
        *,
        schedule: Callable[[Callable[[], None]], None],
        set_status: Callable[[str], None],
        is_live: Callable[[], bool],
        on_testing: Callable[[bool], None],
        on_voice_only: Callable[[], None] | None = None,
    ) -> None:
        self._schedule = schedule
        self._set_status = set_status
        self._is_live = is_live
        self._on_testing = on_testing
        self._on_voice_only = on_voice_only
        self.catalog: VoiceCatalog | None = None
        self._labels: dict[str, VoiceOption] = {}
        self._test_stop: Callable[[], None] | None = None
        self._test_thread: threading.Thread | None = None
        self._build(parent)

    # ── UI ────────────────────────────────────────────────────────────

    def _build(self, parent: Any) -> None:
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", pady=(14, 0))
        header = ctk.CTkFrame(row, fg_color="transparent")
        header.pack(fill="x")
        ctk.CTkLabel(header, text="Voice", anchor="w",
                     font=ctk.CTkFont(size=11)).pack(side="left")
        # Voice without Live: Live opens a face-swap session and spends video
        # credit, the voice-only window spends voice minutes only.
        self._voice_only_btn = ctk.CTkButton(
            header, text=VOICE_ONLY_LINK, height=22, width=10, corner_radius=6,
            fg_color="transparent", hover_color="#1f2937", text_color="#38bdf8",
            font=ctk.CTkFont(size=11), command=self._open_voice_only,
        )
        if self._on_voice_only is not None:
            self._voice_only_btn.pack(side="right")

        self._collapsed = ctk.CTkFrame(row, fg_color="transparent")
        ctk.CTkLabel(
            self._collapsed,
            text="☐ Off · change your voice in calls (uses voice minutes)",
            anchor="w",
            text_color="#6b7280",
        ).pack(side="left", fill="x", expand=True)
        self._enable_btn = ctk.CTkButton(
            self._collapsed, text="Turn on", width=86, height=28, corner_radius=6,
            command=lambda: self._set_enabled(True),
        )
        self._enable_btn.pack(side="right")

        self._expanded = ctk.CTkFrame(row, fg_color="transparent")
        pick = ctk.CTkFrame(self._expanded, fg_color="transparent")
        pick.pack(fill="x", pady=(2, 2))
        pick.columnconfigure(0, weight=1)
        self._voice_var = tk.StringVar(value=LOADING)
        self._dropdown = ctk.CTkComboBox(
            pick, values=[], variable=self._voice_var, state="readonly", height=30,
            command=lambda _v=None: self._remember_choice(),
        )
        self._dropdown.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        from .gui_voice_listen import ListenControl

        self._listen = ListenControl(pick, self._expanded, schedule=self._schedule,
                                     set_status=self._set_status)
        self._listen.button.grid(row=0, column=1, padx=(0, 8))
        self._refresh_btn = ctk.CTkButton(pick, text="↻", width=36, height=30,
                                          command=self.refresh)
        self._refresh_btn.grid(row=0, column=2)
        ctk.CTkLabel(self._expanded, text=CUSTOM_VOICE_HINT, anchor="w", wraplength=460,
                     text_color="#6b7280", font=ctk.CTkFont(size=10)).pack(fill="x")

        self._wallet_label = ctk.CTkLabel(self._expanded, text="", anchor="w",
                                          font=ctk.CTkFont(size=11))
        self._wallet_label.pack(fill="x")
        self._noise_var = tk.BooleanVar(value=config.load().voice_remove_noise)
        self._noise_switch = ctk.CTkSwitch(
            self._expanded, text="Reduce background noise", variable=self._noise_var,
            command=lambda: config.update(voice_remove_noise=bool(self._noise_var.get())),
        )
        self._noise_switch.pack(anchor="w", pady=(2, 2))
        from .gui_voice_sync import SyncControls

        self.sync = SyncControls(self._expanded)
        ctk.CTkLabel(
            self._expanded, text=TEST_HINT, anchor="w", justify="left", wraplength=460,
            text_color="#6b7280", font=ctk.CTkFont(size=10),
        ).pack(fill="x")

        actions = ctk.CTkFrame(self._expanded, fg_color="transparent")
        actions.pack(fill="x", pady=(4, 0))
        self._state_label = ctk.CTkLabel(actions, text="On", anchor="w", text_color="#10b981")
        self._state_label.pack(side="left", fill="x", expand=True)
        self._test_btn = ctk.CTkButton(
            actions, text="Test voice", width=92, height=24, corner_radius=6,
            fg_color="#0ea5e9", hover_color="#0284c7", command=self._on_test,
        )
        self._test_btn.pack(side="right", padx=(0, 6))
        self._disable_btn = ctk.CTkButton(
            actions, text="Turn off", width=72, height=24, corner_radius=6,
            fg_color="#374151", hover_color="#4b5563",
            command=lambda: self._set_enabled(False),
        )
        self._disable_btn.pack(side="right")
        self._show(config.load().voice_enabled)

    def _show(self, enabled: bool) -> None:
        if enabled:
            self._collapsed.pack_forget()
            if not self._expanded.winfo_ismapped():
                self._expanded.pack(fill="x", pady=(2, 0))
        else:
            self._expanded.pack_forget()
            if not self._collapsed.winfo_ismapped():
                self._collapsed.pack(fill="x")

    def _set_enabled(self, enabled: bool) -> None:
        config.update(voice_enabled=enabled)
        if not enabled:
            self._listen.stop()
        self._show(enabled)
        self._set_status("Voice: on — pick a voice." if enabled else "Voice: off.")
        if enabled:
            self.refresh()

    # ── catalog ───────────────────────────────────────────────────────

    def refresh(self) -> None:
        """Reload voices + voice minutes in the background (only when on)."""
        if not config.load().voice_enabled:
            return
        self._voice_var.set(LOADING)

        def _work() -> None:
            try:
                catalog = fetch_catalog()
            except Exception as err:  # CreditsError is already in English
                message = str(err)
                self._schedule(lambda: self._apply_error(message))
                return
            self._schedule(lambda: self._apply_catalog(catalog))

        threading.Thread(target=_work, daemon=True).start()

    def _apply_error(self, message: str) -> None:
        self._dropdown.configure(values=[])
        self._voice_var.set("(couldn't load voices)")
        self._listen.set_voice(None)
        self._wallet_label.configure(text=f"Voice unavailable: {message}", text_color="#ef4444")

    def _apply_catalog(self, catalog: VoiceCatalog) -> None:
        self.catalog = catalog
        self._labels = voice_labels(catalog)
        if not self._labels:
            self._dropdown.configure(values=[NO_VOICES])
            self._voice_var.set(NO_VOICES)
            self._set_status(f"Voice: {explain('no_voices_assigned')}.")
        else:
            self._dropdown.configure(values=list(self._labels))
            chosen = default_label(self._labels, config.load().last_voice_id)
            self._voice_var.set(chosen or NO_VOICES)
        self._listen.set_voice(self.selected_voice())
        self.show_wallet(catalog.wallet)

    def _remember_choice(self) -> None:
        voice = self.selected_voice()
        self._listen.set_voice(voice)
        if voice is not None and voice.voice_id != config.load().last_voice_id:
            config.update(last_voice_id=voice.voice_id)

    def selected_voice(self) -> VoiceOption | None:
        return self._labels.get(self._voice_var.get())

    def show_wallet(self, wallet: VoiceWallet | None) -> None:
        """Main thread only. See post_wallet for other threads."""
        if wallet is None:
            return
        if self.catalog is not None:
            self.catalog = VoiceCatalog(
                voices=self.catalog.voices,
                wallet=wallet,
                max_phrase_seconds=self.catalog.max_phrase_seconds,
                min_phrase_seconds=self.catalog.min_phrase_seconds,
                input_sample_rate=self.catalog.input_sample_rate,
                output_sample_rate=self.catalog.output_sample_rate,
            )
        self._wallet_label.configure(text=wallet.label(), text_color=wallet_colour(wallet))

    def post_wallet(self, wallet: VoiceWallet) -> None:
        """Thread-safe: called from the session's asyncio thread per phrase."""
        self._schedule(lambda: self.show_wallet(wallet))

    def live_choice(self) -> tuple[VoiceOption | None, str | None]:
        """(voice to use, None) or (None, why voice stays off) for a Live start.
        (None, None) when voice is simply turned off."""
        if not config.load().voice_enabled:
            return None, None
        voice = self.selected_voice()
        reason = blocked_reason(self.catalog, voice)
        return (None, reason) if reason else (voice, None)

    def set_session_running(self, running: bool) -> None:
        state = "disabled" if running else "normal"
        for widget in (self._enable_btn, self._disable_btn, self._test_btn,
                       self._refresh_btn, self._noise_switch, self._voice_only_btn):
            widget.configure(state=state)
        self._dropdown.configure(state="disabled" if running else "readonly")
        self.sync.set_session_running(running)
        self._listen.set_busy(running)  # the call's mic would pick the sample up

    def is_testing(self) -> bool:
        return self._test_thread is not None and self._test_thread.is_alive()

    def _open_voice_only(self) -> None:
        if self._on_voice_only is None:
            return
        if self._is_live():
            self._set_status("Stop Live first, then open Voice only.")
            return
        if self.is_testing():
            self._set_status("Stop the voice test first, then open Voice only.")
            return
        self._listen.stop()
        self._on_voice_only()

    # ── test voice ────────────────────────────────────────────────────

    def _on_test(self) -> None:
        if self._test_thread is not None and self._test_thread.is_alive():
            if self._test_stop is not None:
                self._test_stop()
            self._test_btn.configure(state="disabled", text="Stopping…")
            return
        if self._is_live():
            self._set_status("Stop the live session before testing voice.")
            return
        voice = self.selected_voice()
        reason = blocked_reason(self.catalog, voice)
        if reason or voice is None or self.catalog is None:
            self._set_status(f"Voice test: {reason}.")
            return
        self._start_test(voice, self.catalog)

    def _start_test(self, voice: VoiceOption, catalog: VoiceCatalog) -> None:
        from . import voice_router
        from .voice_track import VoiceTrack, VoiceTrackOptions

        cfg = config.load()
        mic = voice_router.pick_input_device(cfg.last_microphone)
        track = VoiceTrack(
            VoiceTrackOptions(
                voice_id=voice.voice_id,
                voice_name=voice.name,
                microphone_device=int(mic["index"]) if mic else None,
                output_device=None,  # the speakers, so you can hear yourself
                remove_noise=bool(self._noise_var.get()),
                max_phrases=1,
            ),
            catalog=catalog,
        )

        def _status(msg: str) -> None:
            self._schedule(lambda: self._set_status(msg))

        async def _runner() -> None:
            loop = asyncio.get_running_loop()
            stop_evt = asyncio.Event()
            self._test_stop = lambda: loop.call_soon_threadsafe(stop_evt.set)
            track.start(on_status=_status, on_wallet=self.post_wallet)
            waiters = (asyncio.create_task(stop_evt.wait()), asyncio.create_task(track.wait()))
            await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
            await track.stop()
            for waiter in waiters:
                waiter.cancel()
            await asyncio.gather(*waiters, return_exceptions=True)

        def _worker() -> None:
            try:
                run_async(_runner)
            except Exception as err:  # never leave the button stuck
                _status(f"Voice test failed: {err}")
            finally:
                self._test_stop = None
                self._schedule(lambda: self._test_finished(track))

        self._set_testing(True)
        self._test_thread = threading.Thread(target=_worker, daemon=True)
        self._test_thread.start()

    def _test_finished(self, track: Any) -> None:
        self._set_testing(False)
        self._test_thread = None
        if track.stop_code is None:
            wallet = track.wallet
            self._set_status("Voice test done." + (f" {wallet.label()}" if wallet else ""))
        if track.stop_code == "voice_not_assigned":
            self.refresh()

    def _set_testing(self, testing: bool) -> None:
        self._test_btn.configure(
            state="normal",
            text="Stop test" if testing else "Test voice",
            fg_color="#ef4444" if testing else "#0ea5e9",
            hover_color="#dc2626" if testing else "#0284c7",
        )
        self._disable_btn.configure(state="disabled" if testing else "normal")
        self._voice_only_btn.configure(state="disabled" if testing else "normal")
        self._dropdown.configure(state="disabled" if testing else "readonly")
        self._listen.set_busy(testing)  # the test's mic would pick the sample up
        self._on_testing(testing)
