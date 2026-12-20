"""`swap gui --voice`: a small window that only runs the voice changer.

No face, no camera, no video. It checks the licence like the main app, loads
the licence's own voices and the shared library (with free ▶ Listen samples),
and won't start without voice minutes.
"""

from __future__ import annotations

import asyncio
import threading
import tkinter as tk
from collections.abc import Callable
from typing import Any

import customtkinter as ctk

from . import config, license
from .gui_voice import (
    NO_VOICES,
    blocked_reason,
    default_label,
    fetch_catalog,
    run_async,
    voice_labels,
    wallet_colour,
)
from .gui_windows import SwitchableWindow
from .version import __version__
from .voice_choices import CUSTOM_VOICE_HINT, OWN_LIVE_HINT
from .voice_client import VoiceCatalog, VoiceOption
from .voice_wallet import VoiceWallet

FULL_APP_LINK = "← Full app"


def _check_licence() -> str | None:
    """None when the licence is good, else what to tell the user."""
    try:
        status = run_async(lambda: license.validate(force_online=True))
    except license.LicenseError as err:
        return f"Couldn't verify your licence ({err}) — check your internet connection."
    if not status.valid:
        return (
            f"Licence: {license.explain(status.reason)}. Paste your key in the main "
            "app's ⚙ Settings (swap gui) or run `swap setup`."
        )
    return None


class VoiceOnlyGUI(SwitchableWindow, ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self.title(f"swap voice {__version__}")
        width, height = 460, 680
        self.minsize(420, 640)
        self.update_idletasks()
        x = max(0, (self.winfo_screenwidth() - width) // 2)
        y = max(0, (self.winfo_screenheight() - height) // 2)
        self.geometry(f"{width}x{height}+{x}+{y}")
        self._catalog: VoiceCatalog | None = None
        self._labels: dict[str, VoiceOption] = {}
        self._mics: dict[str, int] = {}
        self._outputs: dict[str, int] = {}
        self._thread: threading.Thread | None = None
        self._stop: Callable[[], None] | None = None
        self._status_var = tk.StringVar(value="Checking your licence…")
        self._build_ui()
        self._refresh_devices()
        self._set_running(False)
        self._start_btn.configure(state="disabled")
        threading.Thread(target=self._load, daemon=True).start()

    # ── UI ────────────────────────────────────────────────────────────

    def _label(self, parent: Any, text: str) -> None:
        ctk.CTkLabel(parent, text=text, anchor="w", font=ctk.CTkFont(size=11)).pack(anchor="w")

    def _build_ui(self) -> None:
        outer = ctk.CTkFrame(self, fg_color="transparent")
        outer.pack(fill="both", expand=True, padx=20, pady=18)
        title = ctk.CTkFrame(outer, fg_color="transparent")
        title.pack(fill="x", pady=(0, 4))
        ctk.CTkLabel(title, text="Voice changer · live", anchor="w",
                     font=ctk.CTkFont(size=18, weight="bold")).pack(side="left")
        self._full_app_btn = ctk.CTkButton(
            title, text=FULL_APP_LINK, height=24, width=10, corner_radius=6,
            fg_color="transparent", hover_color="#1f2937", text_color="#38bdf8",
            font=ctk.CTkFont(size=11), command=self._open_full_app,
        )
        self._full_app_btn.pack(side="right")
        ctk.CTkLabel(
            outer,
            text="Speak normally: each phrase is changed to your chosen voice and "
            "played into the virtual cable. Pick that cable as the microphone in "
            "Zoom / Meet / Discord. Uses voice minutes only — no face swap, so "
            "your video credit is never touched.",
            anchor="w", justify="left", text_color="#6b7280", wraplength=410,
        ).pack(fill="x", pady=(0, 12))

        self._label(outer, "① Voice")
        self._voice_var = tk.StringVar(value="Loading voices…")
        pick = ctk.CTkFrame(outer, fg_color="transparent")
        pick.pack(fill="x", pady=(2, 2))
        pick.columnconfigure(0, weight=1)
        self._voice_dropdown = ctk.CTkComboBox(
            pick, values=[], variable=self._voice_var, state="readonly", height=32,
            command=lambda _v=None: self._listen.set_voice(self._selected_voice()),
        )
        self._voice_dropdown.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        from .gui_voice_listen import ListenControl

        self._listen = ListenControl(pick, outer, schedule=self._post, set_status=self._status,
                                     own_hint=OWN_LIVE_HINT)
        self._listen.button.grid(row=0, column=1)
        ctk.CTkLabel(outer, text=CUSTOM_VOICE_HINT, anchor="w", wraplength=410,
                     text_color="#6b7280", font=ctk.CTkFont(size=10)).pack(fill="x")
        self._wallet_label = ctk.CTkLabel(outer, text="", anchor="w", font=ctk.CTkFont(size=11))
        self._wallet_label.pack(fill="x", pady=(0, 10))

        self._label(outer, "② Microphone")
        self._mic_var = tk.StringVar(value="(no mic found)")
        self._mic_dropdown = ctk.CTkComboBox(outer, values=[], variable=self._mic_var,
                                             state="readonly", height=32)
        self._mic_dropdown.pack(fill="x", pady=(2, 10))

        self._label(outer, "③ Output (virtual cable)")
        out_row = ctk.CTkFrame(outer, fg_color="transparent")
        out_row.pack(fill="x")
        out_row.columnconfigure(0, weight=1)
        self._output_var = tk.StringVar(value="(no output found)")
        self._output_dropdown = ctk.CTkComboBox(out_row, values=[], variable=self._output_var,
                                                state="readonly", height=32)
        self._output_dropdown.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        ctk.CTkButton(out_row, text="↻", width=42, height=32,
                      command=self._refresh_devices).grid(row=0, column=1)

        self._noise_var = tk.BooleanVar(value=config.load().voice_remove_noise)
        self._noise_switch = ctk.CTkSwitch(outer, text="Reduce background noise",
                                           variable=self._noise_var)
        self._noise_switch.pack(anchor="w", pady=(10, 0))

        actions = ctk.CTkFrame(outer, fg_color="transparent")
        actions.pack(fill="x", pady=(14, 0))
        actions.columnconfigure((0, 1), weight=1, uniform="act")
        self._start_btn = ctk.CTkButton(actions, text="▶ Start", command=self._on_start,
                                        height=44, fg_color="#10b981", hover_color="#059669")
        self._start_btn.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self._stop_btn = ctk.CTkButton(actions, text="Stop", command=self._on_stop, height=44,
                                       fg_color="#374151", hover_color="#4b5563")
        self._stop_btn.grid(row=0, column=1, sticky="ew")

        ctk.CTkLabel(outer, textvariable=self._status_var, anchor="w", justify="left",
                     text_color="#9ca3af", wraplength=410).pack(fill="x", pady=(12, 0))

        voucher = ctk.CTkFrame(outer, fg_color="transparent")
        voucher.pack(fill="x", side="bottom", pady=(10, 0))
        voucher.columnconfigure(0, weight=1)
        self._voucher_var = tk.StringVar(value="")
        ctk.CTkEntry(voucher, textvariable=self._voucher_var,
                     placeholder_text="Voucher code (SWAP-CR-…)").grid(
            row=0, column=0, sticky="ew", padx=(0, 8))
        self._redeem_btn = ctk.CTkButton(voucher, text="Redeem", width=90,
                                         command=self._on_redeem)
        self._redeem_btn.grid(row=0, column=1)

    # ── loading ───────────────────────────────────────────────────────

    def _post(self, fn: Callable[[], None]) -> None:
        self.after(0, fn)

    def _status(self, message: str) -> None:
        self._post(lambda: self._status_var.set(message))

    def _load(self, announce: bool = True) -> None:
        """Worker thread: licence first, then the voices. `announce=False`
        keeps whatever the status bar says unless voice can't run."""
        problem = _check_licence()
        if problem:
            self._status(problem)
            return
        try:
            catalog = fetch_catalog()
        except Exception as err:  # CreditsError is already in English
            self._status(f"Couldn't load your voices: {err}")
            return
        self._post(lambda: self._apply_catalog(catalog, announce))

    def _apply_catalog(self, catalog: VoiceCatalog, announce: bool) -> None:
        self._catalog = catalog
        self._labels = voice_labels(catalog)
        values = list(self._labels) or [NO_VOICES]
        self._voice_dropdown.configure(values=values)
        self._voice_var.set(default_label(self._labels, config.load().last_voice_id) or NO_VOICES)
        self._listen.set_voice(self._selected_voice())
        self._show_wallet(catalog.wallet)
        reason = blocked_reason(catalog, self._selected_voice())
        if reason:
            self._status_var.set(f"Voice is off: {reason}.")
        elif announce:
            self._status_var.set("Ready.")
        running = self._thread is not None and self._thread.is_alive()
        if not running:
            self._start_btn.configure(state="disabled" if reason else "normal")

    def _show_wallet(self, wallet: VoiceWallet) -> None:
        self._wallet_label.configure(text=wallet.label(), text_color=wallet_colour(wallet))

    def _refresh_devices(self) -> None:
        from . import voice_router

        inputs, outputs = voice_router.list_audio_devices()
        self._mics = {f"{d['name']} (#{d['index']})": int(d["index"]) for d in inputs}
        self._outputs = {f"{d['name']} (#{d['index']})": int(d["index"]) for d in outputs}
        cfg = config.load()
        mic = voice_router.pick_input_device(cfg.last_microphone)
        cable = voice_router.pick_output_device(cfg.last_voice_output)
        self._fill(self._mic_dropdown, self._mic_var, self._mics, mic, "(no mic found)")
        self._fill(self._output_dropdown, self._output_var, self._outputs, cable,
                   "(no output found)")

    @staticmethod
    def _fill(box: Any, var: tk.StringVar, labels: dict[str, int], pick: dict | None,
              empty: str) -> None:
        box.configure(values=list(labels) or [empty])
        chosen = f"{pick['name']} (#{pick['index']})" if pick else None
        var.set(chosen if chosen in labels else next(iter(labels), empty))

    def _selected_voice(self) -> VoiceOption | None:
        return self._labels.get(self._voice_var.get())

    # ── start / stop ──────────────────────────────────────────────────

    def _on_start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        voice = self._selected_voice()
        reason = blocked_reason(self._catalog, voice)
        mic = self._mics.get(self._mic_var.get())
        output = self._outputs.get(self._output_var.get())
        if reason or voice is None or self._catalog is None:
            self._status_var.set(f"Voice is off: {reason}.")
            return
        if output is None:
            self._status_var.set("Pick an output — install VB-Cable / BlackHole for calls.")
            return
        config.update(last_voice_id=voice.voice_id, last_microphone=mic,
                      last_voice_output=output,
                      voice_remove_noise=bool(self._noise_var.get()))
        self._set_running(True)
        self._thread = threading.Thread(
            target=self._worker, args=(voice, mic, output, self._catalog), daemon=True
        )
        self._thread.start()

    def _worker(self, voice: VoiceOption, mic: int | None, output: int,
                catalog: VoiceCatalog) -> None:
        from .voice_track import VoiceTrack, VoiceTrackOptions

        problem = _check_licence()  # every start, like the main app's Live
        if problem:
            self._status(problem)
            self._post(lambda: self._set_running(False))
            return
        track = VoiceTrack(
            VoiceTrackOptions(voice_id=voice.voice_id, voice_name=voice.name,
                              microphone_device=mic, output_device=output,
                              remove_noise=bool(self._noise_var.get())),
            catalog=catalog,
        )

        async def _runner() -> None:
            loop = asyncio.get_running_loop()
            stop_evt = asyncio.Event()
            self._stop = lambda: loop.call_soon_threadsafe(stop_evt.set)
            track.start(on_status=self._status,
                        on_wallet=lambda w: self._post(lambda: self._show_wallet(w)))
            waiters = (asyncio.create_task(stop_evt.wait()), asyncio.create_task(track.wait()))
            await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
            await track.stop()
            for waiter in waiters:
                waiter.cancel()
            await asyncio.gather(*waiters, return_exceptions=True)

        try:
            run_async(_runner)
        except Exception as err:  # never leave the window stuck
            self._status(f"Voice stopped: {err}")
        finally:
            self._stop = None
            self._post(lambda: self._on_stopped(track.stop_code))

    def _on_stop(self) -> None:
        if self._stop is not None:
            self._stop()
        self._stop_btn.configure(state="disabled", text="Stopping…")

    def _on_stopped(self, stop_code: str | None) -> None:
        self._set_running(False)
        if stop_code is None:
            self._status_var.set("Stopped.")
        # Fresh balance (and voice list, in case a voice was unassigned).
        threading.Thread(target=self._load, args=(False,), daemon=True).start()

    def _set_running(self, running: bool) -> None:
        self._start_btn.configure(state="disabled" if running else "normal")
        self._stop_btn.configure(state="normal" if running else "disabled", text="Stop")
        for box in (self._voice_dropdown, self._mic_dropdown, self._output_dropdown):
            box.configure(state="disabled" if running else "readonly")
        self._noise_switch.configure(state="disabled" if running else "normal")
        self._full_app_btn.configure(state="disabled" if running else "normal")
        self._listen.set_busy(running)  # the mic would pick the sample up

    def _open_full_app(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._status_var.set("Stop the voice changer first, then open the full app.")
            return
        from .gui_windows import FULL, switch_to

        self._listen.stop()
        switch_to(self, FULL)

    # ── voucher ───────────────────────────────────────────────────────

    def _on_redeem(self) -> None:
        code = self._voucher_var.get().strip()
        if not code:
            self._status_var.set("Enter a voucher code first.")
            return
        self._redeem_btn.configure(state="disabled")
        self._status_var.set("Redeeming…")

        def _work() -> None:
            from . import credits

            try:
                result = run_async(lambda: credits.redeem(code))
            except Exception as err:  # CreditsError is already in English
                self._status(str(err))
            else:
                self._status(result.message)
                self._post(lambda: self._voucher_var.set(""))
                self._load(announce=False)
            finally:
                self._post(lambda: self._redeem_btn.configure(state="normal"))

        threading.Thread(target=_work, daemon=True).start()
