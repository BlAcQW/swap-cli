"""Pure helpers behind the GUI's voice section (no tk root needed)."""

from __future__ import annotations

import sys
import types
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

if "customtkinter" not in sys.modules:
    # The same stub test_settings_modal installs (whichever test runs first
    # wins), so neither needs a real tk root.
    stub = types.ModuleType("customtkinter")
    for name in ("CTkFrame", "CTkLabel", "CTkButton", "CTkSwitch", "CTkComboBox", "CTkEntry",
                 "CTkOptionMenu", "CTkTextbox", "CTkSegmentedButton", "CTkScrollableFrame"):
        setattr(stub, name, MagicMock)
    stub.CTk = type("CTk", (object,), {})  # type: ignore[attr-defined]
    stub.CTkToplevel = type("CTkToplevel", (object,), {})  # type: ignore[attr-defined]
    stub.CTkFont = lambda *a, **k: MagicMock()  # type: ignore[attr-defined]
    stub.CTkImage = MagicMock  # type: ignore[attr-defined]
    stub.set_appearance_mode = lambda *a, **k: None  # type: ignore[attr-defined]
    stub.set_default_color_theme = lambda *a, **k: None  # type: ignore[attr-defined]
    sys.modules["customtkinter"] = stub

from swap_cli import gui_voice  # noqa: E402
from swap_cli.voice_client import VoiceCatalog, VoiceOption  # noqa: E402
from swap_cli.voice_wallet import VoiceWallet  # noqa: E402

ARIA = VoiceOption("v1", "Aria")
BO = VoiceOption("v2", "Bo")
CATALOG = VoiceCatalog(voices=(ARIA, BO), wallet=VoiceWallet(600))


def test_labels_mark_own_voices_and_repeats_stay_pickable() -> None:
    twin = VoiceOption("v3", "Aria")
    labels = gui_voice.voice_labels(VoiceCatalog(voices=(ARIA, BO, twin), wallet=VoiceWallet(1)))
    assert list(labels) == ["★ Aria (your voice)", "★ Bo (your voice)",
                            "★ Aria (your voice) (2)"]
    assert labels["★ Aria (your voice) (2)"] is twin


def test_default_label_remembers_the_last_voice_if_still_assigned() -> None:
    labels = gui_voice.voice_labels(CATALOG)
    assert gui_voice.default_label(labels, "v2") == "★ Bo (your voice)"
    assert gui_voice.default_label(labels, "rvc-old-voice") == "★ Aria (your voice)"
    assert gui_voice.default_label({}, "v1") is None


def test_blocked_reason_explains_why_voice_cannot_run() -> None:
    assert gui_voice.blocked_reason(CATALOG, ARIA) is None
    assert gui_voice.blocked_reason(None, None) == "voice list not loaded yet"
    empty = VoiceCatalog(voices=(), wallet=VoiceWallet(600))
    assert "contact support" in gui_voice.blocked_reason(empty, None)  # type: ignore[operator]
    assert gui_voice.blocked_reason(CATALOG, None) == "pick a voice first"
    broke = VoiceCatalog(voices=(ARIA,), wallet=VoiceWallet(0))
    assert "run out" in gui_voice.blocked_reason(broke, ARIA)  # type: ignore[operator]
    lapsed = VoiceCatalog(voices=(ARIA,), wallet=VoiceWallet(60, datetime(2020, 1, 1, tzinfo=UTC)))
    assert "expired" in gui_voice.blocked_reason(lapsed, ARIA)  # type: ignore[operator]


def test_wallet_colour_warns_when_low_or_empty() -> None:
    assert gui_voice.wallet_colour(None) == "#9ca3af"
    assert gui_voice.wallet_colour(VoiceWallet(0)) == "#ef4444"
    assert gui_voice.wallet_colour(VoiceWallet(60)) == "#f59e0b"
    assert gui_voice.wallet_colour(VoiceWallet(600)) == "#22c55e"


def test_run_async_runs_a_coroutine_on_a_private_loop() -> None:
    async def answer() -> int:
        return 42

    assert gui_voice.run_async(answer) == 42


def test_fetch_catalog_uses_the_voice_client(monkeypatch) -> None:
    from swap_cli import voice_client

    async def _list(client=None):  # type: ignore[no-untyped-def]
        return CATALOG

    monkeypatch.setattr(voice_client, "list_voices", _list)
    assert gui_voice.fetch_catalog() is CATALOG


def test_test_hint_says_it_costs_voice_minutes() -> None:
    assert "voice minutes" in gui_voice.TEST_HINT.lower()


def test_sync_note_and_offset_wording() -> None:
    from swap_cli import gui_voice_sync

    assert gui_voice_sync.sync_note(5.0) == (
        "Everyone on the call sees and hears you about 5 seconds late."
    )
    assert gui_voice_sync.sync_note(7.5).endswith("about 7.5 seconds late.")
    assert gui_voice_sync.offset_text(0.0) == "Lip-sync fine-tune: none"
    assert gui_voice_sync.offset_text(0.3) == "Lip-sync fine-tune: video 0.3 s later"
    assert gui_voice_sync.offset_text(-1.2) == "Lip-sync fine-tune: video 1.2 s earlier"


def test_a_library_only_list_does_not_send_people_to_support() -> None:
    """With nothing assigned to the licence the list still holds the library:
    'contact support' only shows when the whole list is empty."""
    roger = VoiceOption("lib-roger", "Roger", "library", "American · male", True)
    library_only = VoiceCatalog(voices=(roger,), wallet=VoiceWallet(600))
    assert gui_voice.blocked_reason(library_only, roger) is None
    empty = VoiceCatalog(voices=(), wallet=VoiceWallet(600))
    assert "contact support" in gui_voice.blocked_reason(empty, None)  # type: ignore[operator]
