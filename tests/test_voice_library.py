"""The voice library: parsing the new /voice/list fields (and an older
server's), how voices are labelled, and when ▶ Listen is allowed."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from swap_cli import voice_client  # noqa: E402
from swap_cli.voice_choices import (  # noqa: E402
    BUSY_HINT,
    NO_SAMPLE_HINT,
    OWN_LIVE_HINT,
    OWN_TEST_HINT,
    SAMPLE_HINT,
    default_label,
    info_text,
    listen_state,
    short_description,
    voice_label,
    voice_labels,
)
from swap_cli.voice_client import VoiceCatalog, VoiceOption  # noqa: E402
from swap_cli.voice_wallet import VoiceWallet  # noqa: E402

ROGER_DESC = "American · male · middle-aged · Laid-back, casual, resonant"
AMA = VoiceOption("own-ama", "Ama")
ROGER = VoiceOption("lib-roger", "Roger", "library", ROGER_DESC, True)
SARAH = VoiceOption("lib-sarah", "Sarah", "library", "", False)


# ── parsing ───────────────────────────────────────────────────────────────


def test_new_server_shape_is_parsed_with_own_voices_first() -> None:
    catalog = voice_client.parse_catalog({"voices": [
        {"voiceId": "lib-roger", "name": "Roger", "kind": "library",
         "description": ROGER_DESC, "preview": True},
        {"voiceId": "own-ama", "name": "Ama", "kind": "own", "description": "",
         "preview": False},
        {"voiceId": "lib-sarah", "name": "Sarah", "kind": "library", "description": "",
         "preview": False},
    ]})
    assert catalog.voices == (AMA, ROGER, SARAH)
    assert catalog.voices[1].is_library and not catalog.voices[0].is_library


def test_an_older_server_without_the_new_fields_means_own_voices() -> None:
    catalog = voice_client.parse_catalog({"voices": [{"voiceId": "v1", "name": "Ama"}]})
    voice = catalog.voices[0]
    assert (voice.kind, voice.description, voice.preview) == ("own", "", False)


@pytest.mark.parametrize(
    "item,expected",
    [
        ({"kind": "LIBRARY"}, "own"),  # unknown kind → own (the safe side)
        ({"kind": None}, "own"),
        ({"description": 42}, ""),
        ({"description": "  Calm  "}, "Calm"),
        ({"preview": "yes"}, False),
        ({"preview": 1}, False),
    ],
)
def test_garbled_fields_get_safe_defaults(item: dict, expected: object) -> None:
    catalog = voice_client.parse_catalog({"voices": [{"voiceId": "v", "name": "N", **item}]})
    voice = catalog.voices[0]
    key = next(iter(item))
    assert getattr(voice, key) == expected


# ── labels ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "description,expected",
    [
        (ROGER_DESC, "American male, laid-back"),
        ("British · female", "British female"),
        ("Deep and warm", "Deep and warm"),
        ("", ""),
        ("A " * 40, ("A " * 40)[:41].rstrip(" ,") + "…"),
    ],
)
def test_short_description(description: str, expected: str) -> None:
    assert short_description(description) == expected


def test_voice_labels_mark_own_and_describe_library() -> None:
    assert voice_label(AMA) == "★ Ama (your voice)"
    assert voice_label(ROGER) == "Roger — American male, laid-back"
    assert voice_label(SARAH) == "Sarah"


def test_labels_map_back_exactly_even_with_twins_and_any_order() -> None:
    twin = VoiceOption("lib-roger-2", "Roger", "library", ROGER_DESC, True)
    labels = voice_labels(VoiceCatalog(voices=(ROGER, twin, AMA), wallet=VoiceWallet(0)))
    assert list(labels) == [
        "★ Ama (your voice)",
        "Roger — American male, laid-back",
        "Roger — American male, laid-back (2)",
    ]
    assert labels["Roger — American male, laid-back (2)"] is twin
    assert default_label(labels, "lib-roger-2") == "Roger — American male, laid-back (2)"


# ── ▶ Listen rules ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "voice,busy,active,expected",
    [
        (ROGER, False, False, ("normal", "▶ Listen", SAMPLE_HINT)),
        (ROGER, True, False, ("disabled", "▶ Listen", BUSY_HINT)),
        (ROGER, False, True, ("normal", "■ Stop", "Playing the sample on your speakers…")),
        (SARAH, False, False, ("disabled", "▶ Listen", NO_SAMPLE_HINT)),
        (AMA, False, False, ("disabled", "▶ Listen", OWN_TEST_HINT)),
        (AMA, True, False, ("disabled", "▶ Listen", OWN_TEST_HINT)),
        (None, False, False, ("disabled", "▶ Listen", "")),
    ],
)
def test_listen_state(voice, busy, active, expected) -> None:  # type: ignore[no-untyped-def]
    assert listen_state(voice, busy=busy, active=active) == expected


def test_listen_never_needs_voice_minutes() -> None:
    """Samples are free: nothing in the rule looks at the wallet."""
    assert listen_state(ROGER, busy=False, active=False)[0] == "normal"


def test_voice_only_window_has_its_own_hint_for_own_voices() -> None:
    assert listen_state(AMA, busy=False, active=False, own_hint=OWN_LIVE_HINT)[2] == OWN_LIVE_HINT


def test_info_text_shows_the_description_then_the_hint() -> None:
    assert info_text(ROGER, SAMPLE_HINT) == f"{ROGER_DESC}\n{SAMPLE_HINT}"
    assert info_text(ROGER, "") == ROGER_DESC
    assert info_text(AMA, OWN_TEST_HINT) == OWN_TEST_HINT
    assert info_text(None, "") == ""
