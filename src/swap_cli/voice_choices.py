"""How voices are shown and when a sample can be played — pure functions the
GUI windows and their tests share (no tk here).

The list holds the licence's own custom voices first ("★ Ama (your voice)"),
then the shared library ("Roger — American male, laid-back"). Labels map back
to voices exactly, even when two voices share a name.
"""

from __future__ import annotations

from .voice_client import VoiceCatalog, VoiceOption

SHORT_LIMIT = 42
OWN_TEST_HINT = "Use Test voice to hear your own voice"
OWN_LIVE_HINT = "This is your own voice — start the voice changer to hear it"
BUSY_HINT = "Stop the call or the test to listen to samples"
NO_SAMPLE_HINT = "No sample for this voice"
SAMPLE_HINT = "Free sample — plays on your speakers"
PLAYING_HINT = "Playing the sample on your speakers…"
CUSTOM_VOICE_HINT = "Like none of these? Ask support for a custom voice made just for you."


def short_description(description: str, limit: int = SHORT_LIMIT) -> str:
    """"American · male · middle-aged · Laid-back, casual" → "American male,
    laid-back". Anything not in that shape is just shortened."""
    parts = [p.strip() for p in description.split("·") if p.strip()]
    if len(parts) >= 2:
        text = f"{parts[0]} {parts[1]}"
        if len(parts) >= 3:
            first_trait = parts[-1].split(",")[0].strip()
            if first_trait:
                text += f", {first_trait.lower()}"
    else:
        text = description.strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip(" ,") + "…"


def voice_label(option: VoiceOption) -> str:
    name = option.name or option.voice_id
    if not option.is_library:
        return f"★ {name} (your voice)"
    short = short_description(option.description)
    return f"{name} — {short}" if short else name


def voice_labels(catalog: VoiceCatalog) -> dict[str, VoiceOption]:
    """Dropdown label → voice, own voices first. A repeated label gets a
    number so every voice stays pickable."""
    labels: dict[str, VoiceOption] = {}
    for option in sorted(catalog.voices, key=lambda v: v.is_library):
        base = voice_label(option)
        label, n = base, 2
        while label in labels:
            label = f"{base} ({n})"
            n += 1
        labels[label] = option
    return labels


def default_label(labels: dict[str, VoiceOption], last_voice_id: str | None) -> str | None:
    """The remembered voice if it's still on the list, else the first one."""
    for label, option in labels.items():
        if option.voice_id == last_voice_id:
            return label
    return next(iter(labels), None)


def listen_state(
    voice: VoiceOption | None,
    *,
    busy: bool,
    active: bool,
    own_hint: str = OWN_TEST_HINT,
) -> tuple[str, str, str]:
    """(button state, button text, hint) for the ▶ Listen button.

    `active`: a sample is loading or playing (the button then stops it).
    `busy`: a call or a voice test holds the microphone — a sample from the
    speakers would be picked up and changed into the call, so no samples then.
    """
    if active:
        return "normal", "■ Stop", PLAYING_HINT
    if voice is None:
        return "disabled", "▶ Listen", ""
    if not voice.is_library:
        return "disabled", "▶ Listen", own_hint
    if busy:
        return "disabled", "▶ Listen", BUSY_HINT
    if not voice.preview:
        return "disabled", "▶ Listen", NO_SAMPLE_HINT
    return "normal", "▶ Listen", SAMPLE_HINT


def info_text(voice: VoiceOption | None, hint: str) -> str:
    """The line under the list: what the voice is, then what Listen will do."""
    if voice is not None and voice.is_library and voice.description:
        return f"{voice.description}\n{hint}" if hint else voice.description
    return hint
