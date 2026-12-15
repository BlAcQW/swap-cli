"""Voice minutes — the prepaid balance that pays for the voice changer.

It is a separate wallet from the video (swap) credit. The server charges each
converted phrase at its real length (to 0.1 s), refunds a phrase that fails, and
expires the whole balance 30 days after the last voice purchase. This module
only parses what the server reports and formats it for people; it never talks
to the network.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, tzinfo
from typing import Any

# English month names on purpose: strftime("%b") follows the OS locale, and the
# rest of the app's text is English.
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
           "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


@dataclass(frozen=True)
class VoiceWallet:
    seconds: int
    expires_at: datetime | None = None  # timezone-aware; None = no expiry reported

    def is_expired(self, now: datetime | None = None) -> bool:
        if self.expires_at is None:
            return False
        return self.expires_at <= (now or datetime.now(UTC))

    def usable(self, now: datetime | None = None) -> bool:
        """True when there is something to spend right now."""
        return self.seconds > 0 and not self.is_expired(now)

    def summary(self, now: datetime | None = None, tz: tzinfo | None = None) -> str:
        """`18 min left · expires 14 Jan` — the part after "Voice: "."""
        if self.expires_at is not None and self.is_expired(now):
            return f"expired {format_day(self.expires_at, now, tz)}"
        if self.seconds <= 0:
            return "no minutes left"
        text = f"{format_voice_time(self.seconds)} left"
        if self.expires_at is not None:
            text += f" · expires {format_day(self.expires_at, now, tz)}"
        return text

    def label(self, now: datetime | None = None, tz: tzinfo | None = None) -> str:
        return f"Voice: {self.summary(now, tz)}"


def format_voice_time(seconds: int) -> str:
    """Whole minutes, rounded down so we never promise time that isn't there;
    seconds only below one minute."""
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds} s"
    return f"{seconds // 60} min"


def format_day(when: datetime, now: datetime | None = None, tz: tzinfo | None = None) -> str:
    """`14 Jan` in the user's local time, with the year only when it isn't this
    year. `tz` defaults to the computer's own time zone."""
    local = when.astimezone(tz)
    today = (now or datetime.now(UTC)).astimezone(tz)
    text = f"{local.day} {_MONTHS[local.month - 1]}"
    if local.year != today.year:
        text += f" {local.year}"
    return text


def parse_iso(value: Any) -> datetime | None:
    """ISO-8601 string → aware datetime. Empty, malformed or missing → None.
    A timestamp without a zone is taken as UTC (what the server sends)."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


def to_seconds(value: Any) -> int:
    """Lenient non-negative int: a missing or garbled number reads as zero
    rather than crashing the balance display."""
    try:
        return max(0, int(float(value)))
    except (TypeError, ValueError, OverflowError):  # OverflowError: "inf"
        return 0


def parse_wallet(raw: Any) -> VoiceWallet | None:
    """The server's `{"seconds": int, "expiresAt": ISO | null}` block, or None
    when the server didn't send one (a backend that predates voice minutes)."""
    if not isinstance(raw, dict):
        return None
    return VoiceWallet(
        seconds=to_seconds(raw.get("seconds")),
        expires_at=parse_iso(raw.get("expiresAt")),
    )
