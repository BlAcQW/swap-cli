"""Voice minutes: parsing what the server says and showing it to people."""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from swap_cli.voice_wallet import (  # noqa: E402
    VoiceWallet,
    format_day,
    format_voice_time,
    parse_iso,
    parse_wallet,
    to_seconds,
)

NOW = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)
JAN_14 = datetime(2027, 1, 14, 12, 0, tzinfo=UTC)


def test_label_matches_the_product_wording() -> None:
    wallet = VoiceWallet(18 * 60 + 40, datetime(2026, 12, 30, 12, tzinfo=UTC))
    assert wallet.label(now=NOW, tz=UTC) == "Voice: 18 min left · expires 30 Dec"


def test_expiry_in_another_year_shows_the_year() -> None:
    assert VoiceWallet(600, JAN_14).summary(now=NOW, tz=UTC) == (
        "10 min left · expires 14 Jan 2027"
    )


def test_no_expiry_reported() -> None:
    assert VoiceWallet(600).summary(now=NOW) == "10 min left"


def test_empty_and_expired_wallets() -> None:
    assert VoiceWallet(0).summary(now=NOW) == "no minutes left"
    expired = VoiceWallet(300, NOW - timedelta(days=1))
    assert expired.is_expired(NOW)
    assert not expired.usable(NOW)
    assert expired.summary(now=NOW, tz=UTC) == "expired 13 Dec"


def test_usable_needs_seconds_and_no_expiry() -> None:
    assert VoiceWallet(1, NOW + timedelta(days=1)).usable(NOW)
    assert not VoiceWallet(0, NOW + timedelta(days=1)).usable(NOW)
    assert VoiceWallet(5).usable(NOW)
    assert VoiceWallet(5).is_expired(NOW) is False


@pytest.mark.parametrize(
    "seconds,expected",
    [(0, "0 s"), (45, "45 s"), (60, "1 min"), (119, "1 min"), (1200, "20 min"), (-3, "0 s")],
)
def test_voice_time_rounds_down_to_whole_minutes(seconds: int, expected: str) -> None:
    assert format_voice_time(seconds) == expected


def test_day_uses_the_local_time_zone() -> None:
    late = datetime(2026, 12, 31, 23, 30, tzinfo=UTC)
    plus_two = __import__("datetime").timezone(timedelta(hours=2))
    assert format_day(late, now=NOW, tz=UTC) == "31 Dec"
    assert format_day(late, now=NOW, tz=plus_two) == "1 Jan 2027"


@pytest.mark.parametrize(
    "value,expected",
    [
        ("2027-01-14T12:00:00Z", JAN_14),
        ("2027-01-14T12:00:00.000Z", JAN_14),
        ("2027-01-14T13:00:00+01:00", JAN_14),
        ("2027-01-14T12:00:00", JAN_14),  # no zone → UTC
        ("", None),
        ("   ", None),
        ("not a date", None),
        (None, None),
        (12345, None),
    ],
)
def test_parse_iso(value: object, expected: datetime | None) -> None:
    assert parse_iso(value) == expected


@pytest.mark.parametrize(
    "value,expected", [(5, 5), ("7", 7), (3.9, 3), (-2, 0), (None, 0), ("x", 0)]
)
def test_to_seconds_is_lenient(value: object, expected: int) -> None:
    assert to_seconds(value) == expected


def test_parse_wallet() -> None:
    assert parse_wallet({"seconds": 1080, "expiresAt": "2027-01-14T12:00:00Z"}) == (
        VoiceWallet(1080, JAN_14)
    )
    assert parse_wallet({"seconds": 0, "expiresAt": None}) == VoiceWallet(0, None)
    assert parse_wallet({}) == VoiceWallet(0, None)
    # A backend from before voice minutes sends nothing at all.
    assert parse_wallet(None) is None
    assert parse_wallet("garbage") is None


def test_to_seconds_survives_infinity_and_huge_numbers() -> None:
    """Review #9: float('inf') raised OverflowError."""
    assert to_seconds("inf") == 0
    assert to_seconds(float("-inf")) == 0
    assert to_seconds("nan") == 0
