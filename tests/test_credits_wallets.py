"""Two wallets: video credit and voice minutes — balance parsing, the redeem
request/answer, and what the user is told was topped up. HTTP is mocked with
httpx.MockTransport."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import ClassVar

import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from swap_cli import config, credits  # noqa: E402
from swap_cli.voice_wallet import VoiceWallet  # noqa: E402

VOICE = {"seconds": 1200, "expiresAt": "2027-01-13T12:00:00Z"}


@pytest.fixture(autouse=True)
def _licence(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "config_path", lambda: tmp_path / "config.toml")
    config.update(license_key="SWAP-CLI-AAAA", license_mode="managed", machine_id="m" * 32)


@pytest.fixture
def server(monkeypatch):  # type: ignore[no-untyped-def]
    """Routes every httpx.AsyncClient through a MockTransport; tests set
    `server.reply` and read `server.requests`."""

    class _Server:
        reply: httpx.Response = httpx.Response(200, json={"success": True, "data": {}})
        requests: ClassVar[list[dict]] = []

        def handle(self, request: httpx.Request) -> httpx.Response:
            self.requests.append({"path": request.url.path, **json.loads(request.content)})
            return self.reply

    srv = _Server()
    srv.requests = []
    real = httpx.AsyncClient
    transport = httpx.MockTransport(srv.handle)
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda *a, **k: real(*a, **{**k, "transport": transport})
    )
    return srv


def _ok(data: dict) -> httpx.Response:
    return httpx.Response(200, json={"success": True, "data": data})


async def test_balance_includes_voice_minutes(server) -> None:  # type: ignore[no-untyped-def]
    server.reply = _ok({"tokens": 240, "tokensPerSec": 1, "seconds": 240, "voice": VOICE})
    bal = await credits.balance()
    assert bal.seconds == 240
    assert bal.voice is not None and bal.voice.seconds == 1200
    lines = bal.lines()
    assert lines[0] == "Video: 4m 00s left"
    assert lines[1].startswith("Voice: 20 min left · expires 13 Jan")


async def test_an_old_backend_without_voice_hides_the_voice_line(server) -> None:  # type: ignore[no-untyped-def]
    server.reply = _ok({"tokens": 60, "tokensPerSec": 1, "seconds": 60})
    bal = await credits.balance()
    assert bal.voice is None
    assert bal.lines() == ["Video: 1m 00s left"]


async def test_redeem_tells_the_server_which_wallets_this_app_knows(server) -> None:  # type: ignore[no-untyped-def]
    server.reply = _ok({"kind": "swap", "credited": 600, "balance": 900,
                        "tokensPerSec": 1, "seconds": 900, "voice": VOICE})
    await credits.redeem("  swap-cr-abcd ")
    sent = server.requests[0]
    assert sent["path"] == "/api/cli/voucher/redeem"
    assert sent["code"] == "SWAP-CR-ABCD"
    assert sent["wallets"] == ["swap", "voice"]
    assert sent["licenseKey"] == "SWAP-CLI-AAAA"


async def test_a_voice_voucher_says_voice_was_topped_up(server) -> None:  # type: ignore[no-untyped-def]
    server.reply = _ok({"kind": "voice", "credited": 1200, "balance": 1200,
                        "tokensPerSec": 2, "seconds": 300, "voice": VOICE})
    result = await credits.redeem("SWAP-CR-VOICE")
    assert result.kind == "voice"
    assert result.credited_seconds == 1200
    assert result.message.startswith("Added 20 min of voice. Voice: 20 min left · expires")
    # `balance` was the voice wallet — swap credit comes from `seconds`.
    assert result.balance.seconds == 300
    assert result.balance.tokens == 600
    assert result.balance.voice == VoiceWallet(1200, result.balance.voice.expires_at)  # type: ignore[union-attr]


async def test_a_video_voucher_says_video_was_topped_up(server) -> None:  # type: ignore[no-untyped-def]
    server.reply = _ok({"kind": "swap", "credited": 600, "balance": 1800,
                        "tokensPerSec": 2, "seconds": 900, "voice": VOICE})
    result = await credits.redeem("SWAP-CR-VIDEO")
    assert result.kind == "swap"
    assert result.message == "Added 10m 00s of video credit. Video: 15m 00s left"
    assert result.balance.tokens == 1800
    assert result.balance.voice is not None


async def test_an_old_backend_reply_still_works(server) -> None:  # type: ignore[no-untyped-def]
    server.reply = _ok({"balance": 240, "tokensPerSec": 1, "seconds": 240})
    result = await credits.redeem("SWAP-CR-OLD")
    assert result.kind == "swap"
    assert result.credited_seconds is None
    assert result.message == "Credit added. Video: 4m 00s left"
    assert result.balance.voice is None


async def test_voice_voucher_without_wallet_details() -> None:
    result = credits.Redemption("voice", None, credits.Balance(0, 1.0, 0, None))
    assert result.message == "Voice minutes added."


async def test_app_update_required_is_explained(server) -> None:  # type: ignore[no-untyped-def]
    server.reply = httpx.Response(400, json={"success": False, "error": "app_update_required"})
    with pytest.raises(credits.CreditsError) as excinfo:
        await credits.redeem("SWAP-CR-VOICE")
    assert excinfo.value.code == "app_update_required"
    assert excinfo.value.status == 400
    assert "update the app" in str(excinfo.value)


async def test_garbled_numbers_do_not_crash_the_balance(server) -> None:  # type: ignore[no-untyped-def]
    server.reply = _ok({"tokens": "lots", "tokensPerSec": "fast", "seconds": None,
                        "voice": {"seconds": "x"}})
    bal = await credits.balance()
    assert (bal.tokens, bal.tokens_per_sec, bal.seconds) == (0, 1.0, 0)
    assert bal.voice == VoiceWallet(0)
