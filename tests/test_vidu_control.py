"""Vidu S3 control channel: the WebSocket that starts, steers and ends a live
editing session. The socket is faked; a live run against Vidu is a manual check.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from swap_cli.providers import vidu_control as vc

LIVE = vc.ViduLive(
    live_id="7400000000000000123",
    client_secret="se/cret+1",
    ws_url="wss://api.vidu.com/live/s_editing/realtime/7400000000000000123/stream",
    render_uid="render-1",
    rtc={"provider": "artc", "appId": "a", "channelId": "c", "userId": "u", "token": "t"},
    prompt="Replace the person with <Image1>.",
)


class FakeSocket:
    """Stands in for a websockets client connection. `script` decides how the
    'server' answers each message the client sends."""

    def __init__(self, script):
        self.sent: list[dict] = []
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.closed = False
        self._script = script

    async def send(self, text: str) -> None:
        msg = json.loads(text)
        self.sent.append(msg)
        for reply in self._script(msg) or []:
            await self.inbox.put(reply)

    def __aiter__(self):
        return self

    async def __anext__(self):
        item = await self.inbox.get()
        if item is None:
            raise StopAsyncIteration
        return json.dumps(item) if isinstance(item, dict) else item

    async def close(self) -> None:
        self.closed = True
        await self.inbox.put(None)


def ack(msg, success=True, code=""):
    return {
        "type": 2,
        "live_id": msg["live_id"],
        "conn_id": msg["conn_id"],
        "seq_id": msg["seq_id"] + 1,
        "payload": {"conn_init_ack": {"success": success, "error_code": code, "error_msg": code}},
    }


def edit_result(msg, success=True):
    payload = {"source": "editing", "success": success}
    if not success:
        payload.update(code="IMAGE_INVALID", message="bad image")
    return {
        "type": 104,
        "live_id": msg["live_id"],
        "conn_id": msg["conn_id"],
        "seq_id": msg["seq_id"],
        "payload": {"msg": payload},
    }


def happy(msg):
    if msg["type"] == 1:
        return [ack(msg)]
    if msg["type"] == 19:
        return [edit_result(msg)]
    return []


def connector(sock):
    urls: list[str] = []

    async def connect(url, **_kw):
        urls.append(url)
        return sock

    connect.urls = urls
    return connect


def test_messages_follow_vidu_s3_protocol():
    init = json.loads(vc.conn_init_message("L", "c1", 1))
    assert init == {
        "type": 1,
        "live_id": "L",
        "conn_id": "c1",
        "seq_id": 1,
        "payload": {"conn_init": {"version": 1}},
    }
    edit = json.loads(vc.edit_message("L", "c1", 7, "p", ["data:image/png;base64,AA"]))
    assert edit["type"] == 19 and edit["seq_id"] == 7
    assert edit["payload"] == {
        "editing": {"prompt": "p", "images": ["data:image/png;base64,AA"], "enhance": True}
    }
    hangup = json.loads(vc.hangup_message("L", "c1", 9))
    assert hangup["type"] == 5
    assert hangup["payload"] == {"hangup": {"hangup_reason": "user_hangup"}}


def test_control_url_carries_the_session_secret_encoded():
    url = vc.control_url(LIVE.ws_url, "swap-1", LIVE.client_secret)
    parts = urlsplit(url)
    assert parts.path.endswith("/7400000000000000123/stream")
    assert parse_qs(parts.query) == {"conn_id": ["swap-1"], "client_secret": ["se/cret+1"]}


async def test_open_initialises_the_connection():
    sock = FakeSocket(happy)
    control = vc.ViduControl(LIVE, connect=connector(sock))
    await control.open()
    assert sock.sent[0]["type"] == 1
    assert sock.sent[0]["live_id"] == LIVE.live_id
    await control.close()


async def test_open_retries_while_the_renderer_is_not_ready(monkeypatch):
    monkeypatch.setattr(vc, "INIT_RETRY_S", 0.01)
    answers = iter([False, False, True])

    def script(msg):
        if msg["type"] == 1:
            ok = next(answers)
            return [ack(msg, success=ok, code="" if ok else "NOT_READY")]
        return []

    sock = FakeSocket(script)
    control = vc.ViduControl(LIVE, connect=connector(sock))
    await control.open()
    assert [m["type"] for m in sock.sent] == [1, 1, 1]
    await control.close()


async def test_open_gives_up_on_a_fatal_init_error():
    sock = FakeSocket(
        lambda msg: (
            [ack(msg, success=False, code="LIVE_CONN_INIT_FAILED")] if msg["type"] == 1 else []
        )
    )
    control = vc.ViduControl(LIVE, connect=connector(sock))
    with pytest.raises(vc.ViduEndedError):
        await control.open()


async def test_update_sends_the_full_edit_and_waits_for_its_result():
    sock = FakeSocket(happy)
    control = vc.ViduControl(LIVE, connect=connector(sock))
    await control.open()
    await control.update(LIVE.prompt, ["data:image/png;base64,NEW"])
    edit = next(m for m in sock.sent if m["type"] == 19)
    assert edit["payload"]["editing"]["images"] == ["data:image/png;base64,NEW"]
    assert edit["payload"]["editing"]["prompt"] == LIVE.prompt
    await control.close()


async def test_a_refused_update_raises():
    def script(msg):
        if msg["type"] == 1:
            return [ack(msg)]
        if msg["type"] == 19:
            return [edit_result(msg, success=False)]
        return []

    sock = FakeSocket(script)
    control = vc.ViduControl(LIVE, connect=connector(sock))
    await control.open()
    with pytest.raises(RuntimeError, match="bad image"):
        await control.update(LIVE.prompt, ["data:image/png;base64,NEW"])
    await control.close()


async def test_a_moderation_hangup_ends_the_session_as_flagged():
    sock = FakeSocket(happy)
    control = vc.ViduControl(LIVE, connect=connector(sock))
    await control.open()
    await sock.inbox.put(
        {
            "type": 6,
            "live_id": LIVE.live_id,
            "payload": {"hangup": {"hangup_reason": "audit_violation"}},
        }
    )
    await asyncio.wait_for(control.ended.wait(), 1)
    assert control.end_reason == "audit_violation"
    assert control.flagged


async def test_a_closed_socket_ends_the_session():
    sock = FakeSocket(happy)
    control = vc.ViduControl(LIVE, connect=connector(sock))
    await control.open()
    await sock.inbox.put(None)
    await asyncio.wait_for(control.ended.wait(), 1)
    assert not control.flagged


async def test_hangup_tells_vidu_to_stop_billing_then_closes():
    sock = FakeSocket(happy)
    control = vc.ViduControl(LIVE, connect=connector(sock))
    await control.open()
    await control.hangup()
    assert sock.sent[-1]["type"] == 5
    assert sock.closed


def test_live_from_server_answer():
    live = vc.ViduLive.from_server(
        {
            "liveId": "12",
            "clientSecret": "s",
            "wsUrl": "wss://api.vidu.com/live/s_editing/realtime/12/stream",
            "renderUid": "r",
            "rtc": {
                "provider": "artc",
                "appId": "a",
                "channelId": "c",
                "userId": "u",
                "token": "t",
            },
            "prompt": "p",
            "liveDuration": 1800,
        }
    )
    assert live.live_id == "12" and live.render_uid == "r" and live.live_duration == 1800
    with pytest.raises(RuntimeError):
        vc.ViduLive.from_server({"liveId": "12"})
