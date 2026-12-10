"""Vidu S3 live editing: the control channel.

Our backend creates the live session on its key and hands the app the
session's credentials (`ViduLive`). The app then speaks Vidu's WebSocket
protocol directly with the session's `client_secret`:

* type 1 `conn_init` → type 2 ack. NOT_READY while the renderer boots: resend.
* type 19 edit (full prompt + reference images) → type 104 result, same seq_id.
* type 5 hangup from us; type 6 hangup from Vidu (audit_violation = moderation).

The video itself flows through an RTC room (see vidu_bridge.py), not here.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlencode

INIT_RETRY_S = 2.5
INIT_BUDGET_S = 60.0
UPDATE_TIMEOUT_S = 30.0
_FATAL_INIT = {"LIVE_CONN_INIT_FAILED", "LIVE_NOT_FOUND", "LIVE_ENDED", "UNAUTHORIZED"}


class ViduEndedError(RuntimeError):
    """The live session ended or could not start."""


@dataclass(frozen=True)
class ViduLive:
    """One Vidu live session, as our backend's `session/vidu/start` returns it."""

    live_id: str
    client_secret: str
    ws_url: str
    render_uid: str
    rtc: dict[str, Any]
    prompt: str
    live_duration: int | None = None
    resolution: str = "720p"

    @classmethod
    def from_server(cls, data: dict[str, Any]) -> ViduLive:
        rtc = data.get("rtc")
        live = cls(
            live_id=str(data.get("liveId") or ""),
            client_secret=str(data.get("clientSecret") or ""),
            ws_url=str(data.get("wsUrl") or ""),
            render_uid=str(data.get("renderUid") or ""),
            rtc=dict(rtc) if isinstance(rtc, dict) else {},
            prompt=str(data.get("prompt") or ""),
            live_duration=int(data["liveDuration"]) if data.get("liveDuration") else None,
            resolution=str(data.get("resolution") or "720p"),
        )
        required = (live.live_id, live.client_secret, live.ws_url, live.render_uid, live.prompt)
        if not all(required) or not live.rtc.get("token"):
            raise RuntimeError("The engine answered without session details — try again.")
        return live


def _message(msg_type: int, live_id: str, conn_id: str, seq: int, payload: dict[str, Any]) -> str:
    return json.dumps(
        {
            "type": msg_type,
            "live_id": live_id,
            "conn_id": conn_id,
            "seq_id": seq,
            "payload": payload,
        }
    )


def conn_init_message(live_id: str, conn_id: str, seq: int) -> str:
    return _message(1, live_id, conn_id, seq, {"conn_init": {"version": 1}})


def edit_message(
    live_id: str, conn_id: str, seq: int, prompt: str, images: list[str], enhance: bool = True
) -> str:
    editing = {"prompt": prompt, "images": list(images), "enhance": enhance}
    return _message(19, live_id, conn_id, seq, {"editing": editing})


def hangup_message(live_id: str, conn_id: str, seq: int) -> str:
    return _message(5, live_id, conn_id, seq, {"hangup": {"hangup_reason": "user_hangup"}})


def control_url(ws_url: str, conn_id: str, client_secret: str) -> str:
    return f"{ws_url}?{urlencode({'conn_id': conn_id, 'client_secret': client_secret})}"


async def _default_connect(url: str, **kwargs: Any) -> Any:
    from websockets.asyncio.client import connect

    return await connect(url, **kwargs)


@dataclass
class ViduControl:
    """The control WebSocket of one live session."""

    live: ViduLive
    connect: Any = _default_connect
    conn_id: str = field(default_factory=lambda: f"swap-{uuid.uuid4().hex[:12]}")

    def __post_init__(self) -> None:
        self.ended = asyncio.Event()
        self.end_reason: str | None = None
        self._ws: Any = None
        self._seq = 0
        self._reader: asyncio.Task[Any] | None = None
        self._init_acks: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._results: dict[int, asyncio.Future[dict[str, Any]]] = {}

    @property
    def flagged(self) -> bool:
        return self.end_reason == "audit_violation"

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    async def open(self) -> None:
        """Connect and initialise. Vidu answers NOT_READY until the renderer is
        up, so init is resent every INIT_RETRY_S within INIT_BUDGET_S."""
        url = control_url(self.live.ws_url, self.conn_id, self.live.client_secret)
        self._ws = await self.connect(url, open_timeout=20, max_size=32 * 1024 * 1024)
        self._reader = asyncio.ensure_future(self._read())
        loop = asyncio.get_running_loop()
        deadline = loop.time() + INIT_BUDGET_S
        while True:
            await self._ws.send(
                conn_init_message(self.live.live_id, self.conn_id, self._next_seq())
            )
            try:
                ack = await asyncio.wait_for(self._init_acks.get(), timeout=15.0)
            except TimeoutError as err:
                await self.close()
                raise ViduEndedError("The engine didn't answer — try again.") from err
            if ack.get("success") is True:
                return
            code = str(ack.get("error_code") or "")
            if code in _FATAL_INIT or loop.time() + INIT_RETRY_S > deadline:
                await self.close()
                raise ViduEndedError(
                    f"The engine couldn't start this session ({code or 'no reason'})."
                )
            await asyncio.sleep(INIT_RETRY_S)

    async def _read(self) -> None:
        try:
            async for raw in self._ws:
                self._dispatch(raw)
        except Exception:
            pass
        finally:
            if self.end_reason is None:
                self.end_reason = "disconnected"
            self.ended.set()
            for fut in self._results.values():
                if not fut.done():
                    fut.set_exception(ViduEndedError("The engine session ended."))

    def _dispatch(self, raw: Any) -> None:
        try:
            msg = json.loads(raw)
        except (TypeError, ValueError):
            return
        payload = msg.get("payload") or {}
        kind = msg.get("type")
        if kind == 2:
            self._init_acks.put_nowait(payload.get("conn_init_ack") or {})
        elif kind == 104:
            fut = self._results.pop(int(msg.get("seq_id") or 0), None)
            if fut is not None and not fut.done():
                fut.set_result(payload.get("msg") or {})
        elif kind == 6:
            self.end_reason = str((payload.get("hangup") or {}).get("hangup_reason") or "hangup")
            self.ended.set()

    async def update(self, prompt: str, images: list[str]) -> None:
        """Replace the edit (prompt + reference images) in the running session."""
        if self._ws is None or self.ended.is_set():
            raise ViduEndedError("The engine session has ended.")
        seq = self._next_seq()
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._results[seq] = fut
        await self._ws.send(edit_message(self.live.live_id, self.conn_id, seq, prompt, images))
        result = await asyncio.wait_for(fut, timeout=UPDATE_TIMEOUT_S)
        if result.get("success") is not True:
            reason = result.get("message") or result.get("code") or "refused"
            raise RuntimeError(f"The engine couldn't use this reference ({reason}).")

    async def hangup(self) -> None:
        """End the live session (stops Vidu billing), then close."""
        if self._ws is not None and not self.ended.is_set():
            with suppress(Exception):
                await self._ws.send(
                    hangup_message(self.live.live_id, self.conn_id, self._next_seq())
                )
        await self.close()

    async def close(self) -> None:
        ws, self._ws = self._ws, None
        if ws is not None:
            with suppress(Exception):
                await ws.close()
        if self._reader is not None:
            with suppress(Exception, asyncio.CancelledError):
                await asyncio.wait_for(asyncio.shield(self._reader), timeout=2)
