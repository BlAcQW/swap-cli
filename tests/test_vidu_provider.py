"""Vidu S3 engine: start, reference switch, restart and teardown, with the
browser bridge, control channel and backend faked. The real path is covered by
the manual end-to-end check (headless Chrome + Vidu)."""

from __future__ import annotations

import asyncio
import base64
import io
import sys
from pathlib import Path
from typing import ClassVar

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

for _name, _marker in (("av", "VideoFrame"), ("cv2", "imencode")):
    _stub = sys.modules.get(_name)
    if _stub is not None and not hasattr(_stub, _marker):
        for _m in [m for m in sys.modules if m == _name or m.startswith(_name + ".")]:
            del sys.modules[_m]
        for mod in ("swap_cli.providers.vidu", "swap_cli.providers.vidu_bridge"):
            sys.modules.pop(mod, None)

from swap_cli import credits  # noqa: E402
from swap_cli.providers import get_provider, vidu  # noqa: E402
from swap_cli.providers.vidu_bridge import FrameTrack  # noqa: E402
from swap_cli.providers.vidu_control import ViduLive  # noqa: E402


def photo_uri(level: int = 120) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (level, level, level)).save(buf, "JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def make_live(n: int) -> ViduLive:
    return ViduLive(
        live_id=str(n),
        client_secret="s",
        ws_url=f"wss://api.vidu.com/live/s_editing/realtime/{n}/stream",
        render_uid=f"render-{n}",
        rtc={"token": "t", "userId": "u"},
        prompt="Replace the person with <Image1>.",
    )


class FakeSignaling:
    def __init__(self, error: Exception | None = None):
        self.references: list[str] = []
        self.error = error

    async def start(self, reference_uri: str) -> ViduLive:
        self.references.append(reference_uri)
        if self.error is not None:
            raise self.error
        return make_live(len(self.references))


class FakeControl:
    instances: ClassVar[list[FakeControl]] = []

    def __init__(self, live: ViduLive):
        self.live = live
        self.ended = asyncio.Event()
        self.end_reason: str | None = None
        self.updates: list[tuple[str, list[str]]] = []
        self.hung_up = False
        FakeControl.instances.append(self)

    @property
    def flagged(self) -> bool:
        return self.end_reason == "audit_violation"

    async def open(self) -> None:
        pass

    async def update(self, prompt: str, images: list[str]) -> None:
        self.updates.append((prompt, images))

    async def hangup(self) -> None:
        self.hung_up = True

    def end(self, reason: str) -> None:
        self.end_reason = reason
        self.ended.set()


class FakeBridge:
    instances: ClassVar[list[FakeBridge]] = []

    def __init__(self, *, output: FrameTrack):
        self.output = output
        self.room_lost = asyncio.Event()
        self.page_ready = asyncio.Event()
        self.connected = True
        self.joined: list[str] = []
        self.camera_frames = 0
        self.closed = False
        self.last_error = ""
        FakeBridge.instances.append(self)

    async def start(self) -> None:
        self.page_ready.set()

    async def wait_ready(self, timeout: float) -> None:
        pass

    async def join(self, live: ViduLive, **_kw) -> None:
        self.joined.append(live.live_id)
        # The edited picture starts arriving shortly after the join.
        asyncio.get_running_loop().call_later(0.05, self.output.put, _frame())

    async def leave(self) -> None:
        pass

    async def send_camera_frame(self, frame) -> None:
        self.camera_frames += 1

    async def close(self, *, stop_output: bool = True) -> None:
        self.closed = True
        if stop_output:
            self.output.stop()


def _frame():
    import av
    import numpy as np

    return av.VideoFrame.from_ndarray(np.zeros((8, 8, 3), np.uint8), format="bgr24")


class FakeCamera:
    async def recv(self):
        await asyncio.sleep(0.01)
        return _frame()


@pytest.fixture(autouse=True)
def _reset():
    FakeControl.instances.clear()
    FakeBridge.instances.clear()


def connection(signaling=None, **kw):
    seen: list = []
    notes: list[str] = []
    quit_event = asyncio.Event()
    conn = vidu.ViduConnection(
        camera=FakeCamera(),
        signaling=signaling or FakeSignaling(),
        on_remote_stream=seen.append,
        notify=notes.append,
        quit_event=quit_event,
        bridge_factory=FakeBridge,
        control_factory=FakeControl,
        **kw,
    )
    return conn, seen, notes, quit_event


def test_provider_is_registered():
    assert get_provider("vidu").name == "vidu"


async def test_start_opens_the_page_before_the_live_session_and_streams():
    signaling = FakeSignaling()
    conn, seen, _notes, _quit = connection(signaling)
    await conn.start(photo_uri())
    try:
        assert seen == [conn.output]
        bridge = FakeBridge.instances[0]
        assert bridge.joined == ["1"]
        assert signaling.references and signaling.references[0].startswith("data:image/jpeg")
        await asyncio.sleep(0.05)
        assert bridge.camera_frames > 0
    finally:
        await conn.cleanup()


async def test_start_needs_a_reference_photo():
    conn, _seen, _notes, _quit = connection()
    with pytest.raises(RuntimeError, match="photo"):
        await conn.start(None)


async def test_switching_reference_updates_the_running_session_only():
    signaling = FakeSignaling()
    conn, _seen, _notes, _quit = connection(signaling)
    await conn.start(photo_uri(100))
    try:
        await conn.set_identity(photo_uri(200))
        control = FakeControl.instances[0]
        assert len(control.updates) == 1
        prompt, images = control.updates[0]
        assert prompt == control.live.prompt
        assert images[0].startswith("data:image/jpeg")
        assert len(signaling.references) == 1  # no new paid session
    finally:
        await conn.cleanup()


async def test_an_ended_session_is_replaced(monkeypatch):
    monkeypatch.setattr(vidu, "WATCH_EVERY_S", 0.02)
    signaling = FakeSignaling()
    conn, _seen, _notes, quit_event = connection(signaling)
    await conn.start(photo_uri())
    try:
        FakeControl.instances[0].end("timeout")
        for _ in range(100):
            if len(FakeBridge.instances[0].joined) == 2:
                break
            await asyncio.sleep(0.02)
        assert FakeBridge.instances[0].joined == ["1", "2"]
        assert FakeControl.instances[0].hung_up
        assert not quit_event.is_set()
    finally:
        await conn.cleanup()


async def test_a_moderation_hangup_ends_the_session_without_retrying(monkeypatch):
    monkeypatch.setattr(vidu, "WATCH_EVERY_S", 0.02)
    signaling = FakeSignaling()
    conn, _seen, notes, quit_event = connection(signaling)
    await conn.start(photo_uri())
    try:
        FakeControl.instances[0].end("audit_violation")
        await asyncio.wait_for(quit_event.wait(), 2)
        assert len(signaling.references) == 1
        assert notes[-1] == vidu.FLAGGED_LIVE_MESSAGE
    finally:
        await conn.cleanup()


async def test_cleanup_hangs_up_and_closes_the_page():
    conn, _seen, _notes, _quit = connection()
    await conn.start(photo_uri())
    await conn.cleanup()
    assert FakeControl.instances[0].hung_up
    assert FakeBridge.instances[0].closed


async def test_backend_errors_become_customer_messages(monkeypatch):
    async def refuse(path, payload, timeout):
        raise credits.CreditsError("content_flagged")

    monkeypatch.setattr(credits, "_post", refuse)
    with pytest.raises(vidu.FlaggedError, match="photo"):
        await vidu.ManagedViduSignaling("sess").start(photo_uri())

    async def busy(path, payload, timeout):
        raise credits.CreditsError("engine_busy")

    monkeypatch.setattr(credits, "_post", busy)
    with pytest.raises(RuntimeError, match="busy"):
        await vidu.ManagedViduSignaling("sess").start(photo_uri())


async def test_the_engine_needs_prepaid_credit():
    class Opts:
        managed_session_id = ""
        reference = "x"

    with pytest.raises(RuntimeError, match="prepaid"):
        await get_provider("vidu").connect(
            camera=FakeCamera(),
            opts=Opts(),
            on_remote_stream=lambda _t: None,
            notify=lambda _m: None,
            quit_event=asyncio.Event(),
        )


def test_vidu_is_offered_only_with_a_browser(monkeypatch):
    from swap_cli.providers import vidu_bridge

    monkeypatch.setattr(vidu_bridge, "find_browser", lambda: None)
    assert credits._supported_engines() == ["eden"]
    monkeypatch.setattr(vidu_bridge, "find_browser", lambda: "/usr/bin/browser")
    assert credits._supported_engines() == ["vidu", "eden"]


async def test_a_previous_live_still_closing_is_waited_for(monkeypatch):
    monkeypatch.setattr(vidu, "PREVIOUS_LIVE_RETRY_S", 0.01)
    calls = []

    async def post(path, payload, timeout):
        calls.append(path)
        if len(calls) < 3:
            raise credits.CreditsError("engine_still_running")
        return {
            "liveId": "9",
            "clientSecret": "s",
            "wsUrl": "wss://api.vidu.com/live/s_editing/realtime/9/stream",
            "renderUid": "r",
            "rtc": {"token": "t", "userId": "u"},
            "prompt": "p",
        }

    monkeypatch.setattr(credits, "_post", post)
    live = await vidu.ManagedViduSignaling("sess").start(photo_uri())
    assert live.live_id == "9" and len(calls) == 3


async def test_a_moderation_cooldown_is_reported_as_flagged(monkeypatch):
    async def post(path, payload, timeout):
        raise credits.CreditsError("moderation_cooldown")

    monkeypatch.setattr(credits, "_post", post)
    with pytest.raises(vidu.FlaggedError, match="twice"):
        await vidu.ManagedViduSignaling("sess").start(photo_uri())


async def test_a_frozen_camera_is_reported_not_restarted(monkeypatch):
    monkeypatch.setattr(vidu, "WATCH_EVERY_S", 0.02)
    monkeypatch.setattr(vidu, "STALL_S", 0.2)

    class StuckCamera:
        async def recv(self):
            await asyncio.sleep(3600)

    signaling = FakeSignaling()
    notes: list[str] = []
    conn = vidu.ViduConnection(
        camera=StuckCamera(),
        signaling=signaling,
        on_remote_stream=lambda _t: None,
        notify=notes.append,
        quit_event=asyncio.Event(),
        bridge_factory=FakeBridge,
        control_factory=FakeControl,
    )
    await conn.start(photo_uri())
    try:
        await asyncio.sleep(0.6)
        assert len(signaling.references) == 1  # no new paid session
        assert any("camera stopped" in n for n in notes)
    finally:
        await conn.cleanup()
