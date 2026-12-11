"""Vidu S3 video bridge: a hidden browser page joins the RTC room the edited
video flows through. Here the 'page' is a test WebSocket client; the real page
and RTC SDK are exercised by the manual end-to-end check.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

for _name, _marker in (("av", "VideoFrame"), ("cv2", "imencode")):
    _stub = sys.modules.get(_name)
    if _stub is not None and not hasattr(_stub, _marker):
        for _m in [m for m in sys.modules if m == _name or m.startswith(_name + ".")]:
            del sys.modules[_m]
        sys.modules.pop("swap_cli.providers.vidu_bridge", None)

import cv2  # noqa: E402
from websockets.asyncio.client import connect  # noqa: E402
from websockets.exceptions import InvalidStatus  # noqa: E402

from swap_cli.providers import vidu_bridge as vb  # noqa: E402
from swap_cli.providers.vidu_control import ViduLive  # noqa: E402

LIVE = ViduLive(
    live_id="12",
    client_secret="s",
    ws_url="wss://api.vidu.com/live/s_editing/realtime/12/stream",
    render_uid="render-1",
    rtc={"provider": "artc", "appId": "a", "channelId": "c", "userId": "u", "token": "rtc-tok"},
    prompt="p",
)


def jpeg(width=64, height=36, level=120) -> bytes:
    ok, buf = cv2.imencode(".jpg", np.full((height, width, 3), level, np.uint8))
    assert ok
    return buf.tobytes()


class FakeBrowser:
    def __init__(self):
        self.urls: list[str] = []
        self.closed = False

    def __call__(self, url: str):
        self.urls.append(url)
        return self

    def close(self) -> None:
        self.closed = True


async def started_bridge():
    browser = FakeBrowser()
    bridge = vb.BrowserBridge(launcher=browser)
    await bridge.start()
    return bridge, browser


def test_browser_command_runs_headless_with_the_apps_frames_not_a_camera(tmp_path):
    cmd = vb.browser_command("/usr/bin/chrome", "http://127.0.0.1:5/t/", str(tmp_path))
    assert cmd[0] == "/usr/bin/chrome"
    assert cmd[-1] == "http://127.0.0.1:5/t/"
    assert "--headless=new" in cmd
    # The browser must never open the real webcam: the app already holds it.
    assert "--use-fake-device-for-media-stream" in cmd
    assert "--use-fake-ui-for-media-stream" in cmd
    assert f"--user-data-dir={tmp_path}" in cmd
    assert "--headless=new" not in vb.browser_command("/c", "u", str(tmp_path), headless=False)


def test_find_browser_prefers_the_override(monkeypatch, tmp_path):
    exe = tmp_path / "browser"
    exe.write_text("")
    monkeypatch.setenv("SWAP_BROWSER", str(exe))
    assert vb.find_browser() == str(exe)


async def test_the_page_is_served_only_on_the_secret_path():
    bridge, browser = await started_bridge()
    try:
        url = browser.urls[0]
        assert url.startswith("http://127.0.0.1:")
        async with httpx.AsyncClient() as client:
            page = await client.get(url)
            other = await client.get(url.rsplit("/", 2)[0] + "/wrong/")
        assert page.status_code == 200
        assert "aliyun-rtc-sdk" in page.text
        assert other.status_code == 404
    finally:
        await bridge.close()
    assert browser.closed


async def test_only_one_page_may_connect():
    bridge, browser = await started_bridge()
    try:
        async with connect(browser.urls[0].replace("http", "ws") + "ws") as page:
            await bridge.wait_ready(2)
            with pytest.raises(InvalidStatus):
                async with connect(browser.urls[0].replace("http", "ws") + "ws") as second:
                    await second.recv()
            assert page.state.name == "OPEN"
    finally:
        await bridge.close()


async def test_join_hands_the_page_the_room_credentials_and_waits_for_it():
    bridge, browser = await started_bridge()
    try:
        async with connect(browser.urls[0].replace("http", "ws") + "ws") as page:
            await bridge.wait_ready(2)
            join = asyncio.ensure_future(bridge.join(LIVE, width=1280, height=720, fps=20))
            msg = json.loads(await asyncio.wait_for(page.recv(), 2))
            assert msg["type"] == "join"
            assert msg["rtc"]["token"] == "rtc-tok"
            assert msg["renderUid"] == "render-1"
            assert msg["fps"] == 20
            await page.send(json.dumps({"type": "status", "state": "joined"}))
            await asyncio.wait_for(join, 2)
    finally:
        await bridge.close()


async def test_a_page_error_fails_the_join():
    bridge, browser = await started_bridge()
    try:
        async with connect(browser.urls[0].replace("http", "ws") + "ws") as page:
            await bridge.wait_ready(2)
            join = asyncio.ensure_future(bridge.join(LIVE, width=1280, height=720, fps=20))
            await page.recv()
            await page.send(
                json.dumps({"type": "status", "state": "error", "detail": "rtc_sdk_not_loaded"})
            )
            with pytest.raises(RuntimeError, match="rtc_sdk_not_loaded"):
                await asyncio.wait_for(join, 2)
    finally:
        await bridge.close()


async def test_edited_frames_from_the_page_become_the_output_track():
    bridge, browser = await started_bridge()
    try:
        async with connect(browser.urls[0].replace("http", "ws") + "ws") as page:
            await bridge.wait_ready(2)
            await page.send(jpeg(64, 36, 200))
            frame = await asyncio.wait_for(bridge.output.recv(), 2)
            img = frame.to_ndarray(format="bgr24")
            assert img.shape == (36, 64, 3)
            assert abs(int(img.mean()) - 200) < 5
            assert bridge.output.last_frame_at > 0
    finally:
        await bridge.close()


async def test_camera_frames_are_sent_to_the_page_as_jpeg():
    import av

    bridge, browser = await started_bridge()
    try:
        async with connect(browser.urls[0].replace("http", "ws") + "ws") as page:
            await bridge.wait_ready(2)
            frame = av.VideoFrame.from_ndarray(np.full((36, 64, 3), 90, np.uint8), format="bgr24")
            await bridge.send_camera_frame(frame)
            data = await asyncio.wait_for(page.recv(), 2)
            assert isinstance(data, bytes) and data[:2] == b"\xff\xd8"
    finally:
        await bridge.close()


async def test_status_updates_are_recorded():
    bridge, browser = await started_bridge()
    try:
        async with connect(browser.urls[0].replace("http", "ws") + "ws") as page:
            await bridge.wait_ready(2)
            await page.send(json.dumps({"type": "status", "state": "bye", "detail": "1"}))
            await asyncio.wait_for(bridge.room_lost.wait(), 2)
    finally:
        await bridge.close()
