"""Vidu S3 live editing: the video path.

Vidu streams through an RTC room (Alibaba Cloud RTC) whose SDK runs only in a
browser here — there is no Python SDK for Windows. So the app serves a small
page on 127.0.0.1 (a random token in the path keeps other local software out)
and opens it in a headless Edge or Chrome:

    camera ─JPEG→ page ─canvas track→ RTC room → Vidu
    display ←JPEG─ page ←render_uid stream← RTC room ← Vidu

The browser is started with fake media devices, so it never touches the real
webcam (the app holds it); the page hands the RTC SDK the app's frames instead.
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import json
import logging
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from fractions import Fraction
from pathlib import Path
from typing import Any

from .vidu_control import ViduLive

PAGE_ASSET = "vidu_bridge.html"
JPEG_QUALITY = 80
# Frames queued to the page beyond this are dropped: latency beats completeness.
_MAX_PENDING_BYTES = 2 * 1024 * 1024

BROWSER_FLAGS = (
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-extensions",
    "--disable-sync",
    "--mute-audio",
    "--autoplay-policy=no-user-gesture-required",
    # Never open the real webcam or microphone, and never prompt for them.
    "--use-fake-device-for-media-stream",
    "--use-fake-ui-for-media-stream",
    # Keep the page's timers and video running while nobody looks at it.
    "--disable-background-timer-throttling",
    "--disable-renderer-backgrounding",
    "--disable-backgrounding-occluded-windows",
)


def browser_command(path: str, url: str, profile_dir: str, headless: bool = True) -> list[str]:
    cmd = [path, *BROWSER_FLAGS, f"--user-data-dir={profile_dir}"]
    cmd.append("--headless=new" if headless else "--window-size=900,600")
    cmd.append(url)
    return cmd


def _candidates() -> list[str]:
    if sys.platform == "win32":
        roots = [
            os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
            os.environ.get("PROGRAMFILES", r"C:\Program Files"),
            os.environ.get("LOCALAPPDATA", ""),
        ]
        rel = [r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe"]
        return [str(Path(root) / r) for r in rel for root in roots if root]
    if sys.platform == "darwin":
        return [
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
        ]
    names = (
        "google-chrome",
        "google-chrome-stable",
        "chromium",
        "chromium-browser",
        "microsoft-edge",
    )
    return [p for p in (shutil.which(n) for n in names) if p]


def find_browser() -> str | None:
    """Edge or Chrome. SWAP_BROWSER overrides (a path to any Chromium browser)."""
    override = os.environ.get("SWAP_BROWSER", "").strip()
    if override:
        return override if Path(override).exists() else None
    return next((p for p in _candidates() if Path(p).exists()), None)


_LIVE_BROWSERS: set[BrowserProcess] = set()


@atexit.register
def _close_browsers() -> None:
    for browser in list(_LIVE_BROWSERS):
        browser.close()


class BrowserProcess:
    """A headless browser with a throwaway profile."""

    def __init__(self, url: str) -> None:
        path = find_browser()
        if not path:
            raise RuntimeError(
                "This engine needs Microsoft Edge or Google Chrome installed on this computer."
            )
        self._profile = tempfile.mkdtemp(prefix="swap-vidu-")
        headless = os.environ.get("SWAP_VIDU_SHOW_BROWSER", "") not in ("1", "true", "yes")
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0  # type: ignore[attr-defined]
        self._proc = subprocess.Popen(
            browser_command(path, url, self._profile, headless=headless),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
        )
        _LIVE_BROWSERS.add(self)

    def close(self) -> None:
        _LIVE_BROWSERS.discard(self)
        with suppress(Exception):
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        shutil.rmtree(self._profile, ignore_errors=True)


PAGE_PATH = Path(__file__).resolve().parent.parent / "assets" / PAGE_ASSET

_QUIET_LOGGER = logging.getLogger("swap_cli.vidu_bridge.server")
_QUIET_LOGGER.setLevel(logging.CRITICAL)
_QUIET_LOGGER.propagate = False


def encode_jpeg(frame: Any, quality: int = JPEG_QUALITY) -> bytes:
    import cv2

    ok, buf = cv2.imencode(
        ".jpg", frame.to_ndarray(format="bgr24"), [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    if not ok:
        raise ValueError("JPEG encode failed")
    return buf.tobytes()


def decode_jpeg(data: bytes) -> Any:
    import av
    import cv2
    import numpy as np

    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("JPEG decode failed")
    return av.VideoFrame.from_ndarray(img, format="bgr24")


class FrameTrack:
    """The edited video as a track the display can `recv()` from. Holds only the
    newest frame: a slow reader skips frames rather than falling behind."""

    kind = "video"
    _TIME_BASE = Fraction(1, 90000)

    def __init__(self) -> None:
        self._latest: Any = None
        self._fresh = asyncio.Event()
        self._stopped = False
        self._start = time.monotonic()
        self.last_frame_at = 0.0
        self.frames = 0

    def put(self, frame: Any) -> None:
        frame.pts = int((time.monotonic() - self._start) * 90000)
        frame.time_base = self._TIME_BASE
        self._latest = frame
        self.last_frame_at = time.monotonic()
        self.frames += 1
        self._fresh.set()

    async def recv(self) -> Any:
        while True:
            if self._stopped:
                from aiortc.mediastreams import MediaStreamError

                raise MediaStreamError
            await self._fresh.wait()
            self._fresh.clear()
            if self._latest is not None:
                return self._latest

    def stop(self) -> None:
        self._stopped = True
        self._fresh.set()


class BrowserBridge:
    """Local page server + headless browser + the frames in both directions."""

    def __init__(self, *, launcher: Any = BrowserProcess, output: FrameTrack | None = None) -> None:
        self._launcher = launcher
        self._token = secrets.token_urlsafe(18)
        self._server: Any = None
        self._browser: Any = None
        self._page: Any = None
        self._html = b""
        self._host = ""
        self.url = ""
        # Passed in when a bridge is replaced mid-session, so the display keeps
        # reading the same track.
        self.output = output or FrameTrack()
        self.page_ready = asyncio.Event()
        self.room_lost = asyncio.Event()
        self._statuses: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._sending = False
        self.last_error = ""

    async def start(self) -> None:
        from websockets.asyncio.server import serve

        self._html = PAGE_PATH.read_bytes()
        self._server = await serve(
            self._handle,
            "127.0.0.1",
            0,
            process_request=self._http,
            max_size=8 * 1024 * 1024,
            # Browsers open spare connections they never use; websockets would
            # log each as a failed handshake.
            logger=_QUIET_LOGGER,
        )
        port = next(iter(self._server.sockets)).getsockname()[1]
        self._host = f"127.0.0.1:{port}"
        self.url = f"http://{self._host}/{self._token}/"
        try:
            self._browser = self._launcher(self.url)
        except BaseException:
            self._server.close()
            self._server = None
            raise

    def _http(self, connection: Any, request: Any) -> Any:
        from websockets.datastructures import Headers
        from websockets.http11 import Response

        # Only requests addressed to our own 127.0.0.1 port (keeps out pages that
        # rebind a hostname to 127.0.0.1).
        if request.headers.get("Host") != self._host:
            return connection.respond(403, "Forbidden\n")
        if request.path == f"/{self._token}/ws":
            if self._page is not None:
                return connection.respond(409, "A page is already connected.\n")
            return None
        if request.path == f"/{self._token}/":
            headers = Headers(
                [
                    ("Content-Type", "text/html; charset=utf-8"),
                    ("Cache-Control", "no-store"),
                    ("Content-Length", str(len(self._html))),
                ]
            )
            return Response(200, "OK", headers, self._html)
        return connection.respond(404, "Not found\n")

    async def _handle(self, ws: Any) -> None:
        if self._page is not None:
            await ws.close(1008, "page already connected")
            return
        self._page = ws
        self.page_ready.set()
        try:
            async for msg in ws:
                if isinstance(msg, bytes):
                    self._on_frame(msg)
                else:
                    self._on_status(msg)
        except Exception:
            pass
        finally:
            if self._page is ws:
                self._page = None
                self.room_lost.set()

    def _on_frame(self, data: bytes) -> None:
        with suppress(ValueError):
            self.output.put(decode_jpeg(data))

    def _on_status(self, raw: str) -> None:
        try:
            msg = json.loads(raw)
        except ValueError:
            return
        if msg.get("type") != "status":
            return
        state = str(msg.get("state") or "")
        if state == "error":
            self.last_error = str(msg.get("detail") or "unknown")
            print(f"[runtime] engine video error: {self.last_error[:200]}", flush=True)
        if state in ("bye", "remote_left"):
            self.room_lost.set()
        self._statuses.put_nowait(msg)

    async def wait_ready(self, timeout: float) -> None:
        try:
            await asyncio.wait_for(self.page_ready.wait(), timeout)
        except TimeoutError as err:
            raise RuntimeError(
                "The engine's video component didn't start. Check that Microsoft Edge or "
                "Google Chrome is installed and not blocked, then try again."
            ) from err

    async def _send_json(self, msg: dict[str, Any]) -> None:
        if self._page is None:
            raise RuntimeError("The engine's video component stopped — try again.")
        await self._page.send(json.dumps(msg))

    async def join(
        self, live: ViduLive, *, width: int, height: int, fps: int, timeout: float = 30
    ) -> None:
        """Join the live session's RTC room; returns once the page has joined
        and is publishing the camera."""
        while not self._statuses.empty():
            self._statuses.get_nowait()
        self.room_lost.clear()
        await self._send_json(
            {
                "type": "join",
                "rtc": live.rtc,
                "renderUid": live.render_uid,
                "width": width,
                "height": height,
                "fps": fps,
            }
        )
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise RuntimeError("The engine's video room didn't open in time — try again.")
            try:
                msg = await asyncio.wait_for(self._statuses.get(), remaining)
            except TimeoutError:
                continue
            if msg.get("state") == "joined":
                return
            if msg.get("state") == "error":
                raise RuntimeError(
                    f"The engine's video room failed ({msg.get('detail') or 'unknown'})."
                )

    async def leave(self) -> None:
        with suppress(Exception):
            await self._send_json({"type": "leave"})

    async def send_camera_frame(self, frame: Any) -> None:
        """Send one camera frame to the page, or drop it if the page is behind."""
        page = self._page
        if page is None or self._sending:
            return
        transport = getattr(page, "transport", None)
        pending = transport.get_write_buffer_size() if transport is not None else 0
        if pending > _MAX_PENDING_BYTES:
            return
        self._sending = True
        try:
            data = await asyncio.to_thread(encode_jpeg, frame)
            await page.send(data)
        except Exception:
            pass
        finally:
            self._sending = False

    @property
    def connected(self) -> bool:
        """True while the page's socket is open."""
        return self._page is not None

    async def close(self, *, stop_output: bool = True) -> None:
        await self.leave()
        if stop_output:
            self.output.stop()
        if self._page is not None:
            with suppress(Exception):
                await self._page.close()
        if self._server is not None:
            self._server.close()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._server.wait_closed(), 3)
        if self._browser is not None:
            await asyncio.to_thread(self._browser.close)
            self._browser = None
