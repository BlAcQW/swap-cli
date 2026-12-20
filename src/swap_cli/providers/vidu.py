"""Vidu S3 live editing engine (prepaid only).

Our backend creates each Vidu live session on its key (`session/vidu/start`)
and hands the app that session's credentials. The app then:

* speaks Vidu's control protocol over WebSocket (vidu_control.py), and
* moves the video through Vidu's RTC room via a headless browser page
  (vidu_bridge.py): camera frames in, edited frames out.

Vidu replaces only the person and keeps the room, from the reference photo
alone; switching reference mid-session is one control message, no new session.
Measured 2026-12-10: first edited frame ~4 s after joining, 20 fps, 1364x768.
Measured 2026-12-20: the edited person follows the camera ~1.2 s late (p90 1.3 s).
"""

from __future__ import annotations

import asyncio
import time
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from .base import FrameSpec
from .eden import reference_to_data_uri
from .vidu_bridge import BrowserBridge, FrameTrack
from .vidu_control import ViduControl, ViduLive

if TYPE_CHECKING:
    from collections.abc import Callable

VIDU_FRAME_SPEC = FrameSpec(1280, 720, 20)
PAGE_TIMEOUT_S = 40.0
JOIN_TIMEOUT_S = 40.0
FIRST_FRAME_TIMEOUT_S = 60.0
CONNECT_TIMEOUT_S = 150.0
STALL_S = 15.0
WATCH_EVERY_S = 1.0
RESTART_ATTEMPTS = 3
MODERATION_GRACE_S = 3.0

FLAGGED_PHOTO_MESSAGE = (
    "The engine's safety check refused this photo. Try a different photo of the person."
)
FLAGGED_LIVE_MESSAGE = (
    "The engine's safety check stopped this session. Check what your camera shows and the "
    "photo you picked, then press Live again."
)

_MANAGED_ERRORS = {
    "engine_busy": "The video engine is busy right now — please try again in a minute.",
    "engine_rejected": "The engine couldn't use this reference image — try a different photo.",
    "content_flagged": FLAGGED_PHOTO_MESSAGE,
    "session_closed": "This session has ended — press Live to start a new one.",
    "session_not_live": "This session has ended — press Live to start a new one.",
    "rate_limited": "Too many attempts — wait a minute and try again.",
    "engine_limit_reached": (
        "This session has used its engine allowance — press Live to start a new one."
    ),
    "insufficient_credit": "You're out of credit — top up to continue.",
    "provider_auth": "The video engine is unavailable right now — please contact support.",
    "provider_unconfigured": "The video engine is unavailable right now — please contact support.",
    "provider_out_of_credit": "The video engine is unavailable right now — please contact support.",
    "moderation_cooldown": (
        "The engine's safety check stopped sessions on this licence twice in the last day. "
        "Try again later, or contact support."
    ),
    "engine_still_running": "The previous engine session is still closing — try again shortly.",
}
# The backend allows one Vidu live session at a time; a replacement waits for
# the previous one to end (Vidu ends an abandoned one ~15 s after its stream stops).
PREVIOUS_LIVE_WAIT_S = 30.0
PREVIOUS_LIVE_RETRY_S = 3.0


class FlaggedError(RuntimeError):
    """Vidu's moderation refused the reference photo or the live picture."""


class ManagedViduSignaling:
    """Prepaid: our backend creates the live session with our Vidu key."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id

    async def start(self, reference_uri: str) -> ViduLive:
        from .. import credits

        deadline = time.monotonic() + PREVIOUS_LIVE_WAIT_S
        while True:
            try:
                data = await credits._post(
                    "session/vidu/start",
                    {"sessionId": self.session_id, "reference": reference_uri},
                    timeout=60.0,
                )
                return ViduLive.from_server(data)
            except credits.CreditsError as err:
                if err.code == "engine_still_running" and time.monotonic() < deadline:
                    await asyncio.sleep(PREVIOUS_LIVE_RETRY_S)
                    continue
                message = _MANAGED_ERRORS.get(err.code, f"Engine error: {err.code}")
                if err.code in ("content_flagged", "moderation_cooldown"):
                    raise FlaggedError(message) from err
                raise RuntimeError(message) from err


class ViduConnection:
    def __init__(
        self,
        *,
        camera: Any,
        signaling: ManagedViduSignaling,
        on_remote_stream: Callable[[Any], None],
        notify: Callable[[str], None],
        quit_event: Any,
        bridge_factory: Any = BrowserBridge,
        control_factory: Any = ViduControl,
    ) -> None:
        self._bridge_factory = bridge_factory
        self._control_factory = control_factory
        self._camera = camera
        self._signaling = signaling
        self._on_remote_stream = on_remote_stream
        self._notify = notify
        self._quit = quit_event
        self.output = FrameTrack()
        self.bridge: BrowserBridge | None = None
        self.control: ViduControl | None = None
        self.live: ViduLive | None = None
        self.reference: str | None = None
        self._reference_uri = ""
        self._closing = False
        self._restarting = False
        self._camera_at = 0.0
        self._camera_warned = False
        # Serialises restarts and reference switches.
        self._lock = asyncio.Lock()
        self._tasks: set[asyncio.Task[Any]] = set()

    def _spawn(self, coro: Any) -> None:
        task = asyncio.ensure_future(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _start_bridge(self) -> BrowserBridge:
        bridge = self._bridge_factory(output=self.output)
        await bridge.start()
        try:
            await bridge.wait_ready(PAGE_TIMEOUT_S)
        except BaseException:
            await bridge.close()
            raise
        return bridge

    async def start(self, reference: str | None) -> None:
        if not reference:
            raise RuntimeError("Pick a photo of the person first — this engine needs one.")
        self._reference_uri = reference_to_data_uri(reference)
        self._notify("Starting the engine…")
        # The page must be up before the live session exists: Vidu ends a
        # session nobody joins within ~15 s.
        self.bridge = await self._start_bridge()
        self._spawn(self._pump_camera())
        async with self._lock:
            await self._open_live()
        self.reference = reference
        await self._wait_first_frame(FIRST_FRAME_TIMEOUT_S)
        self._on_remote_stream(self.output)
        self._spawn(self._watch())

    async def _open_live(self) -> None:
        """Create a live session, start it and join its room."""
        assert self.bridge is not None
        self._notify("Preparing your look…")
        live = await self._signaling.start(self._reference_uri)
        control = self._control_factory(live)
        try:
            await control.open()
            await self.bridge.join(
                live,
                width=VIDU_FRAME_SPEC.width,
                height=VIDU_FRAME_SPEC.height,
                fps=VIDU_FRAME_SPEC.fps,
                timeout=JOIN_TIMEOUT_S,
            )
        except BaseException as err:
            await control.hangup()
            if control.flagged and not isinstance(err, asyncio.CancelledError):
                raise FlaggedError(FLAGGED_LIVE_MESSAGE) from err
            raise
        self.live, self.control = live, control
        print(f"[runtime] engine session {live.live_id} joined", flush=True)

    async def _wait_first_frame(self, timeout: float) -> None:
        start = time.monotonic()
        frames = self.output.frames
        while self.output.frames == frames:
            control = self.control
            if control is not None and control.ended.is_set():
                if control.flagged:
                    raise FlaggedError(FLAGGED_LIVE_MESSAGE)
                raise RuntimeError(
                    f"The engine ended the session ({control.end_reason}) — try again."
                )
            if time.monotonic() - start > timeout:
                detail = self.bridge.last_error if self.bridge else ""
                raise RuntimeError(
                    "The engine didn't send a picture in time — try again."
                    + (f" ({detail})" if detail else "")
                )
            await asyncio.sleep(0.2)

    async def _pump_camera(self) -> None:
        while not self._closing:
            try:
                frame = await self._camera.recv()
            except Exception:
                if self._closing:
                    return
                await asyncio.sleep(0.1)
                continue
            self._camera_at = time.monotonic()
            bridge = self.bridge
            if bridge is not None:
                await bridge.send_camera_frame(frame)

    async def _watch(self) -> None:
        """Restart when the live session ends or the picture freezes; stop for
        good on a moderation hangup (retrying would risk the account)."""
        while not self._closing:
            await asyncio.sleep(WATCH_EVERY_S)
            control, bridge = self.control, self.bridge
            if self._closing or self._restarting or control is None or bridge is None:
                continue
            now = time.monotonic()
            reason = None
            if control.ended.is_set():
                reason = control.end_reason or "ended"
            elif bridge.room_lost.is_set():
                reason = "room lost"
            elif now - self.output.last_frame_at > STALL_S:
                if now - self._camera_at > STALL_S / 2:
                    # Nothing goes in, so nothing comes out: a camera problem,
                    # not the engine's. Restarting would only spend sessions.
                    if not self._camera_warned:
                        self._camera_warned = True
                        self._notify("Your camera stopped sending pictures — check it.")
                    continue
                reason = "picture stalled"
            if reason is None:
                self._camera_warned = False
                continue
            # The RTC room can drop before Vidu's moderation hangup arrives on the
            # control socket; give it a moment so a moderation stop never retries.
            with suppress(TimeoutError):
                await asyncio.wait_for(control.ended.wait(), MODERATION_GRACE_S)
            if control.flagged:
                self._fail(FLAGGED_LIVE_MESSAGE)
                return
            print(f"[runtime] engine session ended ({reason}) — reconnecting", flush=True)
            if not await self._restart():
                self._fail("Engine unavailable — session ended.")
                return

    async def _restart(self) -> bool:
        self._restarting = True
        try:
            async with self._lock:
                for attempt in range(1, RESTART_ATTEMPTS + 1):
                    if self._closing:
                        return True
                    self._notify("Refreshing the engine…")
                    old = self.control
                    self.control = None
                    if old is not None:
                        await old.hangup()
                        if old.flagged:
                            self._fail(FLAGGED_LIVE_MESSAGE)
                            return True
                    try:
                        if self.bridge is None or not self.bridge.connected:
                            await self._replace_bridge()
                        else:
                            await self.bridge.leave()
                        await self._open_live()
                        await self._wait_first_frame(FIRST_FRAME_TIMEOUT_S)
                        self._notify("Live")
                        return True
                    except FlaggedError as err:
                        self._fail(str(err))
                        return True
                    except asyncio.CancelledError:
                        raise
                    except Exception as err:
                        print(f"[runtime] engine reconnect {attempt} failed: {err}", flush=True)
                        await asyncio.sleep(2 * attempt)
                return False
        finally:
            self._restarting = False

    async def _replace_bridge(self) -> None:
        old, self.bridge = self.bridge, None
        if old is not None:
            # The display keeps reading the shared track from the new bridge.
            await old.close(stop_output=False)
        self.bridge = await self._start_bridge()

    def _fail(self, message: str) -> None:
        print(f"[runtime] {message}", flush=True)
        self._notify(message)
        self._quit.set()

    async def set_identity(self, reference: str) -> None:
        """Switch to a new reference in the running session (no new session)."""
        if not reference or reference == self.reference:
            return
        reference_uri = reference_to_data_uri(reference)
        async with self._lock:
            control, live = self.control, self.live
            if control is None or live is None:
                raise RuntimeError("The engine isn't connected — try again in a moment.")
            await control.update(live.prompt, [reference_uri])
            self.reference, self._reference_uri = reference, reference_uri

    async def cleanup(self) -> None:
        self._closing = True
        try:
            tasks = list(self._tasks)
            for task in tasks:
                task.cancel()
            for task in tasks:
                with suppress(Exception, asyncio.CancelledError):
                    await task
            # Read after the tasks stop: a restart may have just opened a new one.
            control, self.control = self.control, None
            if control is not None:
                await control.hangup()
        finally:
            bridge, self.bridge = self.bridge, None
            if bridge is not None:
                await bridge.close()
            self.output.stop()


class _ViduSession:
    def __init__(self, conn: ViduConnection) -> None:
        self._conn = conn

    async def set_identity(self, prompt: str, reference: str) -> None:
        await self._conn.set_identity(reference)

    async def disconnect(self) -> None:
        with suppress(Exception, asyncio.CancelledError):
            await self._conn.cleanup()


class ViduProvider:
    """Vidu S3 live editing: only the person changes, the room stays."""

    name = "vidu"

    def frame_spec(self, opts: Any) -> FrameSpec:
        return VIDU_FRAME_SPEC

    async def connect(
        self,
        *,
        camera: Any,
        opts: Any,
        on_remote_stream: Callable[[Any], None],
        notify: Callable[[str], None],
        quit_event: Any,
    ) -> _ViduSession:
        session_id = (getattr(opts, "managed_session_id", "") or "").strip()
        if not session_id:
            raise RuntimeError("This engine is available on prepaid credit only.")
        conn = ViduConnection(
            camera=camera,
            signaling=ManagedViduSignaling(session_id),
            on_remote_stream=on_remote_stream,
            notify=notify,
            quit_event=quit_event,
        )
        notify("engine: connecting…")
        try:
            await asyncio.wait_for(
                conn.start(getattr(opts, "reference", "") or None), timeout=CONNECT_TIMEOUT_S
            )
        except TimeoutError as exc:
            await conn.cleanup()
            raise RuntimeError(
                f"engine connection timed out after {CONNECT_TIMEOUT_S:.0f}s — try again shortly."
            ) from exc
        except BaseException:
            await conn.cleanup()
            raise
        return _ViduSession(conn)
