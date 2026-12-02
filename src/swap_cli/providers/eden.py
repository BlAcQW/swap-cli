"""Eden Live provider — VAST's realtime video model, hosted on fal.

Replaces Lucy for prepaid sessions: Decart is withdrawing Lucy from fal and has
refused new sessions since 2026-11-22.

How Eden differs from Lucy, and what this module does about it:

* Eden re-renders the WHOLE frame from a "reference first frame" — a render of
  the input's first frame in the target look. A bare photo of someone would
  become the scene, background included. So the first frame is built from the
  customer's own camera frame with only the person replaced (an image edit),
  and the room survives.
* Its handshake goes through fal's WMA bridge, which accepts only a real fal
  key. Prepaid sessions therefore signal through our backend
  (`ManagedSignaling`); BYOK users signal with their own key (`DirectSignaling`).
  Either way the video flows peer-to-peer with the runner.
* A stream ends after 600 s (`stream_exhausted`). The connection reopens a new
  stream under the same metered session, and the display keeps reading from one
  `SwitchableTrack`, so the customer sees a brief pause, not an ended session.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import time
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from .base import FrameSpec

if TYPE_CHECKING:
    from collections.abc import Callable

EDEN_APP = "vast/eden-live-14b-video"  # the only model used, by choice
BUSY_STATUSES = frozenset({429, 503, 504})
EDIT_ENDPOINT = "fal-ai/flux-2/klein/9b/edit"
WMA_URL = "https://wma.fal.run"
FAL_RUN_URL = "https://fal.run"

# Eden 14B renders 832x480 @ 16 fps and rescales any input; 720p keeps the
# camera's own framing for the first-frame edit.
EDEN_FRAME_SPEC = FrameSpec(1280, 720, 20)

# Eden accepts the first frame as a data URI "under ~45 KB".
MAX_ANCHOR_CHARS = 44_000
EDIT_FRAME_WIDTH = 640
REFERENCE_MAX_SIDE = 1024
STUN_ONLY = [{"urls": "stun:stun.l.google.com:19302"}]

# Edit (~3-10 s) + a runner booting (up to ~50 s) + ICE.
CONNECT_TIMEOUT_S = 90.0
RECONNECT_ATTEMPTS = 3

# Kept in step with the backend's copies (src/server/providers/eden-realtime.ts).
# Prepaid sessions use the server's scene prompt, so it can be tuned without a
# client release; these are the BYOK defaults.
FIRST_FRAME_PROMPT = (
    "Image 1 is a frame from a webcam. Image 2 shows a person. "
    "Replace only the person in image 1 with the person from image 2: use their face, hair, "
    "skin tone and clothing. Keep everything else in image 1 exactly the same: the room, "
    "background, walls, furniture, window, lighting, colours, camera angle and framing, and the "
    "person's position, size, pose and head angle. Do not add, remove or move anything in the "
    "background. Photorealistic webcam photo."
)
SCENE_PROMPT = (
    "Photorealistic live webcam video. Keep the room exactly as it is in the reference first "
    "frame and never change it: the same walls, furniture, shelves, window, objects, lighting "
    "and colours, in the same places. Only one person in the frame: the person from the "
    "reference first frame, with the same face, hair, skin tone and clothes in every frame. The "
    "person moves naturally, following the input video. Head and shoulders, sharp focus on the "
    "face, natural light."
)

_BUSY_MESSAGE = "The video engine is busy right now — please try again in a minute."
# fal's content checker looks at the inputs: our fixed prompt, the customer's
# photo and their camera frame. A photo that worked before and fails now means
# the camera frame, so the customer is pointed there first.
FLAGGED_MESSAGE = (
    "The safety filter blocked the picture from your camera. Check what your camera "
    "shows (clothing, anything behind you) and press Live again. If it keeps "
    "happening, try a different photo."
)
# Pause before retrying a flagged frame, so the next one isn't the same picture.
FLAG_RETRY_S = 2.0


class ContentFlaggedError(RuntimeError):
    """The content checker refused the first-frame edit's inputs."""


# --- images ---------------------------------------------------------------------


def _jpeg_uri(img: Any, quality: int = 85) -> str:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _uri_to_image(uri: str) -> Any:
    from PIL import Image

    return Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))).convert("RGB")


def _fit_width(img: Any, width: int) -> Any:
    if img.width <= width:
        return img
    return img.resize((width, round(img.height * width / img.width)))


def shrink_data_uri(uri: str, limit: int = MAX_ANCHOR_CHARS) -> str:
    """Re-encode an image data URI until it fits Eden's first-frame limit,
    keeping its aspect ratio so it still lines up with the camera."""
    if len(uri) <= limit:
        return uri
    img = _uri_to_image(uri)
    for width, quality in ((768, 80), (640, 75), (512, 70), (448, 65), (384, 60), (320, 55)):
        out = _jpeg_uri(_fit_width(img, width), quality)
        if len(out) <= limit:
            return out
    return _jpeg_uri(_fit_width(img, 256), 50)


def frame_to_data_uri(frame: Any) -> str:
    """A camera frame (av.VideoFrame or RGB ndarray) as a downscaled JPEG URI."""
    from PIL import Image

    arr = frame.to_ndarray(format="rgb24") if hasattr(frame, "to_ndarray") else frame
    return _jpeg_uri(_fit_width(Image.fromarray(arr), EDIT_FRAME_WIDTH), 88)


# The first-frame edit must keep the customer's room. Measured 2026-12-01 over 66
# same-room pairs (textured rooms, plain walls behind a new head of hair, dim and
# under-exposed frames, close-ups) and 49 other-scene pairs: same room scored
# 0.78 or more, another scene 0.41 or less. Known blind spot: a plain wall and a
# portrait's plain studio backdrop look alike.
BACKGROUND_MATCH_MIN = 0.6
ANCHOR_ATTEMPTS = 3
# A background patch still matches when within this share of the wall's level.
_PATCH_TOLERANCE = 0.1
# How much the edit may stretch the background's contrast (re-exposure).
_CONTRAST_RANGE = (0.5, 2.0)
# A well-lit camera background (median at least this, out of 255) keeps roughly
# its brightness in the edit; only dark frames get brightened a lot.
_LIT_LEVEL = 80.0
_BRIGHTNESS_RANGE = (0.5, 2.0)


def _background(img: Any) -> Any:
    """Grey levels where the person isn't: the top, and the sides above
    shoulder height (the head may still reach into the top)."""
    import numpy as np

    a = np.asarray(img.convert("L").resize((96, 54)), np.float32)
    h, w = a.shape
    side_w, side_h = int(w * 0.22), int(h * 0.7)
    mask = np.zeros_like(a, bool)
    mask[:side_h, :side_w] = True
    mask[:side_h, w - side_w :] = True
    mask[: int(h * 0.18), :] = True
    return a[mask]


def _correlation(sa: Any, sb: Any) -> float:
    """Pearson correlation: ignores brightness and contrast, so a dark frame
    matches its brighter edit. Needs texture; a plain wall scores ~0."""
    x, y = sa - sa.mean(), sb - sb.mean()
    norm = float(((x * x).sum() * (y * y).sum()) ** 0.5)
    return float((x * y).sum() / norm) if norm > 1e-6 else 0.0


def _patch_agreement(sa: Any, sb: Any) -> float:
    """Share of background patches that still match once each image's own
    brightness, and within limits its contrast, are factored out. Works on
    plain walls; medians, so a changed head of hair can't drag the rest."""
    import numpy as np

    ma, mb = float(np.median(sa)), float(np.median(sb))
    na, nb = (sa - ma) / max(ma, 16.0), (sb - mb) / max(mb, 16.0)
    lo, hi = _CONTRAST_RANGE

    def off(x: Any, y: Any) -> Any:
        k = float((x * y).sum() / max(float((x * x).sum()), 1e-9))
        return np.abs(y - min(max(k, lo), hi) * x)

    return float((np.maximum(off(na, nb), off(nb, na)) < _PATCH_TOLERANCE).mean())


def background_similarity(frame: Any, anchor: Any) -> float:
    """How alike a camera frame's background and its edit's are (1 = same).
    Exposure-proof: a webcam frame may be far darker than the edit made from it."""
    import numpy as np

    sa, sb = _background(frame), _background(anchor)
    ma = float(np.median(sa))
    lo, hi = _BRIGHTNESS_RANGE
    if ma >= _LIT_LEVEL and not lo <= float(np.median(sb)) / ma <= hi:
        return 0.0  # a well-lit room doesn't turn twice as dark or bright
    return max(_correlation(sa, sb), _patch_agreement(sa, sb))


def frame_brightness(frame: Any) -> float:
    """Mean brightness (0-255) of a camera frame (av.VideoFrame, ndarray or image)."""
    import numpy as np

    arr = frame.to_ndarray(format="rgb24") if hasattr(frame, "to_ndarray") else frame
    return float(np.asarray(arr)[::8, ::8].mean())


def _save_rejected_edit(frame_uri: str, image_uri: str, attempt: int) -> Path | None:
    """Keep a rejected edit and the camera frame it came from on this computer,
    so a failure can be looked at. Never fails the session."""
    try:
        import tempfile

        folder = Path(tempfile.gettempdir()) / "swap-cli-eden"
        folder.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        _uri_to_image(frame_uri).save(folder / f"{stamp}-try{attempt}-camera.jpg", "JPEG")
        _uri_to_image(image_uri).save(folder / f"{stamp}-try{attempt}-edit.jpg", "JPEG")
        return folder
    except Exception:
        return None


def data_uri_size(uri: str) -> tuple[int, int]:
    """(width, height) of an image data URI."""
    return _uri_to_image(uri).size


def reference_to_data_uri(reference: str) -> str:
    """The reference identity (local path, URL or data URI) as a JPEG URI no
    larger than REFERENCE_MAX_SIDE. The backend only accepts inline images."""
    from PIL import Image

    try:
        if reference.startswith("data:image/"):
            img = _uri_to_image(reference)
        elif reference.startswith(("http://", "https://")):
            import httpx

            raw = httpx.get(reference, timeout=20, follow_redirects=True).content
            img = Image.open(io.BytesIO(raw)).convert("RGB")
        else:
            img = Image.open(Path(reference).expanduser()).convert("RGB")
    except Exception as err:
        raise RuntimeError(f"Couldn't read the reference image: {err}") from err
    img.thumbnail((REFERENCE_MAX_SIDE, REFERENCE_MAX_SIDE))
    return _jpeg_uri(img, 90)


# --- control channel messages -------------------------------------------------------


def configure_message(prompt: str, image_url: str | None) -> str:
    msg: dict[str, Any] = {"type": "configure", "prompt": prompt}
    if image_url:
        msg["image_url"] = image_url
    return json.dumps(msg)


def reset_message(prompt: str, image_url: str) -> str:
    return json.dumps({"type": "reset", "prompt": prompt, "image_url": image_url})


STOP_MESSAGE = json.dumps({"type": "stop"})


# --- signalling ----------------------------------------------------------------------


class EdenSignaling(Protocol):
    async def ice_servers(self) -> list[dict[str, Any]]: ...

    async def first_frame(
        self, frame_uri: str, reference_uri: str, size: tuple[int, int] | None = None
    ) -> tuple[str, str]:
        """Returns (first-frame image URI, scene prompt). `size` is the camera
        frame's: the edit must come back at it, or it sometimes keeps the
        original person's hair and clothes (1 in 4 without, 0 in 8 with)."""
        ...

    async def answer(self, sdp: str) -> tuple[str, str]:
        """Returns the runner's (sdp, type)."""
        ...


_MANAGED_ERRORS = {
    "engine_busy": _BUSY_MESSAGE,
    "engine_rejected": "The engine couldn't use this reference image — try a different photo.",
    "session_closed": "This session has ended — press Live to start a new one.",
    "rate_limited": "Too many attempts — wait a minute and try again.",
    "engine_limit_reached": (
        "This session has used its engine allowance — press Live to start a new one."
    ),
    "session_not_live": "This session has ended — press Live to start a new one.",
    "insufficient_credit": "You're out of credit — top up to continue.",
    "provider_auth": "The video engine is unavailable right now — please contact support.",
    "provider_unconfigured": "The video engine is unavailable right now — please contact support.",
}


class ManagedSignaling:
    """Prepaid: our backend runs the fal calls with our key."""

    def __init__(
        self, session_id: str, ice_servers: list[dict[str, Any]], scene_prompt: str
    ) -> None:
        self.session_id = session_id
        self._ice = list(ice_servers)
        self._scene = scene_prompt or SCENE_PROMPT

    async def _post(self, path: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        from .. import credits

        try:
            return await credits._post(
                path, {"sessionId": self.session_id, **payload}, timeout=timeout
            )
        except credits.CreditsError as err:
            if err.code == "content_flagged":
                raise ContentFlaggedError(FLAGGED_MESSAGE) from err
            raise RuntimeError(_MANAGED_ERRORS.get(err.code, f"Engine error: {err.code}")) from err

    async def ice_servers(self) -> list[dict[str, Any]]:
        return self._ice or STUN_ONLY

    async def first_frame(
        self, frame_uri: str, reference_uri: str, size: tuple[int, int] | None = None
    ) -> tuple[str, str]:
        payload: dict[str, Any] = {"frame": frame_uri, "reference": reference_uri}
        if size:
            payload.update(width=size[0], height=size[1])
        data = await self._post("session/eden/first-frame", payload, 60.0)
        self._scene = str(data.get("scenePrompt") or self._scene)
        return str(data.get("image", "")), self._scene

    async def answer(self, sdp: str) -> tuple[str, str]:
        data = await self._post("session/eden/connect", {"sdp": sdp}, 70.0)
        return str(data.get("sdp", "")), str(data.get("type") or "answer")

    @property
    def scene_prompt(self) -> str:
        return self._scene


class DirectSignaling:
    """BYOK: the user's own fal key talks to fal directly."""

    def __init__(self, fal_key: str, transport: Any = None) -> None:
        self._key = fal_key
        self._transport = transport

    def _client(self, timeout: float) -> Any:
        import httpx

        return httpx.AsyncClient(
            timeout=timeout,
            transport=self._transport,
            headers={"Authorization": f"Key {self._key}"},
        )

    async def ice_servers(self) -> list[dict[str, Any]]:
        try:
            async with self._client(10.0) as client:
                r = await client.post(f"{WMA_URL}/ice", json={"app_id": EDEN_APP})
            servers = r.json().get("ice_servers", []) if r.status_code == 200 else []
        except Exception:
            servers = []
        servers = [s for s in servers if isinstance(s, dict) and s.get("urls")]
        return servers or STUN_ONLY

    async def first_frame(
        self, frame_uri: str, reference_uri: str, size: tuple[int, int] | None = None
    ) -> tuple[str, str]:
        body: dict[str, Any] = {
            "prompt": FIRST_FRAME_PROMPT,
            "image_urls": [frame_uri, reference_uri],
            "sync_mode": True,
            "output_format": "jpeg",
            "num_images": 1,
        }
        if size:
            body["image_size"] = {"width": size[0], "height": size[1]}
        async with self._client(60.0) as client:
            r = await client.post(f"{FAL_RUN_URL}/{EDIT_ENDPOINT}", json=body)
        if r.status_code == 422 and "content_policy_violation" in r.text:
            raise ContentFlaggedError(FLAGGED_MESSAGE)
        if r.status_code != 200:
            raise RuntimeError(f"First-frame edit failed (HTTP {r.status_code}): {r.text[:160]}")
        images = r.json().get("images") or [{}]
        url = images[0].get("url", "")
        if not str(url).startswith("data:image/"):
            raise RuntimeError("First-frame edit returned no image.")
        return url, SCENE_PROMPT

    async def answer(self, sdp: str) -> tuple[str, str]:
        """Eden 14B only. A full engine (or no answer in time) means busy."""
        import httpx

        try:
            async with self._client(50.0) as client:
                r = await client.post(
                    f"{WMA_URL}/session", json={"app_id": EDEN_APP, "sdp": sdp, "type": "offer"}
                )
        except httpx.TimeoutException as err:
            raise RuntimeError(_BUSY_MESSAGE) from err
        if r.status_code in BUSY_STATUSES:
            raise RuntimeError(_BUSY_MESSAGE)
        if r.status_code != 200:
            raise RuntimeError(f"Engine refused the session (HTTP {r.status_code}): {r.text[:160]}")
        body = r.json()
        return str(body.get("sdp", "")), str(body.get("type") or "answer")


# --- tracks ----------------------------------------------------------------------


class _StreamEndedError(Exception):
    """Stand-in when aiortc's MediaStreamError isn't importable."""


def _media_stream_error() -> type[Exception]:
    try:
        from aiortc.mediastreams import MediaStreamError
    except ImportError:
        return _StreamEndedError
    return MediaStreamError


class SwitchableTrack:
    """The track handed to the display. Reads from the current Eden stream and,
    when a stream ends, waits for the next one instead of ending the session."""

    kind = "video"

    def __init__(self) -> None:
        self._src: Any = None
        self._changed = asyncio.Event()
        self._stopped = False
        self.last_frame_at = 0.0

    def set_source(self, track: Any) -> None:
        self._src = track
        self._changed.set()

    def stop(self) -> None:
        self._stopped = True
        self._changed.set()

    async def recv(self) -> Any:
        error = _media_stream_error()
        while True:
            if self._stopped:
                raise error
            src = self._src
            if src is None:
                self._changed.clear()
                await self._changed.wait()
                continue
            try:
                frame = await src.recv()
                self.last_frame_at = time.monotonic()
                return frame
            except error:
                if self._stopped:
                    raise
                if self._src is src:  # wait for the reconnect to bring a new stream
                    self._changed.clear()
                    await self._changed.wait()


def _tap_track(camera: Any) -> Any:
    """Wrap the camera so the latest frame is available for a new first frame
    (reference change, reconnect) without stealing frames from the stream."""
    from aiortc.mediastreams import MediaStreamTrack

    class _Tap(MediaStreamTrack):
        kind = "video"

        def __init__(self) -> None:
            super().__init__()
            self.last: Any = None
            self.last_at = 0.0

        async def recv(self) -> Any:
            frame = await camera.recv()
            self.last, self.last_at = frame, time.monotonic()
            return frame

    return _Tap()


# A camera frame older than this means no stream is pulling from the tap.
FRESH_FRAME_S = 1.5
# A webcam's first frames are dark or blank while auto-exposure settles (seen on
# Windows). The first frame for Eden waits until the brightness holds steady.
EXPOSURE_MIN_S = 1.0
EXPOSURE_MAX_S = 4.0
EXPOSURE_WINDOW = 6  # frames
EXPOSURE_STEADY = 3.0  # brightness swing across the window, out of 255
# A frame this dark (out of 255) carries no picture: privacy shutter, Windows
# camera permission off, another app holding the camera, or still starting.
BLACK_LEVEL = 5.0
BLACK_CAMERA_S = 8.0
BLACK_CAMERA_MESSAGE = (
    "Your camera is sending a black picture. Open its privacy shutter, allow apps to "
    "use the camera (Windows Settings > Privacy & security > Camera), close other apps "
    "using it, or pick another camera."
)
# No output frame for this long while live → the stream died silently.
STALL_S = 20.0
WATCHDOG_EVERY_S = 5.0
CHANNEL_OPEN_TIMEOUT_S = 15.0


class EdenConnection:
    def __init__(
        self,
        *,
        camera: Any,
        signaling: EdenSignaling,
        on_remote_stream: Callable[[Any], None],
        notify: Callable[[str], None],
        quit_event: Any,
    ) -> None:
        self._signaling = signaling
        self._on_remote_stream = on_remote_stream
        self._notify = notify
        self._quit = quit_event
        self.tap = _tap_track(camera)
        self.output = SwitchableTrack()
        self._announced = False
        self.pc: Any = None
        self.channel: Any = None
        self._channel_open = asyncio.Event()
        self.reference: str | None = None
        self._reference_uri: str | None = None
        self.scene_prompt = SCENE_PROMPT
        # The last first frame that kept the room — reused on a reconnect if a
        # new edit can't be made (the room hasn't changed in 10 minutes).
        self._last_anchor: str | None = None
        self._got_track = asyncio.Event()
        self._closing = False
        self._reconnecting = False
        # Serialises reconnects and identity changes, so a reference switch is
        # never sent to a stream that is being replaced.
        self._lock = asyncio.Lock()
        # Every peer connection created and not yet closed — a failure halfway
        # through negotiation must not leave a paid runner stream behind.
        self._pcs: set[Any] = set()
        self._tasks: set[asyncio.Task[Any]] = set()
        self._exposure_settled = False

    def _spawn(self, coro: Any) -> None:
        task = asyncio.ensure_future(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _close_pc(self, pc: Any) -> None:
        self._pcs.discard(pc)
        with suppress(Exception, asyncio.CancelledError):
            await pc.close()

    async def _current_frame(self, newer_than: float = 0.0) -> Any:
        """A fresh camera frame, taken after `newer_than` (a monotonic time).
        Uses what the live stream last sent; reads the camera directly when
        nothing is pulling (before connect, mid-reconnect). Never a black one:
        a camera that sends only black for BLACK_CAMERA_S raises."""
        tap = self.tap
        if (
            tap.last is not None
            and tap.last_at > newer_than
            and time.monotonic() - tap.last_at <= FRESH_FRAME_S
        ):
            # The live stream is pulling frames; don't read the camera alongside it.
            if frame_brightness(tap.last) < BLACK_LEVEL:
                raise RuntimeError(BLACK_CAMERA_MESSAGE)
            return tap.last
        frame = await self._settled_frame(just_opened=not self._exposure_settled)
        self._exposure_settled = True
        return frame

    async def _settled_frame(self, just_opened: bool = True) -> Any:
        """The next frame that isn't black. For a camera that has just opened,
        one taken once auto-exposure has settled: after EXPOSURE_MIN_S, when the
        brightness of the last few frames holds steady — or at EXPOSURE_MAX_S
        regardless. Black frames (shutter closed, camera still starting) never
        count; BLACK_CAMERA_S of nothing else is an error."""
        from collections import deque

        start = time.monotonic()
        recent: deque[float] = deque(maxlen=EXPOSURE_WINDOW)
        while True:
            frame = await self.tap.recv()
            level = frame_brightness(frame)
            elapsed = time.monotonic() - start
            if level < BLACK_LEVEL:
                recent.clear()
                if elapsed >= BLACK_CAMERA_S:
                    raise RuntimeError(BLACK_CAMERA_MESSAGE)
                continue
            if not just_opened:
                return frame
            recent.append(level)
            steady = len(recent) == EXPOSURE_WINDOW and max(recent) - min(recent) <= EXPOSURE_STEADY
            if elapsed >= EXPOSURE_MAX_S or (elapsed >= EXPOSURE_MIN_S and steady):
                return frame

    async def _make_anchor(self, reference_uri: str | None) -> str | None:
        """The camera frame with only the person replaced, sized for Eden.

        The edit occasionally returns the reference photo's own scene instead of
        the customer's room; Eden would then animate that photo (frozen, wrong
        background). Such results are detected and the edit retried."""
        if not reference_uri:
            return None
        self._notify("Preparing your look…")
        best = 0.0
        taken_at = 0.0
        flagged = 0
        for attempt in range(1, ANCHOR_ATTEMPTS + 1):
            # A new frame each time: the last one may have been the problem.
            frame_uri = frame_to_data_uri(await self._current_frame(newer_than=taken_at))
            taken_at = self.tap.last_at
            try:
                image, scene = await self._signaling.first_frame(
                    frame_uri, reference_uri, data_uri_size(frame_uri)
                )
            except ContentFlaggedError:
                # Often borderline: the same photo passes with another frame.
                flagged += 1
                print(
                    "[runtime] the safety filter flagged this camera picture, "
                    f"attempt {attempt}/{ANCHOR_ATTEMPTS}",
                    flush=True,
                )
                if attempt < ANCHOR_ATTEMPTS:
                    self._notify("Preparing your look… (retrying)")
                    await asyncio.sleep(FLAG_RETRY_S)
                continue
            self.scene_prompt = scene or self.scene_prompt
            score = background_similarity(_uri_to_image(frame_uri), _uri_to_image(image))
            if score >= BACKGROUND_MATCH_MIN:
                anchor = shrink_data_uri(image)
                self._last_anchor = anchor
                return anchor
            best = max(best, score)
            saved = _save_rejected_edit(frame_uri, image, attempt)
            level = frame_brightness(_uri_to_image(frame_uri))
            print(
                f"[runtime] engine first frame lost the room (match {score:.2f}, "
                f"camera brightness {level:.0f}), attempt {attempt}/{ANCHOR_ATTEMPTS}"
                + (f" — saved to {saved}" if saved else ""),
                flush=True,
            )
            self._notify("Preparing your look… (retrying)")
        if flagged == ANCHOR_ATTEMPTS:
            raise RuntimeError(FLAGGED_MESSAGE)
        raise RuntimeError(
            "Couldn't place this person into your room. Try a clear, front-facing "
            "photo of a face on a plain background."
            f" (best match {best:.2f})"
        )

    async def start(self, reference: str | None) -> None:
        reference_uri = reference_to_data_uri(reference) if reference else None
        async with self._lock:
            anchor = await self._make_anchor(reference_uri)
            await self._open_stream(anchor)
            self.reference, self._reference_uri = reference or None, reference_uri
        await self._got_track.wait()
        self._spawn(self._watchdog())

    async def _open_stream(self, anchor: str | None) -> None:
        from aiortc import (
            RTCConfiguration,
            RTCIceServer,
            RTCPeerConnection,
            RTCSessionDescription,
        )

        servers = await self._signaling.ice_servers()
        pc = RTCPeerConnection(
            RTCConfiguration(
                iceServers=[
                    RTCIceServer(
                        urls=s["urls"], username=s.get("username"), credential=s.get("credential")
                    )
                    for s in servers
                ]
            )
        )
        self._pcs.add(pc)
        try:
            channel = pc.createDataChannel("control")
            channel_open = asyncio.Event()
            configure = configure_message(self.scene_prompt, anchor)

            @pc.on("track")
            def _on_track(track: Any) -> None:
                if track.kind != "video":
                    return
                self.output.set_source(track)
                if not self._announced:
                    self._announced = True
                    self._on_remote_stream(self.output)
                self._got_track.set()

            @pc.on("connectionstatechange")
            async def _on_state() -> None:
                if pc.connectionState == "failed" and pc is self.pc and not self._closing:
                    print("[runtime] engine link failed — reconnecting", flush=True)
                    self._spawn(self._reconnect())

            @channel.on("open")
            def _on_open() -> None:
                channel.send(configure)
                channel_open.set()

            @channel.on("message")
            def _on_message(raw: Any) -> None:
                self._handle(raw, pc)

            pc.addTransceiver(self.tap, direction="sendrecv")
            await pc.setLocalDescription(await pc.createOffer())
            sdp, kind = await self._signaling.answer(pc.localDescription.sdp)
            if self._closing:
                raise asyncio.CancelledError
            await pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type=kind))
        except BaseException:
            await self._close_pc(pc)
            raise
        self.pc, self.channel, self._channel_open = pc, channel, channel_open
        print("[runtime] engine stream negotiated", flush=True)

    def _handle(self, raw: Any, pc: Any) -> None:
        try:
            msg = json.loads(raw if isinstance(raw, str) else raw.decode())
        except Exception:
            return
        kind = msg.get("type")
        if kind == "stream_exhausted" and pc is self.pc and not self._closing:
            self._spawn(self._reconnect())
        elif kind == "error":
            print(f"[runtime] engine error: {str(msg.get('error'))[:200]}", flush=True)
            if not msg.get("retryable") and pc is self.pc and not self._closing:
                self._notify("Engine error — reconnecting…")
                self._spawn(self._reconnect())
        elif kind in ("configured", "reset_applied", "session_info"):
            print(f"[runtime] engine {kind}", flush=True)

    async def _watchdog(self) -> None:
        """Reconnect when the picture freezes: a stream can die without a
        `stream_exhausted` or a failed link, and the meter keeps running."""
        while not self._closing:
            await asyncio.sleep(WATCHDOG_EVERY_S)
            last = self.output.last_frame_at
            if self._reconnecting or self._closing or not last:
                continue
            if time.monotonic() - last > STALL_S:
                print("[runtime] engine video stalled — reconnecting", flush=True)
                self._spawn(self._reconnect())

    async def _reconnect(self) -> None:
        """Eden ends each stream after 600 s; open the next one under the same
        metered session and hand its video to the same output track."""
        if self._reconnecting or self._closing:
            return
        self._reconnecting = True
        try:
            async with self._lock:
                for attempt in range(1, RECONNECT_ATTEMPTS + 1):
                    if self._closing:
                        return
                    try:
                        self._notify("Refreshing the engine…")
                        # Build the anchor while the old stream still pulls
                        # fresh camera frames, then replace the stream.
                        try:
                            anchor = await self._make_anchor(self._reference_uri)
                        except asyncio.CancelledError:
                            raise
                        except Exception as err:
                            if self._last_anchor is None:
                                raise
                            print(f"[runtime] reusing the last first frame ({err})", flush=True)
                            anchor = self._last_anchor
                        if self.pc is not None:
                            old, self.pc, self.channel = self.pc, None, None
                            await self._close_pc(old)
                        await self._open_stream(anchor)
                        self.output.last_frame_at = time.monotonic()
                        self._notify("Live")
                        return
                    except asyncio.CancelledError:
                        raise
                    except Exception as err:
                        print(f"[runtime] engine reconnect {attempt} failed: {err}", flush=True)
                        await asyncio.sleep(2 * attempt)
                self._notify("Engine unavailable — session ended.")
                self._quit.set()
        finally:
            self._reconnecting = False

    async def set_identity(self, reference: str) -> None:
        """Switch to a new reference. Committed only once the runner has been
        told; if that fails, a later call with the same reference retries."""
        if not reference or reference == self.reference:
            return
        reference_uri = reference_to_data_uri(reference)
        async with self._lock:
            anchor = await self._make_anchor(reference_uri)
            channel = self.channel
            if anchor is None or channel is None:
                raise RuntimeError("The engine isn't connected — try again in a moment.")
            await asyncio.wait_for(self._channel_open.wait(), CHANNEL_OPEN_TIMEOUT_S)
            channel.send(reset_message(self.scene_prompt, anchor))
            self.reference, self._reference_uri = reference, reference_uri

    async def cleanup(self) -> None:
        self._closing = True
        if self.channel is not None and self.channel.readyState == "open":
            with suppress(Exception):
                self.channel.send(STOP_MESSAGE)
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        for task in tasks:
            with suppress(Exception, asyncio.CancelledError):
                await task
        for pc in list(self._pcs):
            await self._close_pc(pc)
        self.pc, self.channel = None, None
        self.output.stop()


class _EdenSession:
    def __init__(self, conn: EdenConnection) -> None:
        self._conn = conn

    async def set_identity(self, prompt: str, reference: str) -> None:
        await self._conn.set_identity(reference)

    async def disconnect(self) -> None:
        with suppress(Exception, asyncio.CancelledError):
            await self._conn.cleanup()


def _signaling_for(opts: Any) -> EdenSignaling:
    session_id = (getattr(opts, "managed_session_id", "") or "").strip()
    if session_id:
        return ManagedSignaling(
            session_id,
            list(getattr(opts, "managed_ice_servers", ()) or ()),
            getattr(opts, "managed_scene_prompt", "") or SCENE_PROMPT,
        )
    key = (getattr(opts, "fal_api_key", "") or "").strip()
    if not key:
        raise RuntimeError(
            "No fal API key set. Get one at https://fal.ai/dashboard/keys, then "
            "run `swap setup` (or set it in ⚙ Settings)."
        )
    return DirectSignaling(key)


class EdenProvider:
    """Runs Eden Live: only the person changes, the room stays."""

    name = "eden"
    app_id = EDEN_APP

    def frame_spec(self, opts: Any) -> FrameSpec:
        return EDEN_FRAME_SPEC

    async def connect(
        self,
        *,
        camera: Any,
        opts: Any,
        on_remote_stream: Callable[[Any], None],
        notify: Callable[[str], None],
        quit_event: Any,
    ) -> _EdenSession:
        signaling = _signaling_for(opts)
        try:
            import aiortc  # noqa: F401
        except ImportError as err:  # pragma: no cover - depends on install extras
            raise RuntimeError("The engine needs aiortc. Run:  pip install aiortc") from err

        conn = EdenConnection(
            camera=camera,
            signaling=signaling,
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
                f"engine connection timed out after {CONNECT_TIMEOUT_S:.0f}s. "
                "The engine may be busy, or a firewall is blocking UDP — try again shortly."
            ) from exc
        except BaseException:
            await conn.cleanup()
            raise
        return _EdenSession(conn)
