"""Render an aiortc remote video track in a cv2.imshow window.

Also handles snapshot-on-keypress, optional MP4 recording, and
(Sprint 14k) optional output to a virtual camera device so apps like
Zoom/Meet/Discord see the deepfake stream directly.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

if TYPE_CHECKING:
    from aiortc.mediastreams import MediaStreamTrack

    from .watermark import WatermarkRemover


WINDOW_TITLE = "swap — Lucy 2 live"


class Display:
    """Pulls frames from a remote MediaStreamTrack and renders them.

    Press Q in the window or call `stop()` to terminate the loop.
    """

    def __init__(
        self,
        track: MediaStreamTrack,
        *,
        record_path: Path | None = None,
        on_quit: callable = lambda: None,  # type: ignore[assignment]
        virtual_camera: bool = False,
        vcam_backend: str = "obs",
        watermark: WatermarkRemover | None = None,
        watermark_enabled: callable | None = None,  # type: ignore[valid-type]
        show_window: bool = True,
        on_first_frame: callable | None = None,  # type: ignore[valid-type]
        video_delay: callable | None = None,  # type: ignore[valid-type]
        motion_tap: callable | None = None,  # type: ignore[valid-type]
    ) -> None:
        self._track = track
        # Sees each swapped frame and when it arrived (lip sync's engine-delay
        # meter, engine_latency.py). Never allowed to break the stream.
        self._motion_tap = motion_tap
        self._record_path = record_path
        self._on_quit = on_quit
        self._virtual_camera = virtual_camera
        # Fired once, when a frame has actually been decoded. Managed mode
        # starts BILLING here: the backend's first tick stamps the start and
        # charges nothing, so hooking anything earlier (the track arriving,
        # say) would start the customer's clock before they see a picture.
        self._on_first_frame = on_first_frame
        # Which camera driver receives the frames. "obs" = pyvirtualcam →
        # OBS Virtual Camera (a DirectShow filter). "droidcam" = DroidCam's real
        # camera driver, which Media Foundation / Store apps enumerate — notably
        # WhatsApp Desktop, which refuses DirectShow virtual cameras entirely.
        self._vcam_backend = vcam_backend
        self._vcam_kind: str | None = None  # set once a backend actually opens
        # Whether THIS loop owns the cv2 preview window. False on macOS GUI: the
        # session runs on a worker thread and macOS forbids cv2 HighGUI off the
        # main thread, so the GUI pumps the SAME cv2 window from the main thread
        # (via latest_frame()) instead. The window is identical either way.
        self._show_window = show_window
        # Sprint 15: optional per-frame watermark remover. None = no-op.
        # Injected as a configured instance so _loop stays thin and the
        # remover is unit-testable in isolation.
        self._watermark = watermark
        # Polled each frame so the GUI switch applies mid-session. None = on
        # whenever a remover was built.
        self._watermark_enabled = watermark_enabled
        # Voice sync: seconds to hold frames back on the VIRTUAL CAMERA only
        # (the preview and the recording stay live). Read every frame so it
        # follows the voice changer starting/stopping and the user's fine-tune.
        # None or 0 = frames go out exactly as before.
        self._video_delay = video_delay
        self._delay_line: Any = None
        # Frames go to the virtual camera from a worker thread (vcam_worker.py)
        # so driver calls, frame pacing and delay-line encoding never block the
        # session's event loop (the voice changer shares it). Created on the
        # first frame; never at all when the virtual camera is off.
        self._vcam_worker: Any = None
        self._vcam_queue = 3
        self._clock = time.monotonic
        self._writer: cv2.VideoWriter | None = None
        # pyvirtualcam.Camera — lazy-init on first frame so we know the
        # actual width/height from Decart's stream rather than guessing.
        self._vcam: Any = None
        self._task: asyncio.Task[None] | None = None
        self._stopped = asyncio.Event()
        self._latest_bgr: np.ndarray | None = None
        # Raw (pre-removal) frame, kept so the W-key capture grabs the badge
        # even while watermark removal is on.
        self._latest_raw_bgr: np.ndarray | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._stopped.set()
        if self._task:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
        if self._vcam_worker is not None:  # finish sending, then close the driver
            with suppress(Exception):
                await asyncio.to_thread(self._vcam_worker.close)
            self._vcam_worker = None
        if self._writer is not None:
            self._writer.release()
        if self._vcam is not None:
            with suppress(Exception):
                self._vcam.close()
            self._vcam = None
        if self._show_window:
            cv2.destroyAllWindows()

    def snapshot(self, dest: Path) -> bool:
        """Save the most recent rendered frame as JPEG. Returns success."""
        if self._latest_bgr is None:
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        return cv2.imwrite(str(dest), self._latest_bgr)

    def latest_frame(self) -> np.ndarray | None:
        """Most recent processed (cleaned) frame — so the macOS GUI can pump the
        cv2 window from the main thread. Rebound atomically each frame."""
        return self._latest_bgr

    def latest_raw_frame(self) -> np.ndarray | None:
        """Most recent RAW (pre-removal) frame — for the W-key watermark capture."""
        return self._latest_raw_bgr

    def _watermark_on(self) -> bool:
        if self._watermark_enabled is None:
            return True
        try:
            return bool(self._watermark_enabled())
        except Exception:  # a broken hook must not kill the stream
            return False

    async def _loop(self) -> None:
        if self._show_window:
            cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW_TITLE, 960, 540)
        first_frame = True
        try:
            while not self._stopped.is_set():
                frame = await self._track.recv()
                bgr = frame.to_ndarray(format="bgr24")
                if self._motion_tap is not None:
                    with suppress(Exception):
                        self._motion_tap(bgr, self._clock())
                self._latest_raw_bgr = bgr  # keep the un-cleaned frame for W capture
                if self._on_first_frame is not None:
                    callback, self._on_first_frame = self._on_first_frame, None
                    with suppress(Exception):  # never let a hook kill the stream
                        callback()
                # Sprint 15: strip the Decart watermark before anything
                # downstream sees the frame. process() never raises — it
                # returns the frame unchanged on any failure.
                if self._watermark is not None and self._watermark_on():
                    bgr = self._watermark.process(bgr)
                self._latest_bgr = bgr
                self._maybe_init_writer(bgr.shape, fps_guess=20)
                if self._writer is not None:
                    self._writer.write(bgr)
                # Sprint 14k: also push the frame to the OBS Virtual Camera
                # driver so Zoom/Meet/Discord pick it up as a real camera.
                # pyvirtualcam expects RGB.
                if self._virtual_camera:
                    if self._vcam_worker is None:
                        from .vcam_worker import VcamWorker

                        self._vcam_worker = VcamWorker(
                            self._vcam_frame, max_queue=self._vcam_queue
                        )
                    self._vcam_worker.submit(bgr, self._clock(), self._video_hold())
                if not self._show_window:
                    # macOS GUI: the main thread owns the cv2 window (pumped via
                    # latest_frame()) and the W/Q keys. Yield if we're not pacing
                    # via the vcam so the loop doesn't spin hot.
                    if not self._virtual_camera:
                        await asyncio.sleep(0)
                    first_frame = False
                    continue
                cv2.imshow(WINDOW_TITLE, bgr)
                if first_frame:
                    # Flash topmost so the cv2 window pops above the tk GUI on
                    # Windows. We don't want it pinned forever — just one beat.
                    with suppress(Exception):
                        cv2.setWindowProperty(WINDOW_TITLE, cv2.WND_PROP_TOPMOST, 1)
                        cv2.waitKey(1)
                        cv2.setWindowProperty(WINDOW_TITLE, cv2.WND_PROP_TOPMOST, 0)
                    first_frame = False
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):  # q or ESC
                    self._on_quit()
                    self._stopped.set()
                    break
                if key in (ord("w"), ord("W")):  # Sprint 15: capture watermark
                    self._capture_watermark_template()
        except asyncio.CancelledError:
            raise
        except Exception as err:  # noqa: BLE001 — show + exit cleanly
            # The Decart remote track raises (often with an empty message) when
            # the connection drops. End the session cleanly so it doesn't hang
            # in "reconnecting" — the user can click Live again.
            detail = str(err) or err.__class__.__name__
            print(f"[display] stream ended: {detail} — stopping session.", flush=True)
            with suppress(Exception):
                self._on_quit()
            self._stopped.set()
        finally:
            if self._show_window:
                cv2.destroyAllWindows()

    def capture_watermark(self, roi: tuple[int, int, int, int] | None = None) -> None:
        """Public entry for the macOS GUI's main-thread W key. With roi=None it
        runs cv2.selectROI (which the GUI calls on the main thread, so it works
        on macOS); the rest of the logic is shared with the in-window W key."""
        self._capture_watermark_template(roi=roi)

    def _capture_watermark_template(
        self, roi: tuple[int, int, int, int] | None = None
    ) -> None:
        """Drag-select the watermark on the current frame and save it as the
        template PNG (Sprint 15). Bound to the `w` key in the preview window.

        Captures from the RAW (pre-removal) frame so it works even while
        removal is on but not matching. Persists the path AND the frame width
        so the multi-scale match centers exactly, then HOT-RELOADS the live
        remover so removal starts immediately — no restart needed.
        """
        # Prefer the raw frame; fall back to the displayed one.
        source = self._latest_raw_bgr
        if source is None:
            source = self._latest_bgr
        if source is None:
            print("[display] no frame yet — can't capture watermark.", flush=True)
            return
        try:
            from . import config as _config

            if roi is None:
                roi = cv2.selectROI(
                    "select watermark — ENTER to save, C to cancel",
                    source,
                    showCrosshair=False,
                )
                cv2.destroyWindow("select watermark — ENTER to save, C to cancel")
            x, y, w, h = (int(v) for v in roi)
            if w <= 0 or h <= 0:
                print("[display] watermark capture cancelled.", flush=True)
                return
            # Guard against a stray click saving a junk template that then
            # matches nothing — the badge is ~150–260px wide.
            if w < 20 or h < 10:
                print(
                    f"[display] selection too small ({w}x{h}) — press W again "
                    "and drag a box around the whole badge.",
                    flush=True,
                )
                return
            crop = source[y : y + h, x : x + w]
            crop = _tighten_to_badge(crop)  # shrink a loose box to the strokes
            frame_width = int(source.shape[1])
            dest = default_watermark_template_path()
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(dest), crop):
                print(f"[display] failed to write template → {dest}", flush=True)
                return
            _config.update(
                watermark_template=str(dest),
                watermark_template_width=frame_width,
            )
            print(
                f"[display] watermark template saved → {dest} "
                f"(from {frame_width}px-wide frame)",
                flush=True,
            )
            # Hot-reload: rebuild the live remover from the just-saved config so
            # removal starts THIS frame — no restart. Pressing W is a clear
            # intent to remove, so we enable even if the toggle was off.
            from .watermark import WatermarkRemover

            new = WatermarkRemover.from_config(_config.load(), enabled=True)
            if new is not None:
                self._watermark = new
                print(
                    "[display] watermark removal now using the captured template "
                    "(live) — if the badge is still visible, press W again and "
                    "box it tighter.",
                    flush=True,
                )
        except Exception as err:  # noqa: BLE001 — capture is best-effort
            print(f"[display] watermark capture error: {err}", flush=True)

    def _video_hold(self) -> float:
        if self._video_delay is None:
            return 0.0
        try:
            return max(0.0, float(self._video_delay()))
        except Exception:  # a broken hook must not kill the stream
            return 0.0

    def _vcam_frame(self, bgr: np.ndarray, arrived: float, hold: float) -> None:
        """Worker thread: one frame to the virtual camera (after the delay line)."""
        self._maybe_init_vcam(bgr.shape, fps_guess=20)
        if self._vcam is None:
            return
        out = self._delayed_for_vcam(bgr, arrived, hold)
        if out is not None:
            # Errors are logged by the worker; one bad frame doesn't tear the
            # driver down.
            self._send_to_vcam(out)

    def _delayed_for_vcam(
        self, bgr: np.ndarray, arrived: float | None = None, hold: float | None = None
    ) -> np.ndarray | None:
        """The frame the virtual camera should show now (None = nothing new).
        `arrived` is when the frame reached us; the hold is measured from it."""
        hold = self._video_hold() if hold is None else hold
        if hold <= 0 and self._delay_line is None:
            return bgr  # no sync: exactly the old path, no encoding
        if self._delay_line is None:
            from .video_delay import FrameDelayLine

            self._delay_line = FrameDelayLine()
        return self._delay_line.push(bgr, hold, now=arrived)

    def _maybe_init_writer(self, shape: tuple[int, ...], fps_guess: int) -> None:
        if self._record_path is None or self._writer is not None:
            return
        h, w = shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
        self._record_path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = cv2.VideoWriter(str(self._record_path), fourcc, fps_guess, (w, h))

    def _send_to_vcam(self, bgr: np.ndarray) -> None:
        """Hand one frame to whichever camera driver is open.

        DroidCam takes BGR and does its own resize + YUYV packing (it renders at
        whatever geometry the consuming app asked for). pyvirtualcam wants RGB at
        the size it was opened with, and paces the loop itself.
        """
        if self._vcam_kind == "droidcam":
            self._vcam.send(bgr)
            return
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self._vcam.send(rgb)
        self._vcam.sleep_until_next_frame()

    def _maybe_init_vcam(self, shape: tuple[int, ...], fps_guess: int) -> None:
        """Open the camera output on the first frame so we use the actual stream
        resolution. Silently no-ops if the driver isn't installed — the preview
        window keeps working in that case."""
        if self._vcam is not None:
            return
        if self._vcam_backend == "droidcam":
            self._init_droidcam()
            return
        try:
            import pyvirtualcam  # type: ignore[import-not-found]
        except ImportError:
            # Pure-Python wrapper missing; ship hint via the doctor row.
            self._virtual_camera = False
            print(
                "[display] vcam: pyvirtualcam not installed — `pip install pyvirtualcam`",
                flush=True,
            )
            return
        h, w = shape[:2]
        try:
            # backend=None lets pyvirtualcam pick the right one per OS:
            # Windows → OBS Virtual Camera, macOS → OBS, Linux → v4l2loopback.
            self._vcam = pyvirtualcam.Camera(width=w, height=h, fps=fps_guess)
            self._vcam_kind = "obs"
            print(
                f"[display] vcam ready: '{self._vcam.device}' "
                f"{w}x{h}@{fps_guess}fps — Zoom/Meet/Discord can pick it now.\n"
                "[display] Note: WhatsApp Desktop does NOT accept this camera "
                "(it ignores DirectShow virtual cameras) — use the DroidCam "
                "output for WhatsApp.",
                flush=True,
            )
        except Exception as err:  # noqa: BLE001
            # Driver not installed, busy, or fps unsupported. Disable vcam
            # for this session and keep the preview window healthy.
            self._virtual_camera = False
            self._vcam = None
            print(
                f"[display] vcam unavailable: {err}\n"
                "[display] Install OBS Studio for the OBS Virtual Camera driver: "
                "https://obsproject.com/download",
                flush=True,
            )

    def _init_droidcam(self) -> None:
        """Open DroidCam's shared-memory camera.

        No geometry is passed: unlike pyvirtualcam, the DroidCam driver dictates
        the resolution (whatever the consuming app requested) and we resize each
        frame to match, so there's nothing to negotiate up front.
        """
        from .droidcam import DroidCamSink, DroidCamUnavailableError

        try:
            sink = DroidCamSink()
            sink.open()
        except DroidCamUnavailableError as err:
            self._virtual_camera = False
            self._vcam = None
            print(
                f"[display] DroidCam output unavailable: {err}\n"
                "[display] Install the DroidCam drivers (Device Manager should "
                "list 'Droidcam Video'), then start the session again.",
                flush=True,
            )
            return
        self._vcam = sink
        self._vcam_kind = "droidcam"
        print(
            "[display] DroidCam output ready — pick 'Droidcam Video' as your "
            "camera in WhatsApp/Zoom/Meet. Frames start once an app opens it.",
            flush=True,
        )


def _tighten_to_badge(crop: np.ndarray) -> np.ndarray:
    """Shrink a (possibly loose) selection to the badge's bright strokes, so a
    sloppy drag still yields a tight, background-free template that matches
    with high confidence. Uses the same white top-hat as the matcher; returns
    the original crop if no clear strokes are found."""
    try:
        if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
            return crop
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        top = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        _ret, strokes = cv2.threshold(top, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        ys, xs = np.where(strokes > 0)
        if xs.size < 20:  # not enough signal — keep the user's box
            return crop
        m = 6  # small margin around the strokes
        x0 = max(0, int(xs.min()) - m)
        y0 = max(0, int(ys.min()) - m)
        x1 = min(crop.shape[1], int(xs.max()) + m + 1)
        y1 = min(crop.shape[0], int(ys.max()) + m + 1)
        tight = crop[y0:y1, x0:x1]
        if tight.shape[0] < 8 or tight.shape[1] < 20:
            return crop
        print(
            f"[display] tightened selection {crop.shape[1]}x{crop.shape[0]} "
            f"-> {tight.shape[1]}x{tight.shape[0]} (badge strokes)",
            flush=True,
        )
        return tight
    except Exception:  # noqa: BLE001 — tightening is best-effort
        return crop


def default_watermark_template_path() -> Path:
    """Canonical location for the captured watermark template PNG."""
    from platformdirs import user_config_dir

    from .config import APP_NAME

    return Path(user_config_dir(APP_NAME)) / "watermarks" / "watermark.png"


def default_snapshot_path() -> Path:
    ts = time.strftime("%Y%m%d-%H%M%S")
    return Path.cwd() / "snapshots" / f"swap-{ts}.jpg"


def default_recording_path() -> Path:
    ts = time.strftime("%Y%m%d-%H%M%S")
    return Path.cwd() / "recordings" / f"swap-{ts}.mp4"
