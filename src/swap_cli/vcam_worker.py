"""Virtual-camera output on its own thread.

Sending a frame to the virtual camera blocks: colour conversion, the driver
call, pyvirtualcam's frame pacing (`sleep_until_next_frame`, up to a whole
frame interval) and, in voice sync mode, JPEG encode/decode for the delay line.
On the session's event loop that would delay everything else on it — including
the voice changer's microphone timestamps. So the display loop only hands each
frame over here; a bounded queue keeps the newest few, dropping the oldest if
the camera side falls behind.
"""

from __future__ import annotations

import contextlib
import queue
import threading
from collections.abc import Callable
from typing import Any

import numpy as np

MAX_QUEUE = 3


class VcamWorker:
    def __init__(
        self,
        handle: Callable[[np.ndarray, float, float], None],
        *,
        max_queue: int = MAX_QUEUE,
    ) -> None:
        """`handle(frame, arrived_at, hold_s)` runs on the worker thread."""
        self._handle = handle
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max(1, max_queue))
        self.dropped = 0
        self._thread = threading.Thread(target=self._run, name="vcam-output", daemon=True)
        self._thread.start()

    def submit(self, frame: np.ndarray, arrived: float, hold: float) -> None:
        """Never blocks the caller: if the queue is full the oldest frame goes."""
        item = (frame, arrived, hold)
        while True:
            try:
                self._queue.put_nowait(item)
                return
            except queue.Full:
                try:
                    self._queue.get_nowait()
                    self.dropped += 1
                except queue.Empty:
                    pass

    def close(self, timeout: float = 2.0) -> None:
        """Finish the frames already queued, then stop the thread."""
        while True:
            try:
                self._queue.put(None, timeout=timeout)
                break
            except queue.Full:  # a wedged driver call; give up on the backlog
                with contextlib.suppress(queue.Empty):
                    self._queue.get_nowait()
        self._thread.join(timeout)

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            try:
                self._handle(*item)
            except Exception as err:  # one bad frame must not stop the camera
                print(f"[display] vcam send error: {err}", flush=True)
