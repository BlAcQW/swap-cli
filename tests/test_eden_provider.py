"""Eden Live engine: the parts that decide whether only the person changes.

Eden re-renders the whole frame from a "reference first frame". The provider's
job is to build that frame from the customer's OWN camera frame (so the room
survives), keep it under Eden's size limit, configure the runner, and keep the
stream alive across Eden's 10-minute cap. The network calls are faked here; a
live run against fal is a separate manual check.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import sys
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

# Same stub-eviction as test_providers.py: earlier test modules install bare
# stand-ins for aiortc/av/cv2 so they run without the media stack. The lifecycle
# tests below negotiate a real (offline) peer connection, so evict the stubs.
for _name, _marker in (("aiortc", "RTCPeerConnection"), ("av", "VideoFrame"), ("cv2", "imencode")):
    _stub = sys.modules.get(_name)
    if _stub is not None and not hasattr(_stub, _marker):
        for _m in [m for m in sys.modules if m == _name or m.startswith(_name + ".")]:
            del sys.modules[_m]
        sys.modules.pop("swap_cli.providers.eden", None)

from swap_cli import credits  # noqa: E402
from swap_cli.providers import eden, get_provider  # noqa: E402


@pytest.fixture(autouse=True)
def _rejected_edits_stay_in_the_test(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Rejected first frames are saved to the temp folder; keep them out of the real one."""
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


def _jpeg_uri(w: int = 1280, h: int = 720, noise: bool = True) -> str:
    rng = np.random.default_rng(1)
    arr = (
        rng.integers(0, 255, (h, w, 3), dtype=np.uint8) if noise else np.zeros((h, w, 3), np.uint8)
    )
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=95)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _decode(uri: str) -> Image.Image:
    assert uri.startswith("data:image/jpeg;base64,")
    return Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1])))


# --- images -------------------------------------------------------------------


def test_shrink_keeps_the_anchor_under_edens_limit() -> None:
    big = _jpeg_uri()
    assert len(big) > eden.MAX_ANCHOR_CHARS
    small = eden.shrink_data_uri(big)
    assert len(small) <= eden.MAX_ANCHOR_CHARS
    img = _decode(small)
    # Aspect ratio survives, so the anchor still lines up with the camera.
    assert abs(img.width / img.height - 1280 / 720) < 0.02


def test_shrink_leaves_a_small_image_alone() -> None:
    tiny = _jpeg_uri(64, 36, noise=False)
    assert eden.shrink_data_uri(tiny) == tiny


def test_frame_to_data_uri_downscales_the_camera_frame() -> None:
    arr = np.zeros((720, 1280, 3), dtype=np.uint8)
    uri = eden.frame_to_data_uri(arr)
    assert _decode(uri).size == (eden.EDIT_FRAME_WIDTH, round(720 * eden.EDIT_FRAME_WIDTH / 1280))


def test_reference_from_a_local_file(tmp_path: Path) -> None:
    p = tmp_path / "face.png"
    Image.new("RGB", (2000, 1000), "red").save(p)
    uri = eden.reference_to_data_uri(str(p))
    img = _decode(uri)
    assert max(img.size) == eden.REFERENCE_MAX_SIDE


def test_reference_that_does_not_exist_fails_clearly() -> None:
    with pytest.raises(RuntimeError, match="reference"):
        eden.reference_to_data_uri("/no/such/face.jpg")


# --- control messages -----------------------------------------------------------


def test_configure_and_reset_carry_the_scene_and_anchor() -> None:
    cfg = json.loads(eden.configure_message("scene", "data:image/jpeg;base64,AA"))
    assert cfg == {"type": "configure", "prompt": "scene", "image_url": "data:image/jpeg;base64,AA"}
    reset = json.loads(eden.reset_message("scene", "data:image/jpeg;base64,BB"))
    assert reset == {"type": "reset", "prompt": "scene", "image_url": "data:image/jpeg;base64,BB"}
    # No reference → let Eden anchor on the camera frame itself.
    assert "image_url" not in json.loads(eden.configure_message("scene", None))


def test_scene_prompt_keeps_the_room() -> None:
    assert "room" in eden.SCENE_PROMPT.lower()
    assert len(eden.SCENE_PROMPT) <= 2000
    assert "only the person" in eden.FIRST_FRAME_PROMPT.lower()


# --- managed signalling (our backend runs the fal calls) -------------------------


async def test_managed_signalling_uses_the_eden_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, dict]] = []

    async def fake_post(path: str, payload=None, timeout=None):
        calls.append((path, payload or {}))
        if path == "session/eden/first-frame":
            return {"image": "data:image/jpeg;base64,QQ==", "scenePrompt": "server scene"}
        return {"sdp": "v=0 answer", "type": "answer"}

    monkeypatch.setattr(credits, "_post", fake_post)
    sig = eden.ManagedSignaling(
        session_id="s1", ice_servers=[{"urls": "stun:x"}], scene_prompt="open scene"
    )
    assert await sig.ice_servers() == [{"urls": "stun:x"}]
    image, scene = await sig.first_frame(
        "data:image/jpeg;base64,FR", "data:image/png;base64,RF", (640, 360)
    )
    assert (image, scene) == ("data:image/jpeg;base64,QQ==", "server scene")
    assert await sig.answer("v=0 offer") == ("v=0 answer", "answer")
    assert calls[0] == (
        "session/eden/first-frame",
        {
            "sessionId": "s1",
            "frame": "data:image/jpeg;base64,FR",
            "reference": "data:image/png;base64,RF",
            "width": 640,
            "height": 360,
        },
    )
    assert calls[1] == ("session/eden/connect", {"sessionId": "s1", "sdp": "v=0 offer"})


async def test_managed_busy_engine_becomes_a_friendly_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def busy(path: str, payload=None, timeout=None):
        raise credits.CreditsError("engine_busy")

    monkeypatch.setattr(credits, "_post", busy)
    sig = eden.ManagedSignaling(session_id="s1", ice_servers=[], scene_prompt="x")
    with pytest.raises(RuntimeError, match="busy"):
        await sig.answer("v=0")


# --- direct signalling (BYOK: the user's own fal key) ----------------------------


async def test_direct_signalling_talks_to_fal_with_the_users_key() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        if req.url.path == "/ice":
            return httpx.Response(
                200, json={"ice_servers": [{"urls": "turn:t", "username": "u", "credential": "c"}]}
            )
        if req.url.path == "/session":
            return httpx.Response(200, json={"sdp": "v=0 a", "type": "answer", "session_id": "w1"})
        return httpx.Response(200, json={"images": [{"url": "data:image/jpeg;base64,RUQ="}]})

    sig = eden.DirectSignaling("fal_sk_test", transport=httpx.MockTransport(handler))
    assert await sig.ice_servers() == [{"urls": "turn:t", "username": "u", "credential": "c"}]
    image, scene = await sig.first_frame(
        "data:image/jpeg;base64,FR", "data:image/png;base64,RF", (640, 360)
    )
    assert image == "data:image/jpeg;base64,RUQ=" and scene == eden.SCENE_PROMPT
    assert await sig.answer("v=0 o") == ("v=0 a", "answer")

    assert all(r.headers["Authorization"] == "Key fal_sk_test" for r in seen)
    edit = json.loads(seen[1].content)
    assert seen[1].url == httpx.URL(f"https://fal.run/{eden.EDIT_ENDPOINT}")
    assert edit["image_urls"] == ["data:image/jpeg;base64,FR", "data:image/png;base64,RF"]
    assert edit["prompt"] == eden.FIRST_FRAME_PROMPT
    assert edit["image_size"] == {"width": 640, "height": 360}
    assert json.loads(seen[2].content) == {"app_id": eden.EDEN_APP, "sdp": "v=0 o", "type": "offer"}


async def test_direct_ice_falls_back_to_stun() -> None:
    sig = eden.DirectSignaling(
        "k", transport=httpx.MockTransport(lambda r: httpx.Response(500, json={}))
    )
    assert await sig.ice_servers() == [{"urls": "stun:stun.l.google.com:19302"}]


# --- the output track survives Eden's 10-minute reconnects ----------------------


class _Src:
    def __init__(self, frames: list[str]) -> None:
        self.frames = list(frames)

    async def recv(self) -> str:
        if not self.frames:
            raise eden._media_stream_error()
        return self.frames.pop(0)


async def test_switchable_track_carries_on_across_a_new_stream() -> None:
    out = eden.SwitchableTrack()
    out.set_source(_Src(["a1", "a2"]))
    assert [await out.recv(), await out.recv()] == ["a1", "a2"]

    # The first stream is exhausted; recv waits instead of ending the display.
    pending = asyncio.ensure_future(out.recv())
    await asyncio.sleep(0.01)
    assert not pending.done()
    out.set_source(_Src(["b1"]))
    assert await asyncio.wait_for(pending, 1) == "b1"

    out.stop()
    with pytest.raises(eden._media_stream_error()):
        await out.recv()


# --- wiring ----------------------------------------------------------------------


def test_registry_knows_eden() -> None:
    assert get_provider("eden").name == "eden"


async def test_byok_without_a_fal_key_is_refused_before_connecting() -> None:
    class Opts:
        fal_api_key = ""
        managed_session_id = ""
        reference = ""

    with pytest.raises(RuntimeError, match="fal API key"):
        await get_provider("eden").connect(
            camera=None,
            opts=Opts(),
            on_remote_stream=lambda t: None,
            notify=lambda m: None,
            quit_event=asyncio.Event(),
        )


async def test_session_open_asks_for_eden_and_reads_its_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from swap_cli.providers import vidu_bridge

    monkeypatch.setattr(vidu_bridge, "find_browser", lambda: "/usr/bin/browser")
    sent: dict = {}

    async def fake_post(path: str, payload=None, timeout=None):
        sent.update({"path": path, **(payload or {})})
        return {
            "sessionId": "s9",
            "engine": "eden",
            "app": "vast/eden-live-14b-video",
            "iceServers": [{"urls": "turn:t"}],
            "scenePrompt": "keep the room",
            "tokensPerSec": 1,
            "balance": 300,
            "maxSeconds": 3600,
            "heartbeatInterval": 10,
        }

    monkeypatch.setattr(credits, "_post", fake_post)
    m = await credits.session_open()
    assert sent == {"path": "session/open", "engines": ["vidu", "eden"], "engine": "eden"}
    assert (m.engine, m.ice_servers, m.scene_prompt) == (
        "eden",
        ({"urls": "turn:t"},),
        "keep the room",
    )
    assert m.tokens_per_sec == 1  # pricing unchanged


async def test_an_old_backend_reply_still_means_fal(monkeypatch: pytest.MonkeyPatch) -> None:
    async def old_post(path: str, payload=None, timeout=None):
        return {"sessionId": "s1", "token": "jwt", "app": "decart/lucy-2-5/realtime"}

    monkeypatch.setattr(credits, "_post", old_post)
    m = await credits.session_open()
    assert m.engine == "fal" and m.token == "jwt"


def test_no_watermark_removal_on_eden() -> None:
    from swap_cli.runtime import RunOptions, _build_watermark_remover

    opts = RunOptions(
        reference="", prompt="", decart_api_key="", provider="eden", remove_watermark=True
    )
    assert _build_watermark_remover(opts) is None


async def test_direct_uses_only_14b_and_reports_busy_when_full() -> None:
    apps: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        apps.append(json.loads(req.content)["app_id"])
        return httpx.Response(504, json={"detail": "Downstream service unavailable"})

    sig = eden.DirectSignaling("k", transport=httpx.MockTransport(handler))
    with pytest.raises(RuntimeError, match="busy"):
        await sig.answer("v=0 o")
    assert apps == [eden.EDEN_APP]  # no other model is ever tried


async def test_direct_reports_busy_on_503() -> None:
    sig = eden.DirectSignaling(
        "k", transport=httpx.MockTransport(lambda r: httpx.Response(503, json={}))
    )
    with pytest.raises(RuntimeError, match="busy"):
        await sig.answer("v=0 o")


# --- lifecycle: nothing paid is left running, identity changes aren't lost --------


@pytest.fixture
def real_media(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test modules collected after this one install bare aiortc/av stand-ins;
    hide them for this test (monkeypatch restores them afterwards) so the real
    media stack is imported."""
    for name, marker in (("aiortc", "RTCPeerConnection"), ("av", "VideoFrame")):
        stub = sys.modules.get(name)
        if stub is not None and not hasattr(stub, marker):
            for mod in [m for m in sys.modules if m == name or m.startswith(name + ".")]:
                monkeypatch.delitem(sys.modules, mod)
    pytest.importorskip("aiortc")


class _Cam:
    """Minimal camera track for negotiation tests (frames are never needed)."""

    kind = "video"

    def __init__(self) -> None:
        from aiortc import VideoStreamTrack

        self._track = VideoStreamTrack()

    async def recv(self):
        return await self._track.recv()


class _Sig:
    def __init__(self, *, answer_exc=None, answer_delay=0.0, first_frame_exc=None) -> None:
        self.answer_exc = answer_exc
        self.answer_delay = answer_delay
        self.first_frame_exc = first_frame_exc
        self.first_frame_calls = 0

    async def ice_servers(self):
        return []

    async def first_frame(self, frame_uri: str, reference_uri: str, size=None):
        self.first_frame_calls += 1
        if self.first_frame_exc:
            raise self.first_frame_exc
        return _jpeg_uri(64, 36, noise=False), "scene"

    async def answer(self, sdp: str):
        await asyncio.sleep(self.answer_delay)
        if self.answer_exc:
            raise self.answer_exc
        return "v=0", "answer"


def _conn(sig: _Sig) -> eden.EdenConnection:
    return eden.EdenConnection(
        camera=_Cam(),
        signaling=sig,
        on_remote_stream=lambda t: None,
        notify=lambda m: None,
        quit_event=asyncio.Event(),
    )


async def test_a_failed_negotiation_closes_the_peer_connection(real_media: None) -> None:
    conn = _conn(_Sig(answer_exc=RuntimeError("engine busy")))
    with pytest.raises(RuntimeError, match="busy"):
        await conn._open_stream(None)
    assert conn._pcs == set()
    assert conn.pc is None


async def test_stopping_mid_negotiation_leaves_nothing_open(real_media: None) -> None:
    conn = _conn(_Sig(answer_delay=5.0))
    opening = asyncio.ensure_future(conn._open_stream(None))
    await asyncio.sleep(0.3)
    assert len(conn._pcs) == 1
    opening.cancel()
    await conn.cleanup()
    with pytest.raises(asyncio.CancelledError):
        await opening
    assert conn._pcs == set()


async def test_a_failed_reference_switch_is_not_committed_and_can_be_retried(
    tmp_path: Path, real_media: None
) -> None:
    ref = tmp_path / "new.png"
    Image.new("RGB", (64, 64), "blue").save(ref)
    sig = _Sig(first_frame_exc=RuntimeError("edit failed"))
    conn = _conn(sig)
    conn.tap.last, conn.tap.last_at = (
        np.full((36, 64, 3), 120, np.uint8),
        __import__("time").monotonic(),
    )

    with pytest.raises(RuntimeError, match="edit failed"):
        await conn.set_identity(str(ref))
    assert conn.reference is None  # not committed

    with pytest.raises(RuntimeError):
        await conn.set_identity(str(ref))  # same reference: retried, not skipped
    assert sig.first_frame_calls == 2


# --- the room must survive the first-frame edit ------------------------------------


def _scene(seed: int, w: int = 640, h: int = 360) -> Image.Image:
    """A textured synthetic 'room' (different seeds = different rooms)."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (h // 20, w // 20, 3), dtype=np.uint8)
    return Image.fromarray(small).resize((w, h), Image.BILINEAR)


def _with_person(room: Image.Image, colour: str) -> Image.Image:
    img = room.copy()
    w, h = img.size
    img.paste(Image.new("RGB", (w // 3, int(h * 0.8)), colour), (w // 3, int(h * 0.2)))
    return img


def test_background_score_is_high_for_the_same_room_and_low_for_another() -> None:
    room = _scene(1)
    same_room_new_person = _with_person(room, "green")
    other_scene = _with_person(_scene(2), "green")
    assert eden.background_similarity(room, same_room_new_person) > eden.BACKGROUND_MATCH_MIN
    assert eden.background_similarity(room, other_scene) < eden.BACKGROUND_MATCH_MIN


def test_background_score_handles_a_plain_wall() -> None:
    wall = Image.new("RGB", (640, 360), (200, 200, 195))
    assert eden.background_similarity(wall, _with_person(wall, "red")) > eden.BACKGROUND_MATCH_MIN
    dark = Image.new("RGB", (640, 360), (30, 30, 35))
    assert eden.background_similarity(wall, dark) < eden.BACKGROUND_MATCH_MIN


class _SceneSig:
    """first_frame returns a queue of images (as data URIs)."""

    def __init__(self, results: list[Image.Image]) -> None:
        self.results = list(results)
        self.calls = 0

    async def ice_servers(self):
        return []

    async def first_frame(self, frame_uri, reference_uri, size=None):
        self.calls += 1
        return eden._jpeg_uri(self.results.pop(0)), "scene"

    async def answer(self, sdp):
        return "v=0", "answer"


def _conn_with_frame(sig, room: Image.Image) -> eden.EdenConnection:
    conn = _cam_conn(sig, _ScriptedCam([np.asarray(room)]))
    conn._exposure_settled = True
    return conn


async def test_an_edit_that_loses_the_room_is_retried(real_media: None) -> None:
    room = _scene(1)
    sig = _SceneSig([_with_person(_scene(9), "red"), _with_person(room, "red")])
    conn = _conn_with_frame(sig, room)
    anchor = await conn._make_anchor("data:image/jpeg;base64,AA")
    assert sig.calls == 2
    assert eden.background_similarity(room, eden._uri_to_image(anchor)) > eden.BACKGROUND_MATCH_MIN


async def test_after_repeated_failures_the_customer_is_told_why(real_media: None) -> None:
    room = _scene(1)
    sig = _SceneSig([_with_person(_scene(s), "red") for s in (7, 8, 9)])
    conn = _conn_with_frame(sig, room)
    with pytest.raises(RuntimeError, match="your room"):
        await conn._make_anchor("data:image/jpeg;base64,AA")
    assert sig.calls == eden.ANCHOR_ATTEMPTS


# --- fal's content checker ---------------------------------------------------------


async def test_managed_content_flag_is_its_own_error(monkeypatch: pytest.MonkeyPatch) -> None:
    async def flagged(path: str, payload=None, timeout=None):
        raise credits.CreditsError("content_flagged")

    monkeypatch.setattr(credits, "_post", flagged)
    sig = eden.ManagedSignaling(session_id="s1", ice_servers=[], scene_prompt="x")
    with pytest.raises(eden.ContentFlaggedError):
        await sig.first_frame("data:image/jpeg;base64,FR", "data:image/png;base64,RF")


async def test_direct_content_flag_is_its_own_error() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        detail = [{"loc": ["body", "prompt"], "msg": "flagged", "type": "content_policy_violation"}]
        return httpx.Response(422, json={"detail": detail})

    sig = eden.DirectSignaling("fal_sk_test", transport=httpx.MockTransport(handler))
    with pytest.raises(eden.ContentFlaggedError):
        await sig.first_frame("data:image/jpeg;base64,FR", "data:image/png;base64,RF")


class _FlaggingSig(_SceneSig):
    """first_frame is refused by the content checker `flags` times, then succeeds."""

    def __init__(self, flags: int, results: list[Image.Image]) -> None:
        super().__init__(results)
        self.flags = flags

    async def first_frame(self, frame_uri, reference_uri, size=None):
        if self.flags > 0:
            self.flags -= 1
            self.calls += 1
            raise eden.ContentFlaggedError("flagged")
        return await super().first_frame(frame_uri, reference_uri, size)


async def test_a_flagged_camera_picture_is_retried_with_a_new_frame(
    real_media: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(eden, "FLAG_RETRY_S", 0.0)
    room = _with_person(_scene(1), "blue")
    cam = _ScriptedCam([np.asarray(room)])
    sig = _FlaggingSig(1, [_with_person(_scene(1), "red")])
    conn = _cam_conn(sig, cam)
    conn._exposure_settled = True
    anchor = await conn._make_anchor("data:image/jpeg;base64,AA")
    assert sig.calls == 2 and cam.reads == 2
    assert eden.background_similarity(room, eden._uri_to_image(anchor)) > eden.BACKGROUND_MATCH_MIN


async def test_repeated_flags_point_at_the_camera_picture_not_the_photo(
    real_media: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(eden, "FLAG_RETRY_S", 0.0)
    sig = _FlaggingSig(eden.ANCHOR_ATTEMPTS, [])
    conn = _conn_with_frame(sig, _scene(1))
    with pytest.raises(RuntimeError, match="safety filter") as err:
        await conn._make_anchor("data:image/jpeg;base64,AA")
    assert "camera" in str(err.value)
    assert sig.calls == eden.ANCHOR_ATTEMPTS


# --- a webcam that has only just opened, and dark rooms ------------------------------


def _darker(img: Image.Image, factor: float) -> Image.Image:
    return Image.fromarray((np.asarray(img, np.float32) * factor).astype(np.uint8))


def test_a_dark_camera_frame_still_matches_its_brighter_edit() -> None:
    # Webcams start under-exposed; the edit comes back properly lit.
    room = _with_person(_scene(1), "blue")
    edit = _with_person(_scene(1), "red")
    assert eden.background_similarity(_darker(room, 0.05), edit) > eden.BACKGROUND_MATCH_MIN


def test_changed_clothes_at_the_frame_edges_are_not_a_new_room() -> None:
    # Close-up laptop shot: the shoulders reach both sides at the bottom.
    def closeup(colour: str) -> Image.Image:
        img = _scene(1)
        w, h = img.size
        img.paste(Image.new("RGB", (w, int(h * 0.3)), colour), (0, int(h * 0.7)))
        return img

    assert (
        eden.background_similarity(closeup("white"), closeup("black")) > eden.BACKGROUND_MATCH_MIN
    )


def test_a_plain_wall_with_different_clothes_is_the_same_room() -> None:
    wall = Image.new("RGB", (640, 360), (200, 200, 195))
    assert (
        eden.background_similarity(_with_person(wall, "white"), _with_person(wall, "black"))
        > eden.BACKGROUND_MATCH_MIN
    )


def test_a_room_turned_into_a_plain_backdrop_is_caught() -> None:
    room = _with_person(_scene(1), "blue")
    backdrop = _with_person(Image.new("RGB", (640, 360), (180, 180, 180)), "red")
    assert eden.background_similarity(room, backdrop) < eden.BACKGROUND_MATCH_MIN
    assert eden.background_similarity(_darker(room, 0.1), backdrop) < eden.BACKGROUND_MATCH_MIN


def _plain_wall_frame(
    hair: int, level: float = 180, vignette: float = 0.1, gain: float = 1.0, seed: int = 0
) -> Image.Image:
    """A webcam frame in front of a plain painted wall: soft lamp gradient, lens
    vignette and sensor noise, with the person's hair reaching into the top of
    the frame — against a plain wall that is the only texture up there."""
    rng = np.random.default_rng(seed)
    h, w = 360, 640
    yy, xx = np.mgrid[0:h, 0:w] / np.array([h, w])[:, None, None]
    falloff = 1 - vignette * ((xx - 0.5) ** 2 + (yy - 0.5) ** 2) * 2
    wall = level * (1 + 0.06 * (xx - 0.5)) * falloff
    img = np.repeat(wall[..., None], 3, 2)
    face = ((xx - 0.5) / 0.09) ** 2 + ((yy - 0.31) / 0.19) ** 2 < 1
    hair_cap = (((xx - 0.5) / 0.1) ** 2 + ((yy - 0.29) / 0.2) ** 2 < 1) & ~(face & (yy > 0.24))
    shirt = (yy > 0.62) & (np.abs(xx - 0.5) < 0.12 + (yy - 0.62) * 0.9)
    img[face], img[hair_cap], img[shirt] = (190, 150, 125), hair, (40, 60, 120)
    img = (img + rng.normal(0, 3, img.shape)) * gain
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def test_a_new_head_of_hair_against_a_plain_wall_is_the_same_room() -> None:
    # Dark hair in front of a light wall; the edit gives the reference's blonde
    # hair and lights the wall a little differently. Same room.
    camera = _plain_wall_frame(hair=30)
    edit = _plain_wall_frame(hair=200, vignette=0.25, gain=1.1, seed=1)
    assert eden.background_similarity(camera, edit) > eden.BACKGROUND_MATCH_MIN


def test_a_dim_plain_wall_with_a_new_head_of_hair_is_the_same_room() -> None:
    camera = _plain_wall_frame(hair=30, level=25)
    edit = _plain_wall_frame(hair=150, level=25, vignette=0.2, gain=1.3, seed=2)
    assert eden.background_similarity(camera, edit) > eden.BACKGROUND_MATCH_MIN


def test_a_plain_wall_that_comes_back_as_a_busy_room_is_caught() -> None:
    camera = _plain_wall_frame(hair=30)
    assert eden.background_similarity(camera, _with_person(_scene(2), "red")) < (
        eden.BACKGROUND_MATCH_MIN
    )


class _ScriptedCam:
    """A camera that plays back a list of frames, repeating the last one."""

    kind = "video"

    def __init__(self, frames: list[np.ndarray]) -> None:
        self.frames = frames
        self.reads = 0

    async def recv(self) -> np.ndarray:
        frame = self.frames[min(self.reads, len(self.frames) - 1)]
        self.reads += 1
        await asyncio.sleep(0)
        return frame


def _cam_conn(sig, cam: _ScriptedCam) -> eden.EdenConnection:
    return eden.EdenConnection(
        camera=cam,
        signaling=sig,
        on_remote_stream=lambda t: None,
        notify=lambda m: None,
        quit_event=asyncio.Event(),
    )


def _level(value: int) -> np.ndarray:
    return np.full((72, 128, 3), value, np.uint8)


async def test_the_first_frame_waits_for_the_camera_exposure_to_settle(
    real_media: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(eden, "EXPOSURE_MIN_S", 0.0)
    warmup = [_level(v) for v in (0, 2, 5, 20, 60, 100)]
    cam = _ScriptedCam([*warmup, _level(120)])
    conn = _cam_conn(_SceneSig([]), cam)
    frame = await conn._current_frame()
    assert eden.frame_brightness(frame) == 120
    assert cam.reads >= len(warmup) + eden.EXPOSURE_WINDOW


async def test_a_camera_that_never_settles_is_used_after_the_time_limit(
    real_media: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(eden, "EXPOSURE_MIN_S", 0.0)
    monkeypatch.setattr(eden, "EXPOSURE_MAX_S", 0.05)
    flicker = [_level(v) for v in (0, 200) * 5000]
    conn = _cam_conn(_SceneSig([]), _ScriptedCam(flicker))
    assert await asyncio.wait_for(conn._current_frame(), timeout=5) is not None


async def test_black_frames_while_the_camera_starts_are_not_used(
    real_media: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A black picture is perfectly steady; it must not count as "settled".
    monkeypatch.setattr(eden, "EXPOSURE_MIN_S", 0.0)
    cam = _ScriptedCam([*[_level(0)] * 20, _level(120)])
    frame = await _cam_conn(_SceneSig([]), cam)._current_frame()
    assert eden.frame_brightness(frame) == 120


async def test_a_black_camera_is_reported_before_any_edit_is_paid_for(
    real_media: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(eden, "BLACK_CAMERA_S", 0.05)
    sig = _SceneSig([])
    conn = _cam_conn(sig, _ScriptedCam([_level(0)]))
    with pytest.raises(RuntimeError, match="black"):
        await asyncio.wait_for(conn._make_anchor("data:image/jpeg;base64,AA"), timeout=5)
    assert sig.calls == 0


async def test_a_camera_gone_black_mid_session_is_reported(
    real_media: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(eden, "BLACK_CAMERA_S", 0.05)
    sig = _SceneSig([])
    conn = _cam_conn(sig, _ScriptedCam([_level(0)]))
    conn._exposure_settled = True
    with pytest.raises(RuntimeError, match="black"):
        await asyncio.wait_for(conn._make_anchor("data:image/jpeg;base64,AA"), timeout=5)
    assert sig.calls == 0


async def test_a_rejected_edit_logs_the_camera_brightness(
    real_media: None, capsys: pytest.CaptureFixture[str]
) -> None:
    room = _scene(1)
    sig = _SceneSig([_with_person(_scene(9), "red"), _with_person(room, "red")])
    await _conn_with_frame(sig, room)._make_anchor("data:image/jpeg;base64,AA")
    assert "camera brightness" in capsys.readouterr().out


async def test_each_retry_takes_a_new_camera_frame(real_media: None) -> None:
    room = _with_person(_scene(1), "blue")
    cam = _ScriptedCam([np.asarray(_scene(5)), np.asarray(room)])  # another view, then the room
    sig = _SceneSig([_with_person(_scene(1), "red")] * 2)
    conn = _cam_conn(sig, cam)
    conn._exposure_settled = True  # a camera that was already running
    anchor = await conn._make_anchor("data:image/jpeg;base64,AA")
    assert sig.calls == 2 and cam.reads == 2
    assert eden.background_similarity(room, eden._uri_to_image(anchor)) > eden.BACKGROUND_MATCH_MIN
