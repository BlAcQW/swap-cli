"""Prepaid credit client — the managed-mode half of swap-cli.

In managed mode the customer never holds a provider API key. They buy prepaid
credit as voucher codes, and the backend mints a short-lived provider token per
session and meters the seconds against their balance.

Everything here talks to `/api/cli/*` on the licence backend, authenticating the
same way `license.validate` does — licence key plus the persisted device id.

Two deliberate properties:

* **We never report elapsed time.** `tick()` sends no duration; the server
  derives it from its own clock. A client running on the customer's machine
  can't be trusted to say how long it streamed, and at our margin an
  under-reporting client would consume all of it.
* **Errors keep the server's machine-readable code** so `license.explain()`
  renders them in the same English the rest of the app uses, rather than
  inventing a second error vocabulary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

from . import config
from .license import BACKEND_URL, explain
from .voice_wallet import VoiceWallet, format_voice_time, parse_wallet, to_seconds

# Short: these calls sit in front of the user pressing Live, and a slow backend
# should surface quickly rather than look like a hang.
TIMEOUT_S = 15.0


class CreditsError(RuntimeError):
    """A managed-mode request failed.

    Carries the server's machine-readable `code` alongside an English message so
    callers can branch on the cause (e.g. `insufficient_credit`) while still
    having something to show the user.
    """

    def __init__(
        self,
        code: str,
        message: str | None = None,
        *,
        status: int | None = None,
        details: Any = None,
    ) -> None:
        super().__init__(message or explain(code))
        self.code = code
        # HTTP status and the envelope's `details` (e.g. `{required, available}`
        # on insufficient_voice_credit). Informational — callers branch on code.
        self.status = status
        self.details = details


@dataclass(frozen=True)
class Balance:
    tokens: int
    tokens_per_sec: float
    seconds: int
    # Voice minutes — a separate wallet. None when the server didn't report one
    # (a backend from before voice minutes existed), so the UI can hide it.
    voice: VoiceWallet | None = None

    @property
    def label(self) -> str:
        """Human-facing remaining time. Customers think in call minutes, never
        tokens, so the token count is never shown on its own."""
        return format_duration(self.seconds)

    @property
    def video_label(self) -> str:
        return f"Video: {self.label} left"

    def lines(self) -> list[str]:
        """Both wallets, one line each, for anywhere the balance is shown."""
        out = [self.video_label]
        if self.voice is not None:
            out.append(self.voice.label())
        return out


@dataclass(frozen=True)
class Redemption:
    """What a voucher did: which wallet it topped up, by how much, and the
    balances afterwards."""

    kind: str  # "swap" (video) or "voice"
    credited_seconds: int | None
    balance: Balance

    @property
    def message(self) -> str:
        """`Added 20 min of voice. Voice: 20 min left · expires 13 Jan`."""
        credited = self.credited_seconds
        if self.kind == "voice":
            added = (
                f"Added {format_voice_time(credited)} of voice."
                if credited
                else "Voice minutes added."
            )
            voice = self.balance.voice
            return f"{added} {voice.label()}" if voice is not None else added
        added = (
            f"Added {format_duration(credited)} of video credit."
            if credited
            else "Credit added."
        )
        return f"{added} {self.balance.video_label}"


@dataclass(frozen=True)
class ManagedSession:
    session_id: str
    token: str
    app: str
    tokens_per_sec: float
    balance: int
    max_seconds: int
    heartbeat_interval: int
    # Which engine the backend gave us. "eden" and "vidu" sessions run through
    # the backend (it holds the only keys those engines accept); an older backend
    # that knows neither replies with a fal token instead, so "fal" is the default.
    engine: str = "fal"
    ice_servers: tuple[dict[str, Any], ...] = ()
    scene_prompt: str = ""


def format_duration(seconds: int) -> str:
    """Seconds → `4m 00s`. Used everywhere credit is displayed."""
    if seconds <= 0:
        return "0s"
    minutes, secs = divmod(int(seconds), 60)
    if minutes <= 0:
        return f"{secs}s"
    return f"{minutes}m {secs:02d}s"


def _auth() -> dict[str, str]:
    cfg = config.load()
    if not cfg.license_key:
        raise CreditsError("no_license_key")
    return {"licenseKey": cfg.license_key, "machineId": config.machine_id()}


async def _post(
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: float | None = None,
    *,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """POST to a CLI endpoint and unwrap the `{success, data}` envelope.

    `timeout` overrides the default for the slow Eden signalling calls, which
    may wait while a runner boots. `client` reuses a caller's connection pool
    (the voice changer keeps one open for the whole session)."""
    body = {**_auth(), **(payload or {})}
    url = f"{BACKEND_URL}/api/cli/{path}"
    try:
        if client is not None:
            response = await client.post(url, json=body, timeout=timeout or TIMEOUT_S)
        else:
            async with httpx.AsyncClient(timeout=timeout or TIMEOUT_S) as own:
                response = await own.post(url, json=body)
    except httpx.RequestError as err:
        raise CreditsError("network", f"Couldn't reach the credit server: {err}") from err
    return unwrap(response.status_code, _json_or_none(response))


def _json_or_none(response: httpx.Response) -> Any:
    try:
        return response.json()
    except Exception:  # HTML error page from a proxy, empty body, …
        return None


def unwrap(status: int, parsed: Any) -> dict[str, Any]:
    """`{success, data}` envelope → data, or CreditsError carrying the server's
    code, HTTP status and details."""
    if not isinstance(parsed, dict):
        raise CreditsError("server_error", f"Unexpected reply (HTTP {status})", status=status)

    if status >= 300 or parsed.get("success") is False:
        code = parsed.get("error") or f"http_{status}"
        raise CreditsError(str(code), status=status, details=parsed.get("details"))

    data = parsed.get("data")
    return data if isinstance(data, dict) else {}


async def post_registered(
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """`_post`, but a device the licence hasn't seen yet gets registered.

    A brand-new device (fresh `swap setup`) isn't registered against the licence
    yet, so the read-only auth rejects it with `machine_not_registered`. Instead
    of making the user run `swap doctor` first, we register the device with a
    validate on that specific error and retry once — so `setup → redeem` just
    works.
    """
    extra = {"client": client} if client is not None else {}
    try:
        return await _post(path, payload, **extra)
    except CreditsError as err:
        if err.code != "machine_not_registered":
            raise
        from . import license  # local import: license imports config, not credits

        try:
            status = await license.validate(force_online=True)
        except license.LicenseError as lic_err:
            raise CreditsError("server_error", str(lic_err)) from lic_err
        if not status.valid:
            raise CreditsError(status.reason) from err
        return await _post(path, payload, **extra)


def _tokens_per_sec(data: dict[str, Any]) -> float:
    try:
        return float(data.get("tokensPerSec", 1) or 1)
    except (TypeError, ValueError):
        return 1.0


async def balance() -> Balance:
    data = await _post("balance")
    return Balance(
        tokens=to_seconds(data.get("tokens", 0)),
        tokens_per_sec=_tokens_per_sec(data),
        seconds=to_seconds(data.get("seconds", 0)),
        voice=parse_wallet(data.get("voice")),
    )


# Which wallets this app understands. The server treats a redeem without this
# list as coming from an old app and refuses voice vouchers with
# `app_update_required`, so the old app never silently swallows voice minutes.
REDEEM_WALLETS = ("swap", "voice")


async def redeem(code: str) -> Redemption:
    """Redeem a voucher (video or voice). Raises CreditsError on failure."""
    payload = {"code": code.strip().upper(), "wallets": list(REDEEM_WALLETS)}
    data = await post_registered("voucher/redeem", payload)
    kind = str(data.get("kind") or "swap").strip().lower()
    per_sec = _tokens_per_sec(data)
    swap_seconds = to_seconds(data.get("seconds", 0))
    # `balance` is the wallet that was credited: swap tokens for a video
    # voucher, voice seconds for a voice voucher.
    tokens = (
        to_seconds(data.get("balance", 0))
        if kind != "voice"
        else round(swap_seconds * per_sec)
    )
    credited = data.get("credited")
    return Redemption(
        kind=kind,
        credited_seconds=to_seconds(credited) if credited is not None else None,
        balance=Balance(
            tokens=tokens,
            tokens_per_sec=per_sec,
            seconds=swap_seconds,
            voice=parse_wallet(data.get("voice")),
        ),
    )


def _supported_engines() -> list[str]:
    """Vidu needs Edge or Chrome for its video room; without one, don't offer it
    (the backend then falls back to Eden)."""
    from .providers.vidu_bridge import find_browser

    return ["vidu", "eden"] if find_browser() else ["eden"]


async def session_open() -> ManagedSession:
    """Reserve a metered session and get the provider token to stream with.

    Nothing is charged here — billing starts on the first tick, which the client
    sends once frames are actually flowing.
    """
    # `engines`: what this app can run, best first; the backend picks per its
    # admin switch. `engine` keeps 0.1.11-era backends (Eden or fal) working.
    data = await _post("session/open", {"engines": _supported_engines(), "engine": "eden"})
    ice = data.get("iceServers")
    return ManagedSession(
        session_id=str(data.get("sessionId", "")),
        token=str(data.get("token", "")),
        app=str(data.get("app", "")),
        tokens_per_sec=float(data.get("tokensPerSec", 1) or 1),
        balance=int(data.get("balance", 0)),
        max_seconds=int(data.get("maxSeconds", 0)),
        heartbeat_interval=int(data.get("heartbeatInterval", 10) or 10),
        engine=str(data.get("engine") or "fal"),
        ice_servers=tuple(s for s in ice if isinstance(s, dict)) if isinstance(ice, list) else (),
        scene_prompt=str(data.get("scenePrompt") or ""),
    )


@dataclass(frozen=True)
class Tick:
    balance: int
    seconds_billed: int
    should_disconnect: bool
    seconds_left: int


async def session_tick(session_id: str) -> Tick:
    """Heartbeat. Sends no duration — see the module docstring."""
    data = await _post("session/tick", {"sessionId": session_id})
    return Tick(
        balance=int(data.get("balance", 0)),
        seconds_billed=int(data.get("secondsBilled", 0)),
        should_disconnect=bool(data.get("shouldDisconnect", False)),
        seconds_left=int(data.get("seconds", 0)),
    )


async def session_close(session_id: str, reason: str = "client_close") -> None:
    """End a session. Best-effort: this runs during teardown, often while
    something else has already gone wrong, and failing to close cleanly must not
    mask the original error. The server closes abandoned sessions on its own
    heartbeat timeout regardless."""
    from contextlib import suppress

    with suppress(Exception):
        await _post("session/close", {"sessionId": session_id, "reason": reason})
