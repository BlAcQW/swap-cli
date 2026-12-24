"""License validation against the swap backend with 24h offline grace."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import httpx

from . import config

# Backend base URL. Defaults to production; override with SWAP_BACKEND_URL so a
# future domain change needs no re-release (e.g. SWAP_BACKEND_URL=https://swap.example.com).
DEFAULT_BACKEND_URL = "https://swap.storelygh.com"
BACKEND_URL = os.environ.get("SWAP_BACKEND_URL", DEFAULT_BACKEND_URL).rstrip("/")
LICENSE_VALIDATE_URL = f"{BACKEND_URL}/api/cli/license/validate"
OFFLINE_GRACE_SECONDS = 24 * 60 * 60


@dataclass(frozen=True)
class LicenseStatus:
    valid: bool
    reason: str
    plan: str | None = None
    expires_at: int | None = None
    cached: bool = False
    # "byok" (user's own API key) or "managed" (prepaid credit we meter).
    # Defaults to byok so an older backend that omits the field can't flip a
    # customer into a mode the client can't serve.
    mode: str = "byok"


class LicenseError(Exception):
    """Surfaced when license validation fails outright (network + no cache)."""


# Plain-English text for each machine reason code. These strings are shown to
# end users (doctor, the GUI status bar, `swap run`), so they say what happened
# AND what to do — a bare "http_403" told the user nothing.
_REASON_TEXT = {
    "ok": "valid",
    "cached": "valid (using cached result)",
    "offline_grace": "valid (cached — license server unreachable)",
    "no_license_key": "no license key saved — run `swap setup`",
    "expired": "expired — renew to keep using swap-cli",
    "revoked": "revoked — contact support",
    "not_found": "not recognised — check the key with `swap setup`",
    "machine_limit": "already in use on another machine",
    # The codes the backend actually returns (services/licenses.ts).
    "license_not_found": "not recognised — check the key with `swap setup`",
    "license_revoked": "revoked — contact support",
    "license_expired": "expired — renew to keep using swap-cli",
    "invalid_format": "doesn't look like a valid key — check it with `swap setup`",
    # Codes from the managed-credits endpoints (/api/cli/*).
    "insufficient_credit": (
        "not enough credit left for a session — redeem a voucher to top up"
    ),
    "machine_not_registered": (
        "this device isn't registered to the licence yet — run `swap doctor` first"
    ),
    "session_already_active": (
        "a session is already running on this licence — stop it before starting another"
    ),
    "voucher_not_found": "that voucher code doesn't exist — check for typos",
    "voucher_used": "that voucher has already been redeemed",
    "voucher_void": "that voucher was cancelled — contact support",
    "voucher_expired": "that voucher has expired",
    "rate_limited": "too many attempts — wait a minute and try again",
    "server_error": "the server hit an unexpected error — try again shortly",
    "too_many_machines": (
        "already activated on the maximum number of machines for this licence. "
        "Remove an old machine (or ask support to), then try again"
    ),
    "app_update_required": (
        "this voucher needs a newer swap-cli — update the app "
        "(download the latest .exe, or `pip install -U swap-cli`), then redeem again"
    ),
    # Voice changer (/api/cli/voice/*). The video session is never affected.
    "invalid_input": "that bit of speech couldn't be converted, so it was skipped",
    "voice_not_assigned": (
        "that voice is no longer on your licence — pick another voice from the list"
    ),
    "voice_unsupported": (
        "this server doesn't have the voice changer yet — ask support, or update the app"
    ),
    "no_voices_assigned": (
        "no voice has been set up for your licence yet — contact support to get one"
    ),
    "insufficient_voice_credit": (
        "your voice minutes have run out — redeem a voice voucher to top up"
    ),
    "voice_credit_expired": (
        "your voice minutes have expired — redeem a voice voucher to top up"
    ),
    "voice_busy": (
        "voice is already busy on this licence (another device?) — that phrase was skipped"
    ),
    "voice_engine_busy": "the voice service is busy right now — that phrase was skipped",
    "voice_missing": "your voice was removed — contact support to set it up again",
    "voice_unavailable": (
        "the voice service is unavailable right now — try again later, "
        "or contact support if it keeps happening"
    ),
    "no_preview": "this voice has no sample to play",
    "preview_too_large": "the voice sample is too large to play",
    "network": "couldn't reach the server — check your internet connection",
    "timeout": "the server took too long to answer — that phrase was skipped",
}

_HTTP_TEXT = {
    401: "the license server didn't accept the key — check it with `swap setup`",
    403: (
        "the license server refused the key — it may be invalid, expired, or "
        "already in use on another machine. Check it with `swap setup`, or "
        "contact support if it should be active"
    ),
    404: "the license service wasn't found — update swap-cli (`pip install -U swap-cli`)",
    429: "too many checks in a row — wait a minute and try again",
}


def _reason_from_body(response: httpx.Response) -> str | None:
    """Pull the machine-readable cause out of a failed response, or None.

    The backend's failure envelope is `{"success": false, "error": "<code>",
    "details": {"reason": "<code>"}}`. Never raises — a proxy or CDN can return
    HTML here, and a broken error path must not mask the original failure.
    """
    try:
        body = response.json()
    except Exception:  # non-JSON body is expected here, not exceptional
        return None
    if not isinstance(body, dict):
        return None
    details = body.get("details")
    if isinstance(details, dict) and isinstance(details.get("reason"), str):
        return details["reason"]
    for key in ("error", "reason", "message"):
        value = body.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def explain(reason: str) -> str:
    """Machine reason code → something a user can act on.

    Unknown codes fall through unchanged: the backend may send its own message
    text, which is already more useful than anything we'd substitute.
    """
    if reason in _REASON_TEXT:
        return _REASON_TEXT[reason]
    if reason.startswith("http_"):
        try:
            code = int(reason[len("http_") :])
        except ValueError:
            return reason
        if code in _HTTP_TEXT:
            return _HTTP_TEXT[code]
        if 500 <= code <= 599:
            return f"the license server had an error ({code}) — try again shortly"
        return f"the license server rejected the check ({code})"
    return reason


async def validate(*, force_online: bool = False) -> LicenseStatus:
    """Validate the user's license. Uses cached result within OFFLINE_GRACE_SECONDS."""
    cfg = config.load()
    if not cfg.license_key:
        return LicenseStatus(valid=False, reason="no_license_key")

    now = int(time.time())

    if (
        not force_online
        and cfg.license_cached_at is not None
        and cfg.license_cached_valid_until is not None
        and cfg.license_cached_valid_until > now
        and (now - cfg.license_cached_at) < OFFLINE_GRACE_SECONDS
    ):
        return LicenseStatus(
            valid=True,
            reason="cached",
            cached=True,
            expires_at=cfg.license_cached_valid_until,
            mode=cfg.license_mode,
        )

    payload = {
        "licenseKey": cfg.license_key,
        "machineId": config.machine_id(),
    }

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.post(LICENSE_VALIDATE_URL, json=payload)
    except httpx.RequestError as err:
        # Network down — fall back to the last cached result if it's still
        # within grace AND the license itself hasn't expired. The expiry check
        # matters: without it, offline grace would extend a lapsed license by up
        # to OFFLINE_GRACE_SECONDS (the cached path above already checks it).
        if (
            cfg.license_cached_at is not None
            and cfg.license_cached_valid_until is not None
            and cfg.license_cached_valid_until > now
            and (now - cfg.license_cached_at) < OFFLINE_GRACE_SECONDS
        ):
            return LicenseStatus(
                valid=True,
                reason="offline_grace",
                cached=True,
                expires_at=cfg.license_cached_valid_until,
                mode=cfg.license_mode,
            )
        raise LicenseError(f"License server unreachable: {err}") from err

    if response.status_code != 200:
        # The backend puts the real cause in the body — `fail(403, reason, {reason})`
        # — so a bare "http_403" told the user nothing while the answer was sitting
        # in the response we discarded. Prefer the server's code, fall back to the
        # status so an HTML error page or empty body still says something.
        return LicenseStatus(
            valid=False,
            reason=_reason_from_body(response) or f"http_{response.status_code}",
        )

    body = response.json()
    if not body.get("success"):
        return LicenseStatus(
            valid=False,
            reason=body.get("error", "unknown"),
        )

    data = body.get("data", {})
    expires_at = int(data.get("expiresAt", now + 7 * 24 * 3600))
    plan = data.get("plan")
    mode = data.get("mode") or "byok"

    config.update(
        license_cached_at=now,
        license_cached_valid_until=expires_at,
        # Cached so the GUI can render the right controls on next launch
        # before the first network round-trip completes.
        license_mode=mode,
    )

    return LicenseStatus(
        valid=True, reason="ok", plan=plan, expires_at=expires_at, mode=mode
    )
