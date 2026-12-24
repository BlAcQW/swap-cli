"""Client for the voice changer endpoints on our server.

Customers never hold a voice-provider key: each phrase goes to
`/api/cli/voice/convert`, the server forwards it to the voice provider with the
chosen voice, charges the licence's voice minutes, and streams the converted
audio back. `/api/cli/voice/list` says which voices the licence may use — its
own custom voices first, then the shared library — and how many voice minutes
are left. `/api/cli/voice/preview` fetches a library voice's free MP3 sample.

Auth and errors are the same as the credit endpoints (credits.py): licence key
+ device id in the body, failures as `{success: false, error: <code>}`, raised
as CreditsError so `license.explain()` renders them in the app's usual English.
"""

from __future__ import annotations

import base64
import enum
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import httpx

from . import credits, license
from .credits import CreditsError
from .license import BACKEND_URL
from .voice_wallet import VoiceWallet, parse_iso, parse_wallet, to_seconds

# A phrase is at most ~15 s of speech; the server waits on the provider before
# the first byte comes back, so reads get far more room than connects.
CONVERT_TIMEOUT = httpx.Timeout(45.0, connect=10.0)
LIST_TIMEOUT = 15.0
MAX_IN_FLIGHT = 2  # convert requests one app may have open at once

DEFAULT_MAX_PHRASE_S = 15.0
DEFAULT_MIN_PHRASE_S = 0.3
DEFAULT_INPUT_RATE = 16_000
DEFAULT_OUTPUT_RATE = 24_000
MIN_RATE, MAX_RATE = 8_000, 48_000  # any sample rate outside this is a bad header
MAX_PREVIEW_BYTES = 2 * 1024 * 1024  # a sample is a few seconds of MP3
PREVIEW_TIMEOUT = httpx.Timeout(20.0, connect=10.0)


@dataclass(frozen=True)
class VoiceOption:
    voice_id: str
    name: str
    # "own" = a custom voice made for this licence; "library" = shared with
    # every customer. An older server sends neither field: everything is own.
    kind: str = "own"
    description: str = ""  # e.g. "American · male · middle-aged · Laid-back, casual"
    preview: bool = False  # a free sample can be played (library voices)

    @property
    def is_library(self) -> bool:
        return self.kind == "library"


@dataclass(frozen=True)
class VoiceCatalog:
    """What `/voice/list` returned: the licence's voices, its voice minutes and
    the phrase limits the server enforces."""

    voices: tuple[VoiceOption, ...]
    wallet: VoiceWallet
    max_phrase_seconds: float = DEFAULT_MAX_PHRASE_S
    min_phrase_seconds: float = DEFAULT_MIN_PHRASE_S
    input_sample_rate: int = DEFAULT_INPUT_RATE
    output_sample_rate: int = DEFAULT_OUTPUT_RATE

    def find(self, name_or_id: str | None) -> VoiceOption | None:
        """By id first, then by name (case-insensitive)."""
        if not name_or_id:
            return None
        for voice in self.voices:
            if voice.voice_id == name_or_id:
                return voice
        needle = name_or_id.strip().lower()
        for voice in self.voices:
            if voice.name.strip().lower() == needle:
                return voice
        return None


def make_client() -> httpx.AsyncClient:
    """One pooled client per voice session: reusing the TLS connection saves a
    handshake on every phrase."""
    pool = MAX_IN_FLIGHT + 1
    return httpx.AsyncClient(
        timeout=CONVERT_TIMEOUT,
        limits=httpx.Limits(max_connections=pool, max_keepalive_connections=pool),
    )


def _number(value: Any, default: float, low: float, high: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return min(max(number, low), high) if number == number else default  # NaN → default


def parse_catalog(data: dict[str, Any]) -> VoiceCatalog:
    voices: list[VoiceOption] = []
    raw_voices = data.get("voices")
    for item in raw_voices if isinstance(raw_voices, list) else []:
        if isinstance(item, dict) and item.get("voiceId"):
            voices.append(_parse_voice(item))
    # Own voices first, then the library — whatever order the server used.
    voices.sort(key=lambda v: v.is_library)
    max_s = _number(data.get("maxPhraseSeconds"), DEFAULT_MAX_PHRASE_S, 1.0, 60.0)
    min_s = _number(data.get("minPhraseSeconds"), DEFAULT_MIN_PHRASE_S, 0.05, max_s / 2)
    return VoiceCatalog(
        voices=tuple(voices),
        wallet=parse_wallet(data.get("voice")) or VoiceWallet(0),
        max_phrase_seconds=max_s,
        min_phrase_seconds=min_s,
        input_sample_rate=int(_number(data.get("inputSampleRate"), DEFAULT_INPUT_RATE,
                                      MIN_RATE, MAX_RATE)),
        output_sample_rate=int(_number(data.get("outputSampleRate"), DEFAULT_OUTPUT_RATE,
                                       MIN_RATE, MAX_RATE)),
    )


def _parse_voice(item: dict[str, Any]) -> VoiceOption:
    voice_id = str(item["voiceId"])
    description = item.get("description")
    return VoiceOption(
        voice_id=voice_id,
        name=str(item.get("name") or voice_id).strip(),
        kind="library" if item.get("kind") == "library" else "own",
        description=description.strip() if isinstance(description, str) else "",
        preview=item.get("preview") is True,
    )


async def list_voices(client: httpx.AsyncClient | None = None) -> VoiceCatalog:
    """The voices assigned to this licence plus its voice minutes."""
    try:
        data = await credits.post_registered("voice/list", client=client)
    except CreditsError as err:
        raise _plain_list_error(err) from err
    return parse_catalog(data)


def _plain_list_error(err: CreditsError) -> CreditsError:
    """A reply that isn't our JSON (an HTML error page, an empty body) says
    nothing useful as "Unexpected reply (HTTP 404)"; name what it means."""
    if err.code != "server_error" or err.status is None:
        return err
    if err.status == 404:  # a server from before the voice changer
        return CreditsError("voice_unsupported", status=404)
    if err.status >= 500:
        return CreditsError("server_error", license.explain("server_error"), status=err.status)
    return err


# ── convert ───────────────────────────────────────────────────────────────


@dataclass
class PhraseStream:
    """An accepted conversion: what the headers said, and the audio body."""

    sample_rate: int
    charged_seconds: int | None
    wallet: VoiceWallet | None
    _response: httpx.Response

    async def chunks(self) -> AsyncIterator[bytes]:
        """Raw s16le mono PCM as it arrives, always whole samples (a network
        chunk can end half-way through one)."""
        carry = b""
        async for chunk in self._response.aiter_bytes():
            if carry:
                chunk = carry + chunk
                carry = b""
            if len(chunk) % 2:
                carry, chunk = chunk[-1:], chunk[:-1]
            if chunk:
                yield chunk


def wallet_from_headers(headers: httpx.Headers) -> VoiceWallet | None:
    left = headers.get("x-voice-seconds-left")
    if left is None or not left.strip():
        return None
    return VoiceWallet(to_seconds(left), parse_iso(headers.get("x-voice-expires-at")))


def _error_from_body(status: int, raw: bytes) -> CreditsError:
    try:
        parsed = json.loads(raw.decode("utf-8")) if raw else None
    except (UnicodeDecodeError, ValueError):
        parsed = None
    if isinstance(parsed, dict):
        code = parsed.get("error") or f"http_{status}"
        return CreditsError(str(code), status=status, details=parsed.get("details"))
    return CreditsError(f"http_{status}", status=status)


@asynccontextmanager
async def convert_phrase(
    client: httpx.AsyncClient,
    voice_id: str,
    pcm: bytes,
    *,
    remove_noise: bool = False,
    default_rate: int = DEFAULT_OUTPUT_RATE,
) -> AsyncIterator[PhraseStream]:
    """Send one phrase (s16le mono at the input rate); yield the streaming reply.

    Use as `async with convert_phrase(...) as stream: async for c in stream.chunks()`
    so playback can start on the first chunk. Any failure — an error reply, a
    dropped connection mid-stream, a timeout — surfaces as CreditsError.
    """
    body = {
        **credits._auth(),
        "voiceId": voice_id,
        "pcm": base64.b64encode(pcm).decode("ascii"),
        "removeNoise": bool(remove_noise),
    }
    url = f"{BACKEND_URL}/api/cli/voice/convert"
    try:
        async with client.stream("POST", url, json=body, timeout=CONVERT_TIMEOUT) as response:
            if response.status_code != 200:
                raise _error_from_body(response.status_code, await response.aread())
            if "json" in response.headers.get("content-type", "").lower():
                # A 200 that isn't audio: an envelope we can't play.
                raw = await response.aread()
                error = _error_from_body(200, raw)
                raise error if error.code != "http_200" else CreditsError("server_error")
            charged = response.headers.get("x-voice-charged-seconds")
            rate = to_seconds(response.headers.get("x-voice-sample-rate"))
            if not MIN_RATE <= rate <= MAX_RATE:  # missing or absurd: the catalog's rate
                rate = default_rate
            yield PhraseStream(
                sample_rate=rate,
                charged_seconds=to_seconds(charged) if charged else None,
                wallet=wallet_from_headers(response.headers),
                _response=response,
            )
    except httpx.TimeoutException as err:
        raise CreditsError("timeout") from err
    except httpx.RequestError as err:
        raise CreditsError("network", f"Couldn't reach the voice server: {err}") from err


# ── preview ───────────────────────────────────────────────────────────────


async def fetch_preview(voice_id: str, client: httpx.AsyncClient | None = None) -> bytes:
    """A library voice's free sample as MP3 bytes. No voice minutes needed.

    Raises CreditsError: the server's code (no_preview, voice_not_assigned, …),
    `preview_too_large` past MAX_PREVIEW_BYTES, `server_error` for a reply
    that isn't audio, `network` / `timeout` for connection trouble.
    """
    body = {**credits._auth(), "voiceId": voice_id}
    url = f"{BACKEND_URL}/api/cli/voice/preview"
    own = client is None
    http = client or httpx.AsyncClient(timeout=PREVIEW_TIMEOUT)
    try:
        async with http.stream("POST", url, json=body, timeout=PREVIEW_TIMEOUT) as response:
            if response.status_code != 200:
                raise _error_from_body(response.status_code, await response.aread())
            ctype = response.headers.get("content-type", "").split(";")[0].strip().lower()
            if not ctype.startswith("audio/"):
                error = _error_from_body(200, await response.aread())
                if error.code == "http_200":
                    error = CreditsError("server_error", "The voice sample isn't audio — try again")
                raise error
            if to_seconds(response.headers.get("content-length")) > MAX_PREVIEW_BYTES:
                raise CreditsError("preview_too_large")
            data = bytearray()
            async for chunk in response.aiter_bytes():
                data += chunk
                if len(data) > MAX_PREVIEW_BYTES:
                    raise CreditsError("preview_too_large")
            return bytes(data)
    except httpx.TimeoutException as err:
        raise CreditsError("timeout", "The voice sample took too long to download") from err
    except httpx.RequestError as err:
        raise CreditsError("network", f"Couldn't reach the voice server: {err}") from err
    finally:
        if own:
            await http.aclose()


# ── what to do about a failure ────────────────────────────────────────────


class Failure(enum.Enum):
    SKIP = "skip"  # transient: drop this phrase, tell the user, keep going
    STOP = "stop"  # the voice can't continue: stop voice (video carries on)
    UNKNOWN = "unknown"  # skip, but give up after a few in a row


_SKIP = frozenset({
    "invalid_input", "rate_limited", "voice_busy", "voice_engine_busy", "network", "timeout",
})
_STOP = frozenset({
    "voice_not_assigned", "no_voices_assigned", "insufficient_voice_credit",
    "voice_credit_expired", "voice_missing", "voice_unavailable", "app_update_required",
    # Licence problems — the same codes credits.py handles.
    "no_license_key", "license_not_found", "license_revoked", "license_expired",
    "invalid_format", "machine_not_registered", "too_many_machines", "machine_limit",
    "expired", "revoked", "not_found",
})


def failure_kind(code: str) -> Failure:
    if code in _SKIP:
        return Failure.SKIP
    if code in _STOP:
        return Failure.STOP
    return Failure.UNKNOWN
