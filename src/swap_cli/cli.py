"""Typer CLI entrypoint for swap-cli."""

from __future__ import annotations

import asyncio
import socket
import sys
from pathlib import Path
from typing import Annotated
from urllib.parse import urlparse

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from . import config, license
from .cli_voice import voice as _voice_command
from .cli_voice import voices_app
from .runtime import DEFAULT_PROMPT, RunOptions, run_session
from .version import __version__

app = typer.Typer(
    name="swap",
    help="Realtime deepfake on your desktop. Bring your own Decart API key.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)
console = Console()
err_console = Console(stderr=True)

# Voice changer: `swap voices list|devices` and `swap voice` (cli_voice.py).
app.add_typer(voices_app, name="voices")
app.command(name="voice")(_voice_command)


@app.command()
def version() -> None:
    """Print the installed version."""
    console.print(f"swap-cli [bold]{__version__}[/bold]")


@app.command()
def gui(
    voice_only: Annotated[
        bool,
        typer.Option(
            "--voice",
            help="Open the voice-only window (voice changer for calls, no video).",
        ),
    ] = False,
    voice_sync: Annotated[
        bool | None,
        typer.Option(
            "--voice-sync/--no-voice-sync",
            help=(
                "Hold the call's video back so lips match the changed voice (on by "
                "default). Saved for next time. No effect in the voice-only window."
            ),
        ),
    ] = None,
    voice_sync_delay: Annotated[
        float | None,
        typer.Option(
            "--voice-sync-delay",
            metavar="SECONDS",
            help=(
                "How late voice and video reach the call in sync mode (2-10 s, "
                "default 5). Raise it if you're told voice is arriving late. Saved."
            ),
        ),
    ] = None,
) -> None:
    """Launch the desktop GUI (recommended for non-developers)."""
    updates: dict[str, object] = {}
    if voice_sync is not None:
        updates["voice_sync"] = voice_sync
    if voice_sync_delay is not None:
        updates["voice_sync_delay"] = config.clamp_sync_delay(voice_sync_delay)
    if updates:
        config.update(**updates)
    try:
        from .gui import launch
    except ImportError as err:
        err_console.print(
            f"[red]GUI dependencies not installed: {err}[/red]\n"
            "Install with [bold]pip install 'swap-cli[gui]'[/bold] or "
            "[bold]pip install customtkinter[/bold]."
        )
        raise typer.Exit(1) from err
    launch(voice_only=voice_only)


@app.command()
def setup(
    license_key: Annotated[
        str | None,
        typer.Option(
            "--license",
            "-l",
            help="Your swap-cli license key (SWAP-CLI-…). Prompted if omitted.",
        ),
    ] = None,
    decart_api_key: Annotated[
        str | None,
        typer.Option(
            "--decart-key",
            "-d",
            help="Optional: Decart API key (dct_…). Normally set in ⚙ Settings.",
        ),
    ] = None,
    fal_api_key: Annotated[
        str | None,
        typer.Option(
            "--fal-key",
            "-f",
            help="Optional: fal API key (fal_sk_…). Normally set in ⚙ Settings.",
        ),
    ] = None,
) -> None:
    """Save your license key to the user config dir.

    Setup only asks for the LICENSE. The realtime backend's API key (Decart or
    fal) is entered in ⚙ Settings — the provider is chosen there too, so setup
    doesn't need to know which one you'll run. The --decart-key/--fal-key flags
    are here for headless/scripted installs.
    """
    if not license_key:
        # NOT hidden on purpose: a hidden prompt silently drops PASTED input on
        # many Windows terminals, so the key saved empty and `doctor` then said
        # "run setup" forever. Visible echo is fine for one-time local setup.
        license_key = typer.prompt("License key (SWAP-CLI-…)")

    license_key = (license_key or "").strip()
    decart_api_key = (decart_api_key or "").strip()
    fal_api_key = (fal_api_key or "").strip()
    # Refuse to "succeed" with an empty key — that was the silent no-op that left
    # doctor reporting nothing set. Fail loudly instead.
    if not license_key:
        err_console.print(
            "[red]A license key is required — nothing was saved.[/red]\n"
            "Re-run [bold]swap setup[/bold], or pass it directly:\n"
            '  swap setup --license "SWAP-CLI-…"'
        )
        raise typer.Exit(2)

    # Only overwrite a provider key when one was actually passed — otherwise a
    # bare `swap setup` (re-entering a license) would wipe keys set in Settings.
    updates: dict[str, object] = {
        "license_key": license_key,
        # Reset the cached validation so the next launch will re-validate.
        "license_cached_at": None,
        "license_cached_valid_until": None,
    }
    if decart_api_key:
        updates["decart_api_key"] = decart_api_key
    if fal_api_key:
        updates["fal_api_key"] = fal_api_key

    config.update(**updates)
    # Ask the server what this licence is NOW so the first `swap gui` draws the
    # right controls (a fresh install caches `byok`, hiding the voucher box).
    # Also registers this device. Best-effort: offline, the app checks on launch.
    try:
        check = asyncio.run(license.validate(force_online=True))
    except Exception:
        check = None
    cfg = config.load()
    path = config.config_path()
    lines = [f"Saved to [bold]{path}[/bold]", f"License: {_redact(cfg.license_key)}"]
    if check is not None and not check.valid:
        lines.append(f"\n[red]Licence check failed:[/red] {license.explain(check.reason)}")
    elif cfg.is_managed:
        lines.append(
            "Billing: [bold]prepaid credit[/bold] — redeem a voucher with "
            "`swap redeem CODE` or in [bold]⚙ Settings[/bold]."
        )
    else:
        if cfg.decart_api_key:
            lines.append(f"Decart key: {_redact(cfg.decart_api_key)}")
        if cfg.fal_api_key:
            lines.append(f"fal key: {_redact(cfg.fal_api_key)}")
        if not cfg.has_provider_key:
            lines.append(
                "\n[yellow]No backend API key yet[/yellow] — add one in "
                "[bold]⚙ Settings[/bold] (`swap gui`) before going live."
            )
        if check is None:
            lines.append(
                "\n[dim]Couldn't reach the licence server — it'll be checked when you launch.[/dim]"
            )
    lines.append("\nRun [bold cyan]swap doctor[/bold cyan] to verify everything works.")
    console.print(
        Panel.fit("\n".join(lines), title="✓ Setup complete", border_style="green")
    )


@app.command()
def redeem(
    code: Annotated[str, typer.Argument(help="Voucher code (SWAP-CR-…)")],
) -> None:
    """Redeem a prepaid voucher — video credit or voice minutes."""
    from . import credits

    async def _run() -> int:
        try:
            result = await credits.redeem(code)
        except credits.CreditsError as err:
            err_console.print(f"[red]{err}[/red]")
            return 1
        body = "\n".join([result.message, "", *result.balance.lines()])
        console.print(Panel.fit(body, title="✓ Voucher redeemed", border_style="green"))
        return 0

    raise typer.Exit(asyncio.run(_run()))


@app.command()
def balance() -> None:
    """Show what's left: video credit and voice minutes."""
    from . import credits

    async def _run() -> int:
        try:
            bal = await credits.balance()
        except credits.CreditsError as err:
            err_console.print(f"[red]Couldn't fetch your balance: {err}[/red]")
            return 1
        console.print("\n".join(bal.lines()))
        return 0

    raise typer.Exit(asyncio.run(_run()))


@app.command(name="config")
def show_config() -> None:
    """Show current config (keys redacted)."""
    cfg = config.load()
    table = Table(title="swap-cli config", show_header=False, box=None)
    table.add_column("key", style="dim")
    table.add_column("value")
    table.add_row("config path", str(config.config_path()))
    table.add_row("license key", _redact(cfg.license_key) or "[red]not set[/red]")
    table.add_row("billing", "prepaid credits" if cfg.is_managed else "own API key")
    if cfg.is_managed:
        # A managed customer holds no provider key and doesn't choose a backend —
        # showing the provider name and empty key rows would both leak the vendor
        # and confuse. Credit is what matters to them, and doctor reports it.
        pass
    else:
        table.add_row("provider", cfg.provider)
        # Either provider key is enough, so a missing one is only dim — not red.
        table.add_row("decart api key", _redact(cfg.decart_api_key) or "[dim]not set[/dim]")
        table.add_row("fal api key", _redact(cfg.fal_api_key) or "[dim]not set[/dim]")
        if not cfg.has_provider_key:
            table.add_row("backend", "[red]✗ no API key — add one in ⚙ Settings[/red]")
        elif not _provider_key_for(cfg):
            # Key on file, but for the OTHER backend — the mismatch that only
            # shows up when you hit Live. Surface it here, same as doctor does.
            table.add_row(
                "backend",
                f"[red]✗ provider is '{cfg.provider}' but its key isn't set[/red]",
            )
    table.add_row("machine id", config.machine_id())
    if cfg.license_cached_valid_until is not None:
        table.add_row(
            "license valid until",
            _format_unix(cfg.license_cached_valid_until),
        )
    console.print(table)


@app.command()
def doctor() -> None:
    """Verify camera, network, license, and Decart auth."""
    asyncio.run(_doctor())


@app.command()
def run(
    reference: Annotated[
        str | None,
        typer.Option(
            "--reference",
            "-r",
            help="Path or URL of the reference identity image.",
        ),
    ] = None,
    prompt: Annotated[
        str,
        typer.Option(
            "--prompt",
            "-p",
            help="Transformation prompt. Defaults to a deepfake template.",
        ),
    ] = DEFAULT_PROMPT,
    model_name: Annotated[
        str,
        typer.Option(
            "--model",
            "-m",
            help="Decart realtime model identifier.",
        ),
    ] = "lucy-2",
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider",
            help=(
                "Realtime backend: 'decart' (default) or 'fal' (the same Lucy "
                "model resold by fal.ai — needs a fal key). Omit to use your "
                "saved preference."
            ),
        ),
    ] = None,
    device: Annotated[
        int,
        typer.Option(
            "--device",
            help="Camera device index (0 = default webcam).",
        ),
    ] = 0,
    record: Annotated[
        Path | None,
        typer.Option(
            "--record",
            help="Save the output stream to MP4 at the given path.",
        ),
    ] = None,
    skip_license: Annotated[
        bool,
        typer.Option(
            "--skip-license",
            help="[dev] skip license validation. Will be removed in 1.0.",
            hidden=True,
        ),
    ] = False,
    vcam: Annotated[
        bool,
        typer.Option(
            "--vcam/--no-vcam",
            help=(
                "Push frames to OBS Virtual Camera so Zoom/Meet/Discord "
                "see swap as a camera device — no OBS app needed. "
                "Requires OBS Studio installed (driver only)."
            ),
        ),
    ] = True,
    remove_watermark: Annotated[
        bool | None,
        typer.Option(
            "--remove-watermark/--no-remove-watermark",
            help=(
                "Remove the Decart 'AI Generated' watermark from each frame "
                "via template-match + inpaint. A default template ships with "
                "the app; capture your own with `swap capture-watermark` or "
                "the W key. Omit to use your saved preference."
            ),
        ),
    ] = None,
    watermark_template: Annotated[
        Path | None,
        typer.Option(
            "--watermark-template",
            help="Path to the watermark template PNG (overrides saved config).",
        ),
    ] = None,
    watermark_removal: Annotated[
        str | None,
        typer.Option(
            "--watermark-removal",
            help=(
                "How to hide the badge: 'reconstruct' (rebuild the background, "
                "invisible) or 'blur' (smear it into a soft patch — always works). "
                "Omit to use your saved preference."
            ),
        ),
    ] = None,
) -> None:
    """Open a realtime Decart session and stream until you press Q."""
    cfg = config.load()
    if not cfg.is_complete:
        err_console.print(
            "[red]Run [bold]swap setup[/bold] first to save your license + Decart key.[/red]"
        )
        raise typer.Exit(2)
    assert cfg.decart_api_key  # narrowed by is_complete

    if not skip_license:
        try:
            status = asyncio.run(license.validate())
        except license.LicenseError as err:
            err_console.print(f"[red]license: {err}[/red]")
            raise typer.Exit(3) from err
        if not status.valid:
            err_console.print(
                f"[red]License check failed: {license.explain(status.reason)}.\n"
                "Buy or renew at https://swap.storelygh.com[/red]"
            )
            raise typer.Exit(3)
        if status.cached:
            console.print(f"[dim]license: {license.explain(status.reason)}[/dim]")

    # Tri-state precedence: an explicit --remove-watermark / --no-remove-
    # watermark wins; when omitted (None) fall back to saved config. This
    # keeps --no-remove-watermark working even when config defaults it on.
    wm_enabled = (
        remove_watermark if remove_watermark is not None else bool(cfg.remove_watermark)
    )
    wm_template = (
        str(watermark_template) if watermark_template else cfg.watermark_template
    )
    wm_removal = watermark_removal if watermark_removal is not None else cfg.watermark_removal

    opts = RunOptions(
        decart_api_key=cfg.decart_api_key,
        reference=reference,
        prompt=prompt,
        model_name=model_name,
        camera_device=device,
        record=record,
        virtual_camera=vcam,
        vcam_backend=cfg.vcam_backend,
        remove_watermark=wm_enabled,
        watermark_template=wm_template,
        watermark_method=cfg.watermark_method,
        watermark_removal=wm_removal,
        watermark_threshold=cfg.watermark_threshold,
        watermark_inpaint_radius=cfg.watermark_inpaint_radius,
        watermark_template_width=cfg.watermark_template_width,
        watermark_signature_fallback=cfg.watermark_signature_fallback,
        provider=(provider or cfg.provider),
        fal_api_key=cfg.fal_api_key or "",
    )

    _wm_status = "[green]on[/green]" if opts.remove_watermark else "[dim]off[/dim]"
    console.print(
        Panel.fit(
            f"model: [bold]{opts.model_name}[/bold]\n"
            f"reference: {opts.reference or '[dim]none[/dim]'}\n"
            f"camera device: {opts.camera_device}\n"
            f"record: {opts.record or '[dim]off[/dim]'}\n"
            f"watermark removal: {_wm_status}\n\n"
            "[dim]Press [bold]Q[/bold] to quit · [bold]W[/bold] to capture the watermark.[/dim]",
            title="▶ swap · live",
            border_style="cyan",
        )
    )

    try:
        asyncio.run(run_session(opts))
    except KeyboardInterrupt:
        console.print("\n[dim]interrupted[/dim]")
    except Exception as err:  # noqa: BLE001
        err_console.print(f"[red]session failed: {err}[/red]")
        raise typer.Exit(1) from err


@app.command(name="capture-watermark")
def capture_watermark(
    snapshot: Annotated[
        Path,
        typer.Argument(
            help="Snapshot PNG/JPG containing the watermark to crop out.",
        ),
    ],
    roi: Annotated[
        str | None,
        typer.Option(
            "--roi",
            help="Crop region as x,y,w,h in pixels. Omit to crop interactively.",
        ),
    ] = None,
) -> None:
    """Crop a watermark template from a snapshot for `--remove-watermark`.

    Take a normal snapshot of a live frame that shows the badge, then run
    this to save the watermark template. Pass --roi x,y,w,h for a headless
    crop, or omit it to drag-select in a window.
    """
    import cv2  # local import: cv2 isn't needed for `swap version` etc.

    from .display import default_watermark_template_path

    if not snapshot.exists():
        err_console.print(f"[red]snapshot not found: {snapshot}[/red]")
        raise typer.Exit(2)
    img = cv2.imread(str(snapshot))
    if img is None:
        err_console.print(f"[red]could not read image: {snapshot}[/red]")
        raise typer.Exit(2)

    if roi:
        try:
            x, y, w, h = (int(v.strip()) for v in roi.split(","))
        except ValueError as err:
            err_console.print("[red]--roi must be 'x,y,w,h' integers[/red]")
            raise typer.Exit(2) from err
    else:
        try:
            x, y, w, h = (int(v) for v in cv2.selectROI("select watermark", img))
            cv2.destroyAllWindows()
        except Exception as err:  # noqa: BLE001 — headless without a display
            err_console.print(
                f"[red]interactive crop unavailable ({err}). Pass --roi x,y,w,h.[/red]"
            )
            raise typer.Exit(2) from err

    if w <= 0 or h <= 0:
        err_console.print("[red]empty selection — nothing saved.[/red]")
        raise typer.Exit(2)

    crop = img[y : y + h, x : x + w]
    dest = default_watermark_template_path()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(dest), crop):
        err_console.print(f"[red]failed to write template → {dest}[/red]")
        raise typer.Exit(1)
    config.update(watermark_template=str(dest))
    console.print(
        Panel.fit(
            f"saved: [bold]{dest}[/bold]\n"
            f"region: {x},{y} {w}×{h}\n\n"
            "[dim]Run [bold]swap run --remove-watermark[/bold] to use it.[/dim]",
            title="✂ watermark template",
            border_style="green",
        )
    )


# ── Helpers ────────────────────────────────────────────────────────────────


def _redact(value: str | None) -> str | None:
    if not value:
        return None
    if len(value) <= 8:
        return "•" * len(value)
    return f"{value[:4]}…{value[-4:]}"


def _format_unix(ts: int) -> str:
    from datetime import datetime, timezone

    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _provider_key_for(cfg: config.Config) -> str | None:
    """The API key the CURRENTLY SELECTED provider needs, or None if unset.

    Having a key for the other backend doesn't help at "Live" — the session uses
    whichever provider is configured — so doctor checks this specifically.
    """
    if (cfg.provider or "decart").strip().lower() in ("fal", "eden"):
        return cfg.fal_api_key
    return cfg.decart_api_key


async def _doctor() -> None:
    cfg = config.load()
    table = Table(title="swap-cli doctor", show_header=False, box=None)
    table.add_column("check", style="dim")
    table.add_column("status")

    # Record each status as we add it. rich's `table.rows` holds Row *metadata*
    # (style/end_section), not cell text — the old `"✗" in str(row)` scrape was
    # therefore always False, so doctor exited 0 even when checks failed.
    statuses: list[str] = []

    def _add(check: str, status: str) -> None:
        statuses.append(status)
        table.add_row(check, status)

    # Config. The license is required; the backend API key is not collected by
    # `swap setup` any more (it's set in ⚙ Settings), and EITHER provider is
    # enough to go live — so a single missing provider key is a warning, and
    # only having none at all is a failure.
    if cfg.license_key:
        _add("license key set", "[green]✓[/green]")
    else:
        _add("license key set", "[red]✗ run `swap setup`[/red]")

    if cfg.is_managed:
        # Managed licences hold no provider key — compute is ours and metered
        # against prepaid credit, so the balance is what actually matters.
        _add("billing", "[green]✓ prepaid credits[/green]")
        try:
            from . import credits

            bal = await credits.balance()
            _add(
                "credit remaining",
                f"[green]✓ {bal.label}[/green]"
                if bal.seconds >= 5
                else f"[yellow]⚠ {bal.label} — redeem a voucher[/yellow]",
            )
            if bal.voice is not None:
                # Voice is optional: an empty wallet is a note, never a failure.
                _add("voice minutes", f"[dim]{bal.voice.summary()}[/dim]")
        except Exception as err:  # diagnostics must never crash
            _add("credit remaining", f"[yellow]⚠ couldn't fetch ({err})[/yellow]")
    else:
        for label, key in (
            ("decart api key set", cfg.decart_api_key),
            ("fal api key set", cfg.fal_api_key),
        ):
            _add(label, "[green]✓[/green]" if key else "[yellow]⚠ not set[/yellow]")
    # Only surfaced when it's a PROBLEM — a healthy setup shows nothing here, so
    # the table stays quiet. Still caught: no key at all, or a key for a provider
    # other than the selected one (which otherwise only fails at "Live", since
    # both key rows above can look fine on their own).
    if cfg.is_managed:
        pass  # nothing to check — no local key is expected
    elif not cfg.has_provider_key:
        _add(
            "backend usable",
            "[red]✗ no API key for either provider — add one in ⚙ Settings[/red]",
        )
    elif not _provider_key_for(cfg):
        _add(
            "backend usable",
            f"[red]✗ provider is '{cfg.provider}' but its key isn't set[/red]",
        )

    # Network — just the license backend. The provider hosts aren't probed: a
    # reachability problem there shows up immediately (and with a better message)
    # when the session connects, so a DNS row per backend was noise.
    backend_host = urlparse(license.BACKEND_URL).hostname or "swap.storelygh.com"
    try:
        await asyncio.to_thread(socket.gethostbyname, backend_host)
        _add(f"dns {backend_host}", "[green]✓[/green]")
    except OSError as err:
        _add(f"dns {backend_host}", f"[red]✗ {err}[/red]")

    # License validation
    if cfg.license_key:
        try:
            status = await license.validate(force_online=True)
            text = license.explain(status.reason)
            if status.valid:
                _add("license validate", f"[green]✓ {text}[/green]")
            else:
                _add("license validate", f"[red]✗ {text}[/red]")
        except license.LicenseError as err:
            _add("license validate", f"[yellow]offline ({err})[/yellow]")

    # Camera (cheap probe)
    _add("camera probe", _camera_probe_label())

    # Native deps
    _add("aiortc import", _import_ok("aiortc"))
    _add("decart import", _import_ok("decart"))
    _add("opencv import", _import_ok("cv2"))
    _add("av import", _import_ok("av"))

    # Virtual camera driver (Sprint 14k) — when present, swap can stream
    # the deepfake straight into Zoom/Meet/Discord without OBS open.
    from . import driver_checks

    vcam_check = driver_checks.check_obs_vcam()
    if vcam_check.ok:
        _add("virtual camera", f"[green]✓ {vcam_check.label}[/green]")
    else:
        _add(
            "virtual camera",
            f"[yellow]⚠ {vcam_check.label} — {vcam_check.hint}[/yellow]",
        )

    # Voice changer — optional, so problems here are warnings, never failures.
    _add("audio (voice)", _audio_label())
    cable_check = driver_checks.check_audio_cable()
    _add(
        "virtual audio cable",
        f"[green]✓ {cable_check.label}[/green]"
        if cable_check.ok
        else f"[yellow]⚠ {cable_check.label} — {cable_check.hint} (voice only)[/yellow]",
    )

    # Watermark removal template (Sprint 15) — show whether a captured
    # template exists and is loadable, so users know if --remove-watermark
    # will actually do anything.
    _add("watermark template", _watermark_template_label())

    # macOS-only: customtkinter needs Tcl/Tk >= 8.6.9. The system Python
    # ships 8.5.9 which fails silently or renders broken windows. Surface
    # this here so users know to switch to python.org Python or
    # `brew install python-tk@3.11`.
    if sys.platform == "darwin":
        _add("tcl/tk version", _tcl_tk_label())

    console.print(table)

    # ✗ = broken (exit 1 so scripts/CI can gate on it). ⚠ = degraded but usable
    # (e.g. only one provider key set) and must NOT fail the run.
    failures = sum(1 for status in statuses if "✗" in status)
    if failures:
        err_console.print(f"[red]{failures} check(s) failed.[/red]")
        sys.exit(1)


def _watermark_template_label() -> str:
    cfg = config.load()
    source = "custom"
    template = cfg.watermark_template
    if not template:
        from .watermark import bundled_template_path

        bundled = bundled_template_path()
        if bundled is None:
            return "[dim]none — run `swap capture-watermark`[/dim]"
        template = str(bundled)
        source = "bundled default"
    path = Path(template)
    if not path.exists():
        return f"[yellow]⚠ missing: {path}[/yellow]"
    try:
        import cv2

        img = cv2.imread(str(path))
        if img is None or img.size == 0:
            return f"[yellow]⚠ unreadable: {path}[/yellow]"
        h, w = img.shape[:2]
        ref = cfg.watermark_template_width or 1280
        return (
            f"[green]✓ {w}×{h} {path.name} ({source})[/green] "
            f"[dim]· multi-scale match (ref {ref}px)[/dim]"
        )
    except Exception:  # noqa: BLE001 — doctor must never crash
        return f"[green]✓ {path.name} ({source})[/green]"


def _camera_probe_label() -> str:
    try:
        import cv2

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            cap.release()
            return "[red]✗ no camera at index 0[/red]"
        ok, _ = cap.read()
        cap.release()
        return "[green]✓[/green]" if ok else "[red]✗ read failed[/red]"
    except Exception as err:  # noqa: BLE001
        return f"[red]✗ {err}[/red]"


def _import_ok(name: str) -> str:
    try:
        __import__(name)
        return "[green]✓[/green]"
    except ImportError as err:
        return f"[red]✗ {err}[/red]"


def _audio_label() -> str:
    """sounddevice + PortAudio, which the voice changer needs. Missing PortAudio
    raises OSError (not ImportError) on Linux, so catch broadly."""
    try:
        import sounddevice  # type: ignore[import-not-found]

        return f"[green]✓ {sounddevice.get_portaudio_version()[1]}[/green]"
    except Exception as err:  # doctor must never crash
        hint = " — sudo apt install libportaudio2" if sys.platform.startswith("linux") else ""
        return f"[yellow]⚠ unavailable ({err}){hint}[/yellow]"


def _tcl_tk_label() -> str:
    """Return a doctor-row label for the Tcl/Tk version on macOS.

    customtkinter requires >= 8.6.9; macOS system Python is stuck on
    Apple's 8.5.9 (which has known Tk bugs). Direct users to
    python.org Python or `brew install python-tk@3.11` when below the
    floor.
    """
    try:
        import tkinter

        ver = tkinter.Tcl().call("info", "patchlevel")
        parts = [int(p) for p in ver.split(".")[:3]]
        while len(parts) < 3:
            parts.append(0)
        if tuple(parts) >= (8, 6, 9):
            return f"[green]✓ {ver}[/green]"
        return (
            f"[red]✗ {ver} — need ≥ 8.6.9; "
            "install python.org Python or `brew install python-tk@3.11`[/red]"
        )
    except Exception as err:  # noqa: BLE001
        return f"[red]✗ {err}[/red]"
