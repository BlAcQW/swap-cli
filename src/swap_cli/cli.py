"""Typer CLI entrypoint for swap-cli."""

from __future__ import annotations

import asyncio
import shutil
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

# Voice cloning subcommand group.
voices_app = typer.Typer(
    name="voices",
    help="Manage voice cloning library and dependencies (optional feature).",
    no_args_is_help=True,
)
app.add_typer(voices_app, name="voices")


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
            help="Open a stripped voice-only window (no face/camera/Decart).",
        ),
    ] = False,
) -> None:
    """Launch the desktop GUI (recommended for non-developers)."""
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
    """Redeem a prepaid credit voucher."""
    from . import credits

    async def _run() -> int:
        try:
            balance = await credits.redeem(code)
        except credits.CreditsError as err:
            err_console.print(f"[red]{err}[/red]")
            return 1
        console.print(
            Panel.fit(
                f"Credit added.\n\nBalance: [bold]{balance.label}[/bold]",
                title="✓ Voucher redeemed",
                border_style="green",
            )
        )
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


@app.command()
def voice(
    voice: Annotated[
        str,
        typer.Option(
            "--voice",
            "-v",
            help="Voice id or name (e.g. 'aria' or your custom voice).",
        ),
    ],
    mic: Annotated[
        int | None,
        typer.Option(
            "--mic",
            help="Microphone device index. Default: system default mic.",
        ),
    ] = None,
    output: Annotated[
        int | None,
        typer.Option(
            "--output",
            "-o",
            help="Output device index. Default: auto-detected virtual cable.",
        ),
    ] = None,
) -> None:
    """Run voice cloning standalone for live calls. Press Ctrl+C to stop.

    Voice runs entirely on your local GPU — no Decart connection, no
    tokens spent. Open Zoom/Meet/Discord with the virtual cable as your
    microphone (e.g. 'CABLE Output' / 'BlackHole 2ch') and speak — the
    other side hears the cloned voice.
    """
    _run_voice_session(voice_name=voice, mic=mic, output=output, seconds=0)


def _run_voice_session(
    *,
    voice_name: str,
    mic: int | None,
    output: int | None,
    seconds: int,
) -> None:
    """Shared body for `swap voice` (forever) and `swap voices test` (timed)."""
    import asyncio

    from . import voice_ops, voice_router
    from .voice_track import VoiceTrack, VoiceTrackOptions

    target = voice_ops.find_voice_by_name_or_id(voice_name)
    if target is None:
        err_console.print(
            f"[red]Voice '{voice_name}' not found.[/red] "
            "Run [bold]swap voices list[/bold] to see available voices."
        )
        raise typer.Exit(1)

    # Sprint 14d: gate on engine readiness before spinning up audio
    # devices. Otherwise the user gets an opaque RuntimeError mid-init.
    from . import voice_engines

    cfg_engine = config.load().voice_engine
    engine = voice_engines.get_engine(cfg_engine)
    if not engine.is_available():
        err_console.print(
            f"[red]Voice engine '{cfg_engine}' isn't installed.[/red] "
            "Run [bold]swap voices install[/bold]."
        )
        raise typer.Exit(1)
    if not engine.is_ready():
        err_console.print(
            "[red]No RVC .pth voices registered.[/red] "
            "Add one with [bold]swap voices add-rvc /path/to/model.pth --name X[/bold].\n"
            "Get models from [link]https://huggingface.co/lj1995/VoiceConversionWebUI[/link] "
            "or [link]https://weights.gg[/link], or train your own with Applio."
        )
        raise typer.Exit(1)

    mic_idx, out_idx = voice_ops.resolve_voice_devices(mic, output)
    cable_hint = voice_router.virtual_cable_hint()

    if out_idx is None:
        err_console.print(
            f"[yellow]No virtual audio cable detected.[/yellow] Install "
            f"[bold]{cable_hint.name}[/bold] so apps like Zoom/Meet can hear "
            f"the cloned voice. Continuing — converted audio will be silent."
        )

    duration = "until Ctrl+C" if seconds <= 0 else f"{seconds}s"
    console.print(
        Panel.fit(
            f"voice: [bold]{target.name}[/bold] ({target.source})\n"
            f"mic device: {mic_idx}\n"
            f"output device: {out_idx if out_idx is not None else '[dim]none — silent[/dim]'}\n"
            f"duration: {duration}\n\n"
            "[dim]Local GPU only. No Decart. Zero tokens spent.[/dim]",
            title="▶ swap voice",
            border_style="cyan",
        )
    )

    cfg = config.load()

    async def _run() -> None:
        track = VoiceTrack(
            VoiceTrackOptions(
                voice=target,
                microphone_device=mic_idx,
                output_device=out_idx,
                engine_name=cfg.voice_engine,
                fast=cfg.voice_fast,
            )
        )
        track.start(on_status=lambda s: console.print(f"[dim]{s}[/dim]"))
        try:
            if seconds > 0:
                await asyncio.sleep(seconds)
            else:
                while True:
                    await asyncio.sleep(60)
        finally:
            await track.stop()

    try:
        asyncio.run(_run())
        console.print("[green]✓ done.[/green]")
    except KeyboardInterrupt:
        console.print("\n[dim]interrupted.[/dim]")
    except Exception as err:  # noqa: BLE001
        err_console.print(f"[red]voice session failed: {err}[/red]")
        raise typer.Exit(1) from err


# ── voices ─────────────────────────────────────────────────────────────────


@voices_app.command("install")
def voices_install(
    starter: Annotated[
        str | None,
        typer.Option(
            "--starter",
            help="Auto-download a specific catalog voice after install (e.g. soft-asmr).",
        ),
    ] = None,
    no_starter: Annotated[
        bool,
        typer.Option(
            "--no-starter",
            help="Skip the post-install starter-voice prompt entirely.",
        ),
    ] = False,
) -> None:
    """Install voice deps for the RVC streaming engine.

    Sprint 14e: Pulls CUDA-matched PyTorch first (Win/Linux NVIDIA),
    then RVC's runtime deps + rvc-python + fairseq. ~3–5 GB total.

    Sprint 14g: After deps install, optionally download a starter voice
    so users can run `swap gui --voice` immediately. Interactive by
    default; use --starter <slug> for CI or --no-starter to skip.
    """
    from . import rvc_catalog, voice_engines, voice_ops, voice_prereq

    pre = voice_prereq.check_all()
    if not pre.gpu.ok:
        err_console.print(
            f"[red]✗ {pre.gpu.label}.[/red] {pre.gpu.hint or ''}\n"
            "[red]Voice features require a supported GPU.[/red]"
        )
        raise typer.Exit(2)

    # Surface ffmpeg + Build Tools issues BEFORE the long pip install.
    if not pre.ffmpeg.ok:
        err_console.print(
            f"[red]✗ {pre.ffmpeg.label}.[/red] {pre.ffmpeg.hint}"
        )
        raise typer.Exit(2)
    if not pre.build_tools.ok:
        err_console.print(
            f"[red]✗ {pre.build_tools.label}.[/red] {pre.build_tools.hint}"
        )
        raise typer.Exit(2)

    if pre.deps_installed.ok:
        console.print("[green]✓ voice deps already installed.[/green]")
    else:
        console.print(
            "Installing RVC voice stack — CUDA torch, runtime deps, rvc-python, fairseq …"
        )
        if not voice_ops.install_voice_deps():
            err_console.print("[red]pip install failed.[/red]")
            raise typer.Exit(1)
        console.print("[green]✓ voice deps installed.[/green]")

    # Sprint 14g: voice deps are in place; offer a starter voice so the
    # user has something to immediately try.
    rvc_engine = voice_engines.get_engine("rvc")
    if rvc_engine.is_ready():
        # User already has at least one rvc-* voice — nothing to do.
        return

    if no_starter:
        console.print(
            "\n[dim]No voice registered yet. Browse with `swap voices catalog` "
            "or run `swap voices download <slug>`.[/dim]"
        )
        return

    if starter is not None:
        entry = rvc_catalog.find(starter)
        if entry is None:
            err_console.print(
                f"[red]Unknown catalog slug '{starter}'.[/red] "
                "Run [bold]swap voices catalog[/bold] to see options."
            )
            raise typer.Exit(1)
        _download_catalog_entry(entry)
        return

    # Interactive prompt — only when stdin is a TTY. Piped input skips.
    if not sys.stdin.isatty():
        console.print(
            "\n[dim]No voice registered yet. Run `swap voices catalog` to "
            "browse, or `swap voices install --starter <slug>` for a non-"
            "interactive setup.[/dim]"
        )
        return

    starter_entry = rvc_catalog.starter()
    prompt_msg = (
        f"\n[bold]Download a starter voice?[/bold] "
        f"({starter_entry.name}, ~{starter_entry.total_size_mb} MB) [Y/n] "
    )
    answer = typer.prompt(prompt_msg, default="Y", show_default=False).strip().lower()
    if answer in ("", "y", "yes"):
        _download_catalog_entry(starter_entry)
    else:
        console.print(
            "[dim]Skipped. Browse with `swap voices catalog` whenever you're ready.[/dim]"
        )


def _download_catalog_entry(entry) -> None:  # type: ignore[no-untyped-def]
    """Shared helper for the install starter + standalone download command."""
    from rich.progress import (
        BarColumn,
        DownloadColumn,
        Progress,
        TextColumn,
        TimeRemainingColumn,
        TransferSpeedColumn,
    )

    from . import voice_ops

    progress = Progress(
        TextColumn("[bold blue]{task.fields[fname]}[/bold blue]"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        console=console,
    )
    task_id: dict[str, int] = {}

    def on_progress(fname: str, done: int, total: int) -> None:
        if fname not in task_id:
            task_id[fname] = progress.add_task("download", total=total or None, fname=fname)
        progress.update(task_id[fname], completed=done)

    with progress:
        try:
            voice = voice_ops.download_catalog_voice(entry, on_progress=on_progress)
        except RuntimeError as err:
            err_console.print(f"[red]{err}[/red]")
            raise typer.Exit(1) from err
        except Exception as err:  # noqa: BLE001 — httpx/network failures
            err_console.print(f"[red]download failed: {err}[/red]")
            raise typer.Exit(1) from err

    console.print(
        f"[green]✓ Voice ready:[/green] [bold]{voice.name}[/bold] (id: {voice.id})\n"
        "[dim]Try it with `swap gui --voice`.[/dim]"
    )


@voices_app.command("devices")
def voices_devices() -> None:
    """List audio devices with hints — pick mic + output by index."""
    from . import voice_router

    inputs, outputs = voice_router.list_audio_devices()

    table = Table(title="Audio inputs (microphones)", show_header=True, box=None)
    table.add_column("idx", style="dim", justify="right")
    table.add_column("name")
    table.add_column("rate", justify="right")
    table.add_column("ch", justify="right")
    table.add_column("hint")
    for dev in inputs:
        idx = dev.get("index")
        name = str(dev.get("name", "?"))
        rate = int(dev.get("default_samplerate", 0))
        ch = int(dev.get("max_input_channels", 0))
        if voice_router.is_shim_input_device(name):
            hint = "[red]✗ skip — Windows shim, returns silence[/red]"
        else:
            hint = "[green]✓ real mic[/green]"
        table.add_row(str(idx), name, f"{rate}Hz", str(ch), hint)
    console.print(table)

    table = Table(title="Audio outputs", show_header=True, box=None)
    table.add_column("idx", style="dim", justify="right")
    table.add_column("name")
    table.add_column("rate", justify="right")
    table.add_column("ch", justify="right")
    table.add_column("hint")
    cable = voice_router.detect_virtual_cable_in_devices(outputs)
    cable_idx = cable.get("index") if cable else None
    for dev in outputs:
        idx = dev.get("index")
        name = str(dev.get("name", "?"))
        rate = int(dev.get("default_samplerate", 0))
        ch = int(dev.get("max_output_channels", 0))
        if idx == cable_idx:
            hint = "[bold yellow]★ virtual cable — pick this for swap output[/bold yellow]"
        else:
            hint = "[dim]speakers / headphones[/dim]"
        table.add_row(str(idx), name, f"{rate}Hz", str(ch), hint)
    console.print(table)


@voices_app.command("fast")
def voices_fast(
    state: Annotated[
        str | None,
        typer.Argument(
            help="'on' or 'off'. Omit to print current setting.",
        ),
    ] = None,
) -> None:
    """Toggle Fast mode for voice streaming.

    Fast mode skips RVC's Faiss retrieval (sets index_rate=0). On voices
    with large .index files (e.g. calm-man's 607 MB), this is the
    difference between real-time and falling behind. Quality loss is
    real but acceptable for "make it work" — try Fast first, then turn
    it off if your hardware can keep up.
    """
    from . import config as _config

    cfg = _config.load()
    if state is None:
        cur = "on" if cfg.voice_fast else "off"
        console.print(f"voice fast mode: [bold]{cur}[/bold]")
        return

    norm = state.strip().lower()
    if norm in ("on", "true", "1", "yes", "y"):
        _config.update(voice_fast=True)
        console.print(
            "[green]✓ Fast mode ON[/green] — index_rate=0, "
            "Faiss retrieval skipped."
        )
    elif norm in ("off", "false", "0", "no", "n"):
        _config.update(voice_fast=False)
        console.print(
            "[green]✓ Fast mode OFF[/green] — index_rate at default, full quality."
        )
    else:
        err_console.print(
            f"[red]Unknown state '{state}'.[/red] Use 'on' or 'off'."
        )
        raise typer.Exit(1)


@voices_app.command("repair")
def voices_repair() -> None:
    """Migrate existing voice installs to the working fairseq fork.

    Four fixes (idempotent — safe to re-run):
      1. Replace CPU-only torch with CUDA-matched wheels on NVIDIA boxes.
         Without this, rvc-python falls back to CPU on a 4070+ and
         streaming is too slow.
      2. Reinstall fairseq from One-sixth/fairseq — RVC-friendly fork
         with dataclass + omegaconf fixes baked in. Replaces the broken
         facebookresearch fairseq main that pre-14g.4 installs picked up.
      3. Pip-install fairseq's runtime deps (hydra-core, bitarray, regex,
         sacrebleu, scikit-learn, etc.) that --no-deps fairseq doesn't
         pull. Pre-14g.3 installs missed these.
      4. Patch fairseq's mutable dataclass defaults if any are still
         present (no-op on the One-sixth fork; safety belt for users who
         installed manually).

    Run this if voice sessions fail with anything resembling:
        rvc_python.configs.config | No supported Nvidia GPU found
        ModuleNotFoundError: No module named 'hydra'
        ValueError: mutable default ... for field common is not allowed
        Object of unsupported type: '_MISSING_TYPE'
    """
    from . import voice_ops

    console.print("[bold]Step 1/4[/bold]: replacing CPU torch with CUDA wheels …")
    if not voice_ops.reinstall_cuda_torch():
        err_console.print(
            "[red]CUDA torch install failed — see error above.[/red] "
            "If you don't have an NVIDIA GPU this step is skipped."
        )
        raise typer.Exit(1)
    if voice_ops.is_cuda_torch_available():
        console.print("[green]✓ CUDA torch installed.[/green]")
    else:
        # Skipped (no nvidia-smi) or genuinely unavailable; not an error.
        console.print("[dim]No CUDA platform detected — skipped.[/dim]")

    console.print("[bold]Step 2/4[/bold]: reinstalling fairseq from One-sixth fork …")
    if not voice_ops.reinstall_fairseq_from_fork():
        err_console.print(
            "[red]fairseq reinstall failed — see error above.[/red]"
        )
        raise typer.Exit(1)
    console.print("[green]✓ fairseq from One-sixth/fairseq installed.[/green]")

    console.print("[bold]Step 3/4[/bold]: installing fairseq runtime deps …")
    if not voice_ops.install_fairseq_runtime_deps():
        err_console.print(
            "[red]pip install failed — see error above.[/red] "
            "If you haven't run [bold]swap voices install[/bold] yet, do that first."
        )
        raise typer.Exit(1)
    console.print("[green]✓ fairseq runtime deps in place.[/green]")

    console.print("[bold]Step 4/4[/bold]: patching fairseq dataclass defaults …")
    if not voice_ops.patch_fairseq_dataclass_defaults():
        err_console.print(
            "[red]Patch failed — see error above.[/red] "
            "If fairseq isn't installed yet, run [bold]swap voices install[/bold] first."
        )
        raise typer.Exit(1)
    console.print(
        "[green]✓ fairseq dataclass patch applied (or already in place).[/green]\n"
        "[dim]Retry `swap gui --voice` or `swap voice -v <name>`.[/dim]"
    )


@voices_app.command("list")
def voices_list() -> None:
    """List the user-added RVC voices."""
    from . import voice_ops

    _, user = voice_ops.list_all()

    table = Table(title="Your voices (RVC)", show_header=True, box=None)
    table.add_column("id", style="dim")
    table.add_column("name")
    table.add_column("description")
    if not user:
        table.add_row(
            "(empty)", "—",
            "Download an RVC .pth (weights.gg or HF lj1995/VoiceConversionWebUI), "
            "then `swap voices add-rvc /path/to/model.pth --name \"Name\"`.",
        )
    for v in user:
        table.add_row(v.id, v.name, v.description)
    console.print(table)


@voices_app.command("add")
def voices_add(
    path: Annotated[Path, typer.Argument(help="Path to an RVC .pth model.")],
    name: Annotated[
        str | None,
        typer.Option("--name", "-n", help="Display name. Defaults to file stem."),
    ] = None,
) -> None:
    """Deprecated alias of `swap voices add-rvc`.

    Sprint 14e removed OpenVoice; the WAV-to-embedding flow no longer
    exists. To clone your own voice, train an RVC model with Applio
    (https://github.com/IAHispano/Applio) and register the resulting
    .pth + .index here.
    """
    err_console.print(
        "[yellow]`swap voices add` (OpenVoice WAV→embedding) was removed in 14e.[/yellow]\n"
        "Use [bold]swap voices add-rvc /path/to/model.pth --name X[/bold] for an "
        "RVC .pth, or train your own with Applio.\n"
        "Forwarding to add-rvc with the supplied path …"
    )
    from . import voice_ops

    try:
        voice = voice_ops.add_rvc_voice(path, name)
    except FileNotFoundError as err:
        err_console.print(f"[red]{err}[/red]")
        raise typer.Exit(1) from err
    except (ValueError, RuntimeError) as err:
        err_console.print(f"[red]{err}[/red]")
        raise typer.Exit(2) from err

    console.print(
        f"[green]✓ Added[/green] [bold]{voice.name}[/bold] (id: {voice.id})"
    )


@voices_app.command("remove")
def voices_remove(
    name: Annotated[str, typer.Argument(help="Voice name or id to remove.")],
) -> None:
    """Remove a custom voice from your library."""
    from . import voice_ops

    if voice_ops.remove_user_voice(name):
        console.print(f"[green]✓ Removed[/green] {name}.")
    else:
        err_console.print(
            f"[red]No user voice named/id matching '{name}'.[/red]"
        )
        raise typer.Exit(1)


@voices_app.command("add-rvc")
def voices_add_rvc(
    pth: Annotated[Path, typer.Argument(help="Path to the RVC .pth model file.")],
    name: Annotated[
        str | None,
        typer.Option("--name", "-n", help="Display name. Defaults to file stem."),
    ] = None,
    index: Annotated[
        Path | None,
        typer.Option(
            "--index",
            "-i",
            help="Optional .index file (Faiss retrieval index — improves quality).",
        ),
    ] = None,
) -> None:
    """Register an RVC voice model. The .pth file is copied into swap-cli's
    model directory; an optional .index file can be provided alongside.

    After registering, switch to the RVC engine with `swap voices engine rvc`
    and the voice appears in the GUI dropdown / `swap voice -v` list.
    """
    from . import voice_ops

    try:
        voice = voice_ops.add_rvc_voice(pth, name=name, index_path=index)
    except (FileNotFoundError, ValueError) as err:
        err_console.print(f"[red]{err}[/red]")
        raise typer.Exit(1) from err

    console.print(
        f"[green]✓ Registered RVC voice[/green] [bold]{voice.name}[/bold] "
        f"(id: {voice.id})"
    )
    console.print(
        "[dim]Switch to RVC engine: [bold]swap voices engine rvc[/bold]\n"
        "Then pick the voice in the GUI dropdown or `swap voice -v "
        f"{voice.id}`.[/dim]"
    )


@voices_app.command("remove-rvc")
def voices_remove_rvc(
    name: Annotated[str, typer.Argument(help="RVC voice name or id.")],
) -> None:
    """Remove an RVC voice and its model files."""
    from . import voice_ops

    if voice_ops.remove_rvc_voice(name):
        console.print(f"[green]✓ Removed RVC voice[/green] {name}.")
    else:
        err_console.print(f"[red]No RVC voice matching '{name}'.[/red]")
        raise typer.Exit(1)


@voices_app.command("catalog")
def voices_catalog() -> None:
    """List curated RVC voices available via `swap voices download`.

    These are mirrored to our GitHub Releases — stable URLs, license-
    vetted personas (no real people, no copyrighted IP).
    """
    from . import rvc_catalog

    table = Table(title="Curated voice catalog", show_header=True, box=None)
    table.add_column("slug", style="dim")
    table.add_column("name")
    table.add_column("size", justify="right")
    table.add_column("description")
    for entry in rvc_catalog.CATALOG:
        starter_marker = " [yellow]★[/yellow]" if entry.slug == rvc_catalog.STARTER_SLUG else ""
        table.add_row(
            entry.slug + starter_marker,
            entry.name,
            f"{entry.total_size_mb} MB",
            entry.description,
        )
    console.print(table)
    console.print(
        f"\n[dim]★ = default starter (smallest). "
        f"Download with [bold]swap voices download <slug>[/bold].[/dim]"
    )


@voices_app.command("download")
def voices_download(
    slug: Annotated[
        str,
        typer.Argument(help="Catalog slug — see `swap voices catalog` for options."),
    ],
) -> None:
    """Download a curated RVC voice from our mirror and register it."""
    from . import rvc_catalog, voice_engines

    rvc_engine = voice_engines.get_engine("rvc")
    if not rvc_engine.is_available():
        err_console.print(
            "[red]RVC isn't installed.[/red] Run [bold]swap voices install[/bold] first."
        )
        raise typer.Exit(1)

    entry = rvc_catalog.find(slug)
    if entry is None:
        err_console.print(
            f"[red]Unknown catalog slug '{slug}'.[/red] "
            "Run [bold]swap voices catalog[/bold] to see options."
        )
        raise typer.Exit(1)

    _download_catalog_entry(entry)


@voices_app.command("engine")
def voices_engine(
    name: Annotated[
        str | None,
        typer.Argument(
            help="Engine to set as default. Omit to print current setting + list.",
        ),
    ] = None,
) -> None:
    """Pick which engine handles live voice streaming.

    Sprint 14e: only 'rvc' is registered. Field exists for forward
    compatibility with future engines (Applio, GPT-SoVITS).
    """
    from . import config as _config
    from . import voice_engines

    cfg = _config.load()
    if name is None:
        # Show current + available engines. "available?" = deps installed,
        # "ready?" = also has at least one usable voice (RVC needs a .pth).
        table = Table(title="Voice engines", show_header=True, box=None)
        table.add_column("name", style="dim")
        table.add_column("display name")
        table.add_column("available?")
        table.add_column("ready?")
        table.add_column("active")
        for engine_name in voice_engines.available_engines():
            engine = voice_engines.get_engine(engine_name)
            available = "[green]✓[/green]" if engine.is_available() else "[red]✗[/red]"
            ready = "[green]✓[/green]" if engine.is_ready() else "[red]✗[/red]"
            active = "[bold]●[/bold]" if engine_name == cfg.voice_engine else ""
            table.add_row(engine.name, engine.display_name, available, ready, active)
        console.print(table)
        return

    if name not in voice_engines.available_engines():
        err_console.print(
            f"[red]Unknown engine '{name}'.[/red] "
            f"Known: {voice_engines.available_engines()}"
        )
        raise typer.Exit(1)

    engine = voice_engines.get_engine(name)
    if not engine.is_available():
        # Refuse — Sprint 14d. Setting an unavailable engine as active
        # left users in a corrupt state (engine ✗ ●) where Live failed
        # opaquely. Force them to install first.
        err_console.print(
            f"[red]✗ Engine '{name}' isn't installed.[/red] "
            "Run [bold]swap voices install[/bold] first, then retry."
        )
        raise typer.Exit(1)

    _config.update(voice_engine=name)
    console.print(
        f"[green]✓ Default voice engine set to[/green] [bold]{name}[/bold]"
        f" ({engine.display_name})."
    )
    # Soft-warn if available but not ready (e.g. RVC installed, no .pth yet).
    if not engine.is_ready():
        console.print(
            f"[yellow]Note: '{name}' is available but not ready — "
            "no usable voice registered yet.[/yellow] "
            "For RVC, run [bold]swap voices add-rvc /path/to/model.pth --name X[/bold]."
        )


@voices_app.command("test")
def voices_test(
    voice: Annotated[
        str,
        typer.Option(
            "--voice",
            "-v",
            help="Voice id or name (e.g. 'aria', 'Aria', or your custom voice).",
        ),
    ],
    seconds: Annotated[
        int,
        typer.Option(
            "--seconds",
            "-s",
            help="Stop automatically after N seconds. 0 = run until Ctrl+C.",
        ),
    ] = 30,
    mic: Annotated[
        int | None,
        typer.Option("--mic", help="Microphone device index. Default: system default."),
    ] = None,
    output: Annotated[
        int | None,
        typer.Option("--output", help="Output device index. Default: auto-detected virtual cable."),
    ] = None,
) -> None:
    """Test voice cloning briefly (default 30s). Lighter sibling of `swap voice`."""
    _run_voice_session(voice_name=voice, mic=mic, output=output, seconds=seconds)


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

    # ffmpeg on PATH — RVC needs it for any non-WAV codec; missing
    # ffmpeg accounts for ~half the 'file failed to load' errors per
    # the upstream RVC community.
    if shutil.which("ffmpeg") is not None:
        _add("ffmpeg on PATH", "[green]✓[/green]")
    else:
        if sys.platform == "win32":
            hint = "winget install Gyan.FFmpeg"
        elif sys.platform == "darwin":
            hint = "brew install ffmpeg"
        else:
            hint = "sudo apt install ffmpeg"
        _add("ffmpeg on PATH", f"[red]✗ {hint}[/red]")

    # PyTorch CUDA — only relevant on a machine with an NVIDIA GPU.
    # Common failure: the user pip-installed torch from PyPI default,
    # got the CPU wheel, and then RVC silently falls back to CPU. Surface
    # it explicitly so they notice without running a session.
    _add("torch CUDA", _torch_cuda_label())

    # RVC base models — hubert_base.pt + rmvpe.pt. First session
    # downloads these ~370 MB; until that finishes, the session waits.
    # Surfacing them here tells users whether to expect a pause.
    from . import voice_prereq

    rvc_check = voice_prereq._check_rvc_base_models()
    if rvc_check.ok:
        _add("rvc base models", f"[green]✓ {rvc_check.label}[/green]")
    else:
        _add(
            "rvc base models",
            f"[yellow]⚠ {rvc_check.label} — {rvc_check.hint}[/yellow]",
        )

    # Virtual camera driver (Sprint 14k) — when present, swap can stream
    # the deepfake straight into Zoom/Meet/Discord without OBS open.
    vcam_check = voice_prereq._check_obs_vcam()
    if vcam_check.ok:
        _add("virtual camera", f"[green]✓ {vcam_check.label}[/green]")
    else:
        _add(
            "virtual camera",
            f"[yellow]⚠ {vcam_check.label} — {vcam_check.hint}[/yellow]",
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


def _torch_cuda_label() -> str:
    """Return a doctor-row label for torch's CUDA backend.

    On NVIDIA boxes: green if torch built with CUDA (and the GPU is
    visible), red with an explicit fix hint otherwise. On macOS / non-
    NVIDIA Linux: dim "n/a" — CPU torch is correct.
    """
    if shutil.which("nvidia-smi") is None:
        # No NVIDIA GPU on this box; CPU torch is the right answer.
        return "[dim]n/a (no NVIDIA GPU)[/dim]"
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return "[dim]not installed (run `swap voices install`)[/dim]"
    try:
        if not torch.cuda.is_available():
            return (
                "[red]✗ CPU-only torch on a CUDA-capable machine — "
                "run `swap voices repair`[/red]"
            )
        try:
            name = torch.cuda.get_device_name(0)
        except Exception:  # noqa: BLE001
            name = "CUDA device"
        return f"[green]✓ {name}[/green]"
    except Exception as err:  # noqa: BLE001
        return f"[red]✗ {err}[/red]"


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
