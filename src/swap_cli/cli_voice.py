"""`swap voices …` and `swap voice` — the voice changer from the terminal.

Voices are cloned and assigned to a licence by the operator; customers pick
from the assigned list. Every converted phrase spends voice minutes, a balance
separate from video credit.
"""

from __future__ import annotations

import asyncio
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from . import config, credits, license, voice_client, voice_router

console = Console()
err_console = Console(stderr=True)

voices_app = typer.Typer(
    name="voices",
    help="The voices assigned to your licence, and your audio devices.",
    no_args_is_help=True,
)


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


def _load_catalog() -> voice_client.VoiceCatalog:
    try:
        return asyncio.run(voice_client.list_voices())
    except credits.CreditsError as err:
        err_console.print(f"[red]Couldn't load your voices: {err}[/red]")
        raise typer.Exit(1) from err


@voices_app.command("list")
def voices_list() -> None:
    """Show your own voices, the voice library, and your voice minutes."""
    catalog = _load_catalog()
    console.print(catalog.wallet.label())
    if not catalog.voices:
        console.print(f"[yellow]{_sentence(license.explain('no_voices_assigned'))}.[/yellow]")
        return
    own = [v for v in catalog.voices if not v.is_library]
    library = [v for v in catalog.voices if v.is_library]
    if own:
        console.print("\n[bold]Your voices[/bold] [dim](made just for you)[/dim]")
        table = Table(show_header=False, box=None)
        table.add_column("name", style="bold")
        for option in own:
            table.add_row(f"★ {option.name}")
        console.print(table)
    if library:
        console.print("\n[bold]Library[/bold] [dim](▶ = free sample)[/dim]")
        table = Table(show_header=False, box=None)
        table.add_column("name", style="bold")
        table.add_column("description")
        table.add_column("sample", style="dim")
        for option in library:
            table.add_row(option.name, option.description, "▶" if option.preview else "")
        console.print(table)
    console.print(
        "[dim]Hear a library voice for free: [bold]swap voices listen NAME[/bold]. "
        "Use one with [bold]swap voice --voice NAME[/bold], or pick it in "
        "[bold]swap gui[/bold]. Every changed phrase spends voice minutes.\n"
        "Like none of them? Ask support for a custom voice made just for you.[/dim]"
    )


@voices_app.command("listen")
def voices_listen(
    name: Annotated[str, typer.Argument(help="Library voice name (see `swap voices list`).")],
) -> None:
    """Play a library voice's free sample on your speakers (no voice minutes)."""
    from . import voice_preview

    catalog = _load_catalog()
    chosen = catalog.find(name)
    if chosen is None:
        names = ", ".join(v.name for v in catalog.voices) or "none yet"
        err_console.print(f"[red]No voice called '{name}'.[/red] Voices: {names}.")
        raise typer.Exit(1)
    if not chosen.is_library:
        err_console.print(
            f"[yellow]{chosen.name} is your own voice — it has no sample.[/yellow] "
            "Hear it with Test voice in [bold]swap gui[/bold]."
        )
        raise typer.Exit(1)
    if not chosen.preview:
        err_console.print(f"[yellow]{chosen.name} has no sample to play.[/yellow]")
        raise typer.Exit(1)
    try:
        data = asyncio.run(voice_preview.load_preview(chosen.voice_id))
        pcm, rate = voice_preview.decode_mp3(data)
        player = voice_preview.PreviewPlayer()
        about = chosen.description or "sample"
        console.print(f"▶ {chosen.name} — {about} [dim](Ctrl+C to stop)[/dim]")
        player.play(pcm, rate)
    except (credits.CreditsError, voice_preview.PreviewError, RuntimeError) as err:
        err_console.print(f"[red]Couldn't play the sample: {err}[/red]")
        raise typer.Exit(1) from err
    try:
        player.wait(timeout=len(pcm) / rate + 5)
    except KeyboardInterrupt:
        console.print("[dim]stopped.[/dim]")
    finally:
        player.stop()


@voices_app.command("devices")
def voices_devices() -> None:
    """List audio devices with hints — pick mic + output by index."""
    inputs, outputs = voice_router.list_audio_devices()

    table = Table(title="Audio inputs (microphones)", show_header=True, box=None)
    for column in ("idx", "name", "rate", "ch", "hint"):
        table.add_column(column)
    for dev in inputs:
        name = str(dev.get("name", "?"))
        hint = (
            "[red]✗ skip — Windows shim, returns silence[/red]"
            if voice_router.is_shim_input_device(name)
            else "[green]✓ real mic[/green]"
        )
        table.add_row(
            str(dev.get("index")), name, f"{int(dev.get('default_samplerate', 0))}Hz",
            str(int(dev.get("max_input_channels", 0))), hint,
        )
    console.print(table)

    table = Table(title="Audio outputs", show_header=True, box=None)
    for column in ("idx", "name", "rate", "ch", "hint"):
        table.add_column(column)
    cable = voice_router.detect_virtual_cable_in_devices(outputs)
    cable_idx = cable.get("index") if cable else None
    for dev in outputs:
        hint = (
            "[bold yellow]★ virtual cable — pick this for voice output[/bold yellow]"
            if dev.get("index") == cable_idx
            else "[dim]speakers / headphones[/dim]"
        )
        table.add_row(
            str(dev.get("index")), str(dev.get("name", "?")),
            f"{int(dev.get('default_samplerate', 0))}Hz",
            str(int(dev.get("max_output_channels", 0))), hint,
        )
    console.print(table)


def _require_licence() -> None:
    try:
        status = asyncio.run(license.validate(force_online=True))
    except license.LicenseError as err:
        err_console.print(f"[red]Couldn't verify your licence: {err}[/red]")
        raise typer.Exit(3) from err
    if not status.valid:
        err_console.print(
            f"[red]Licence check failed: {license.explain(status.reason)}.\n"
            "Buy or renew at https://swap.storelygh.com[/red]"
        )
        raise typer.Exit(3)


def voice(
    voice: Annotated[
        str,
        typer.Option("--voice", "-v", help="Voice name (see `swap voices list`)."),
    ],
    mic: Annotated[
        int | None,
        typer.Option("--mic", help="Microphone device index. Default: system mic."),
    ] = None,
    output: Annotated[
        int | None,
        typer.Option(
            "--output", "-o", help="Output device index. Default: detected virtual cable."
        ),
    ] = None,
    remove_noise: Annotated[
        bool | None,
        typer.Option(
            "--remove-noise/--keep-noise",
            help="Strip background noise before converting. Omit to use your saved choice.",
        ),
    ] = None,
) -> None:
    """Change your voice live for calls (no video). Press Ctrl+C to stop.

    Each phrase you speak is converted by our server and played into the
    virtual cable — pick that cable as the microphone in Zoom/Meet/Discord.
    Uses voice minutes.
    """
    from .voice_track import VoiceTrack, VoiceTrackOptions

    _require_licence()
    catalog = _load_catalog()
    chosen = catalog.find(voice)
    if chosen is None:
        names = ", ".join(v.name for v in catalog.voices)
        hint = f"Your voices: {names}." if names else license.explain("no_voices_assigned")
        err_console.print(f"[red]No voice called '{voice}' on your licence.[/red] {hint}")
        raise typer.Exit(1)
    if not catalog.wallet.usable():
        code = "voice_credit_expired" if catalog.wallet.is_expired() else (
            "insufficient_voice_credit"
        )
        err_console.print(f"[red]{_sentence(license.explain(code))}.[/red]")
        raise typer.Exit(1)

    mic_idx, out_idx = voice_router.resolve_voice_devices(mic, output)
    if out_idx is None:
        cable = voice_router.virtual_cable_hint()
        err_console.print(
            f"[red]No virtual audio cable found.[/red] Install [bold]{cable.name}[/bold] "
            f"({cable.install_url or cable.install_cmd}), or pass --output."
        )
        raise typer.Exit(1)
    noise = config.load().voice_remove_noise if remove_noise is None else remove_noise

    console.print(
        Panel.fit(
            f"voice: [bold]{chosen.name}[/bold]\n"
            f"mic device: {mic_idx if mic_idx is not None else 'system default'}\n"
            f"output device: {out_idx}\n"
            f"{catalog.wallet.label()}\n\n"
            "[dim]Every phrase spends voice minutes. Ctrl+C to stop.[/dim]",
            title="▶ swap voice",
            border_style="cyan",
        )
    )

    async def _run() -> None:
        track = VoiceTrack(
            VoiceTrackOptions(
                voice_id=chosen.voice_id,
                voice_name=chosen.name,
                microphone_device=mic_idx,
                output_device=out_idx,
                remove_noise=noise,
            ),
            catalog=catalog,
        )
        track.start(on_status=lambda s: console.print(f"[dim]{s}[/dim]"))
        try:
            await track.wait()  # returns only if voice stops on its own
        finally:
            await track.stop()
            if track.wallet is not None:
                console.print(track.wallet.label())

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        console.print("\n[dim]stopped.[/dim]")
