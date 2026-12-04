"""Typer CLI entry point for Parlour (Rich interactive mode + headless NDJSON mode)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from parlour.engine import GameEngine, NpcResponder, StubNpcResponder
from parlour.library import install_cartridge, list_installed, resolve_cartridge_target
from parlour.llm.client import LLMConfig, OpenAICompatClient
from parlour.llm.session import NpcSessionManager
from parlour.models.cartridge import Cartridge, load_cartridge
from parlour.models.events import GameEvent, QuitEvent
from parlour.render import RichRenderer
from parlour.validator import validate_cartridge_path

app = typer.Typer(
    name="parlour",
    help="Fantasy console for LLM-driven mystery and social-deduction text adventures.",
    no_args_is_help=True,
)


def _emit_ndjson(events: list[GameEvent]) -> None:
    for ev in events:
        sys.stdout.write(ev.model_dump_json() + "\n")
    sys.stdout.flush()


def _build_responder(
    *,
    model: str | None,
    base_url: str | None,
    api_key: str | None,
    disable_reasoning: bool | None,
) -> tuple[NpcResponder, str]:
    llm_cfg = LLMConfig.from_env(
        model=model,
        base_url=base_url,
        api_key=api_key,
        disable_reasoning=disable_reasoning,
    )
    if llm_cfg is None:
        return StubNpcResponder(), "stub (offline)"
    client = OpenAICompatClient(llm_cfg)
    return NpcSessionManager(client), f"{llm_cfg.model} @ {llm_cfg.base_url}"


def _run_session(
    target: str,
    *,
    headless: bool,
    as_json: bool,
    model: str | None,
    base_url: str | None,
    api_key: str | None,
    disable_reasoning: bool | None,
    save_dir: Path | None,
    allow_invalid: bool,
) -> None:
    err_console = Console(stderr=True)
    try:
        cart_path = resolve_cartridge_target(target)
    except (FileNotFoundError, ValueError) as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if not allow_invalid:
        report = validate_cartridge_path(cart_path)
        if not report.valid:
            if as_json:
                sys.stdout.write(report.model_dump_json() + "\n")
                sys.stdout.flush()
            else:
                err_console.print("[red]Cartridge failed validation:[/red]")
                for issue in report.errors:
                    err_console.print(f"  [red]✗[/red] {issue.path}: {issue.message}")
            raise typer.Exit(code=1)

    cartridge = load_cartridge(cart_path)
    responder, mode_label = _build_responder(
        model=model,
        base_url=base_url,
        api_key=api_key,
        disable_reasoning=disable_reasoning,
    )
    engine = GameEngine(cartridge, responder=responder, save_dir=save_dir)

    if headless or as_json:
        start_events = engine.start()
        if as_json:
            _emit_ndjson(start_events)
        else:
            renderer = RichRenderer(Console(force_terminal=False))
            renderer.render_events(start_events)

        for raw_line in sys.stdin:
            events = engine.handle_line(raw_line)
            if as_json:
                _emit_ndjson(events)
            else:
                renderer = RichRenderer(Console(force_terminal=False))
                renderer.render_events(events)
            if any(isinstance(ev, QuitEvent) for ev in events):
                break
        return

    # Interactive Rich CLI mode.
    console = Console()
    renderer = RichRenderer(console)
    renderer.render_banner(cartridge, mode_label=mode_label)
    renderer.render_events(engine.start())

    while True:
        status = engine.build_status_event()
        if status.active_npc_name:
            prompt = (
                f"\n[bold magenta]{escape(status.active_npc_name)}[/bold magenta] [dim]>[/dim] "
            )
        else:
            prompt = "\n[bold cyan]>[/bold cyan] "
        try:
            line = console.input(prompt)
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Farewell.[/dim]")
            break

        events = engine.handle_line(line)
        renderer.render_events(events)
        if any(isinstance(ev, QuitEvent) for ev in events):
            console.print("[dim]Farewell.[/dim]")
            break


@app.command()
def play(
    cartridge: Annotated[
        str, typer.Argument(help="Path to cartridge.json, cartridge dir, or installed ID.")
    ],
    headless: Annotated[
        bool,
        typer.Option("--headless", help="Read commands from stdin without interactive prompts."),
    ] = False,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit newline-delimited JSON events to stdout.")
    ] = False,
    model: Annotated[
        str | None, typer.Option("--model", "-m", help="LLM model name (overrides PARLOUR_MODEL).")
    ] = None,
    base_url: Annotated[
        str | None,
        typer.Option("--base-url", help="OpenAI-compatible base URL (overrides PARLOUR_BASE_URL)."),
    ] = None,
    api_key: Annotated[
        str | None, typer.Option("--api-key", help="API key (overrides PARLOUR_API_KEY).")
    ] = None,
    disable_reasoning: Annotated[
        bool | None,
        typer.Option(
            "--disable-reasoning/--enable-reasoning",
            help="Send reasoning_effort='none' for thinking models like qwen3.",
        ),
    ] = None,
    save_dir: Annotated[
        Path | None, typer.Option("--save-dir", help="Custom save directory.")
    ] = None,
    allow_invalid: Annotated[
        bool, typer.Option("--allow-invalid", help="Skip pre-play validation.")
    ] = False,
) -> None:
    """Play a Parlour cartridge interactively or in headless JSON mode."""
    _run_session(
        cartridge,
        headless=headless,
        as_json=as_json,
        model=model,
        base_url=base_url,
        api_key=api_key,
        disable_reasoning=disable_reasoning,
        save_dir=save_dir,
        allow_invalid=allow_invalid,
    )


@app.command()
def run(
    cartridge: Annotated[str, typer.Argument(help="Installed cartridge ID or path.")],
    headless: Annotated[
        bool, typer.Option("--headless", help="Read commands from stdin without prompts.")
    ] = False,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit newline-delimited JSON events.")
    ] = False,
    model: Annotated[str | None, typer.Option("--model", "-m", help="LLM model name.")] = None,
    base_url: Annotated[
        str | None, typer.Option("--base-url", help="OpenAI-compatible base URL.")
    ] = None,
    api_key: Annotated[str | None, typer.Option("--api-key", help="API key.")] = None,
    disable_reasoning: Annotated[
        bool | None,
        typer.Option(
            "--disable-reasoning/--enable-reasoning",
            help="Send reasoning_effort='none' for thinking models.",
        ),
    ] = None,
    save_dir: Annotated[
        Path | None, typer.Option("--save-dir", help="Custom save directory.")
    ] = None,
) -> None:
    """Alias for 'parlour play' targeting installed cartridges or paths."""
    _run_session(
        cartridge,
        headless=headless,
        as_json=as_json,
        model=model,
        base_url=base_url,
        api_key=api_key,
        disable_reasoning=disable_reasoning,
        save_dir=save_dir,
        allow_invalid=False,
    )


@app.command()
def validate(
    cartridge: str = typer.Argument(..., help="Path to cartridge.json or directory."),
    as_json: bool = typer.Option(False, "--json", help="Emit structured JSON validation report."),
    strict: bool = typer.Option(False, "--strict", help="Exit non-zero if any warnings are found."),
) -> None:
    """Validate cartridge schema, cross-references, and mystery solvability lints."""
    report = validate_cartridge_path(cartridge)
    if as_json:
        sys.stdout.write(report.model_dump_json(indent=2) + "\n")
        sys.stdout.flush()
    else:
        console = Console()
        if report.valid:
            console.print(
                f"[bold green]✓ Valid[/bold green] ({report.cartridge_id or cartridge}) — "
                f"{len(report.errors)} error(s), {len(report.warnings)} warning(s)"
            )
        else:
            console.print(
                f"[bold red]✗ Invalid[/bold red] — "
                f"{len(report.errors)} error(s), {len(report.warnings)} warning(s)"
            )
        for issue in report.errors:
            console.print(f"  [red]ERROR[/red] [{issue.code}] {issue.path}: {issue.message}")
        for issue in report.warnings:
            console.print(f"  [yellow]WARN[/yellow]  [{issue.code}] {issue.path}: {issue.message}")

    if not report.valid or (strict and report.warnings):
        raise typer.Exit(code=1)


@app.command()
def schema() -> None:
    """Export the JSON Schema for Parlour v1 cartridges."""
    sys.stdout.write(json.dumps(Cartridge.model_json_schema(), indent=2) + "\n")
    sys.stdout.flush()


@app.command()
def install(
    cartridge: str = typer.Argument(..., help="Path to cartridge.json or cartridge directory."),
) -> None:
    """Validate and install a cartridge into ~/.parlour/cartridges/."""
    console = Console()
    try:
        installed = install_cartridge(cartridge)
    except (FileNotFoundError, ValueError) as exc:
        Console(stderr=True).print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(
        f"[green]Installed[/green] [bold]{installed.title}[/bold] "
        f"([cyan]{installed.id}[/cyan] v{installed.version}) -> {installed.path}"
    )


@app.command(name="list")
def list_cmd() -> None:
    """List cartridges installed in ~/.parlour/cartridges/."""
    console = Console()
    items = list_installed()
    if not items:
        console.print("[dim]No cartridges installed yet. Use 'parlour install <path>'.[/dim]")
        return
    table = Table(title="Installed Cartridges")
    table.add_column("ID", style="cyan")
    table.add_column("Title", style="bold")
    table.add_column("Version")
    table.add_column("Author")
    for item in items:
        table.add_row(item.id, item.title, item.version, item.author or "—")
    console.print(table)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
