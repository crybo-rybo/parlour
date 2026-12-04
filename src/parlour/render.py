"""Atmospheric Rich terminal presentation for Parlour GameEvents."""

from __future__ import annotations

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.rule import Rule
from rich.text import Text

from parlour.models.cartridge import Cartridge
from parlour.models.events import (
    ClueRevealedEvent,
    ConversationEvent,
    DialogueEvent,
    EndingEvent,
    GameEvent,
    InventoryEvent,
    NarrationEvent,
    NotesEvent,
    QuitEvent,
    RoomEvent,
    StatusEvent,
)
from parlour.sanitize import sanitize_text


class RichRenderer:
    """Renders typed GameEvents cleanly to a Rich Console."""

    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()

    def render_banner(self, cartridge: Cartridge, *, mode_label: str) -> None:
        title = sanitize_text(cartridge.title, allow_newlines=False)
        subtitle_parts = []
        if cartridge.author:
            subtitle_parts.append(f"by {sanitize_text(cartridge.author, allow_newlines=False)}")
        subtitle_parts.append(f"v{cartridge.version}")
        subtitle_parts.append(f"mode: {mode_label}")
        subtitle = "  ·  ".join(subtitle_parts)

        header = Text()
        header.append(title, style="bold bright_white")
        if cartridge.synopsis:
            header.append("\n")
            header.append(sanitize_text(cartridge.synopsis), style="italic dim")
        self.console.print(
            Panel(
                header,
                subtitle=f"[dim]{escape(subtitle)}[/dim]",
                border_style="bright_black",
                padding=(0, 2),
            )
        )

    def render_events(self, events: list[GameEvent]) -> None:
        for ev in events:
            self.render_event(ev)

    def render_event(self, event: GameEvent) -> None:
        match event:
            case RoomEvent():
                self._render_room(event)
            case NarrationEvent():
                self._render_narration(event)
            case DialogueEvent():
                self._render_dialogue(event)
            case ClueRevealedEvent():
                self._render_clue(event)
            case InventoryEvent():
                self._render_inventory(event)
            case NotesEvent():
                self._render_notes(event)
            case ConversationEvent():
                self._render_conversation(event)
            case EndingEvent():
                self._render_ending(event)
            case StatusEvent() | QuitEvent():
                return

    def _render_room(self, ev: RoomEvent) -> None:
        phase = f" · {ev.phase}" if ev.phase else ""
        meta = f"{ev.clock}{phase} · Turn {ev.turn}"
        self.console.print()
        self.console.print(
            Rule(
                title=f"[bold cyan]{escape(ev.name)}[/bold cyan]  [dim]({escape(meta)})[/dim]",
                style="bright_black",
                align="left",
            )
        )
        self.console.print(ev.description, markup=False)

        if ev.items:
            names = ", ".join(f"[yellow]{escape(it.name)}[/yellow]" for it in ev.items)
            self.console.print(f"[dim]You notice:[/dim] {names}")

        if ev.npcs:
            parts = [
                f"[bold magenta]{escape(n.name)}[/bold magenta] [dim]({escape(n.role)}, {escape(n.mood)})[/dim]"
                for n in ev.npcs
            ]
            self.console.print("[dim]Present:[/dim] " + ", ".join(parts))

        if ev.exits:
            ex_parts = []
            for ex in ev.exits:
                lock = r" [red]\[locked][/red]" if ex.locked else ""
                ex_parts.append(
                    f"[bold]{escape(ex.direction)}[/bold] -> {escape(ex.to_name)}{lock}"
                )
            self.console.print("[dim]Exits:[/dim] " + "  |  ".join(ex_parts))

    def _render_narration(self, ev: NarrationEvent) -> None:
        style_map = {
            "normal": "",
            "intro": "italic",
            "event": "bold bright_yellow",
            "system": "dim",
            "hint": "cyan",
            "error": "bold red",
        }
        style = style_map.get(ev.style, "")
        self.console.print(ev.text, style=style, markup=False)

    def _render_dialogue(self, ev: DialogueEvent) -> None:
        stub_badge = " [dim](stub)[/dim]" if ev.is_stub else ""
        self.console.print()
        self.console.print(
            f"[bold magenta]{escape(ev.npc_name)}[/bold magenta] [dim]({escape(ev.mood)})[/dim]{stub_badge}:"
        )
        self.console.print(f'  "{ev.text}"', style="white", markup=False)

    def _render_clue(self, ev: ClueRevealedEvent) -> None:
        self.console.print(
            Panel(
                f"[bold green]Clue recorded:[/bold green] {escape(ev.summary)}",
                border_style="green",
                padding=(0, 1),
            )
        )

    def _render_inventory(self, ev: InventoryEvent) -> None:
        if not ev.items:
            self.console.print("[dim]You are carrying nothing.[/dim]")
            return
        self.console.print("[bold]Inventory:[/bold]")
        for item in ev.items:
            self.console.print(
                f"  • [yellow]{escape(item.name)}[/yellow] — [dim]{escape(item.description)}[/dim]"
            )

    def _render_notes(self, ev: NotesEvent) -> None:
        if not ev.facts:
            self.console.print("[dim]No clues recorded yet.[/dim]")
            return
        self.console.print("[bold]Case Notes:[/bold]")
        for idx, fact in enumerate(ev.facts, start=1):
            self.console.print(f"  {idx}. [green]{escape(fact.summary)}[/green]")

    def _render_conversation(self, ev: ConversationEvent) -> None:
        if ev.status == "started":
            self.console.print(
                Rule(
                    title=f"[magenta]Talking with {escape(ev.npc_name)}[/magenta] [dim](say 'bye' to leave)[/dim]",
                    style="magenta",
                )
            )
        else:
            self.console.print(
                Rule(
                    title=f"[dim]Conversation with {escape(ev.npc_name)} ended[/dim]",
                    style="bright_black",
                )
            )

    def _render_ending(self, ev: EndingEvent) -> None:
        border = {"victory": "green", "defeat": "red", "neutral": "yellow"}[ev.outcome]
        self.console.print()
        self.console.print(
            Panel(
                escape(ev.text),
                title=f"[bold]{escape(ev.title)}[/bold] ({ev.outcome.upper()})",
                border_style=border,
                padding=(1, 2),
            )
        )
