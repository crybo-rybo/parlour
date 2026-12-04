"""Deterministic game engine, verb parser, and conversation command disambiguator."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from parlour.events_eval import evaluate_events
from parlour.gate import (
    ActionGate,
    AdvanceClock,
    ConsumeItem,
    DropItem,
    EndConversation,
    MovePlayer,
    NpcSay,
    PlayerGiveItem,
    RestoreState,
    RevealFact,
    RevealItem,
    SetExitLock,
    SetFlag,
    StartConversation,
    TakeItem,
)
from parlour.matcher import Candidate, match_entity
from parlour.models.cartridge import Cartridge, ItemDef, ItemUseDef, NpcDef
from parlour.models.events import (
    ExitSummary,
    FactSummary,
    GameEvent,
    InventoryEvent,
    ItemSummary,
    NarrationEvent,
    NotesEvent,
    NpcSummary,
    QuitEvent,
    RoomEvent,
    StatusEvent,
)
from parlour.models.state import WorldState
from parlour.sanitize import sanitize_text
from parlour.saves import SaveStore

DIRECTION_ALIASES: dict[str, str] = {
    "n": "north",
    "s": "south",
    "e": "east",
    "w": "west",
    "ne": "northeast",
    "nw": "northwest",
    "se": "southeast",
    "sw": "southwest",
    "u": "up",
    "d": "down",
}

CONVERSATION_EXIT_PHRASES = {
    "bye",
    "goodbye",
    "leave",
    "farewell",
    "end conversation",
    "stop talking",
}

HELP_TEXT = """Commands:
  go <direction> (or n/s/e/w/up/down)  Move to an adjacent room
  look (l)                             Inspect the current room
  examine <target> (x)                 Inspect an item, person, or room detail
  take <item> / drop <item>            Pick up or set down an item
  use <item> on <target>               Use an item on a lock, object, or feature
  talk [to] <person>                   Start a conversation (say 'bye' to leave)
  show <item> [to <person>]            Show an item to a character
  give <item> [to <person>]            Hand an item to a character
  inventory (inv, i)                   List items you are carrying
  notes (clues)                        Review discovered clues and facts
  wait (z)                             Let one turn pass
  save [slot] / load [slot]            Save or restore progress
  help (?) / quit                      Show help or exit"""


@dataclass(frozen=True)
class PlayerInteraction:
    """Structured non-verbal interaction injected into an NPC's turn context."""

    action: str  # "show_item" | "give_item"
    item_id: str
    item_name: str
    item_description: str

    def to_payload(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "item_id": self.item_id,
            "item_name": self.item_name,
            "item_description": self.item_description,
        }


class NpcResponder(Protocol):
    """Interface for handling an NPC's turn (LLM session or deterministic stub)."""

    def respond(
        self,
        gate: ActionGate,
        npc_id: str,
        player_text: str,
        *,
        interaction: PlayerInteraction | None = None,
    ) -> list[GameEvent]: ...


class StubNpcResponder:
    """Deterministic offline NPC fallback routed strictly through ActionGate."""

    def respond(
        self,
        gate: ActionGate,
        npc_id: str,
        player_text: str,
        *,
        interaction: PlayerInteraction | None = None,
    ) -> list[GameEvent]:
        npc = gate.cartridge.npc_map()[npc_id]
        npc_state = gate.state.npcs[npc_id]
        idx = gate.state.stub_turn_counts.get(npc_id, 0)
        gate.state.stub_turn_counts[npc_id] = idx + 1

        if interaction is not None:
            if interaction.action == "give_item":
                line = (
                    f"{npc.name} accepts {interaction.item_name} carefully, studying it in silence."
                )
            else:
                line = (
                    f"{npc.name} glances closely at {interaction.item_name} "
                    f"with a {npc_state.mood} expression."
                )
        elif npc.stub_responses:
            line = npc.stub_responses[idx % len(npc.stub_responses)]
        else:
            line = (
                f"I hear you, though with my mood so {npc_state.mood}, "
                f"I have little more to add just now."
            )

        res = gate.apply(NpcSay(npc_id=npc_id, text=line, is_stub=True))
        return res.events


class GameEngine:
    """Core Parlour runtime separating deterministic turn handling from UI rendering."""

    def __init__(
        self,
        cartridge: Cartridge,
        *,
        responder: NpcResponder | None = None,
        save_dir: Path | None = None,
        state: WorldState | None = None,
    ) -> None:
        self.cartridge = cartridge
        initial_state = state or WorldState.from_cartridge(cartridge)
        self.gate = ActionGate(cartridge, initial_state)
        self.responder: NpcResponder = responder or StubNpcResponder()
        self.saves = SaveStore(cartridge, root_dir=save_dir)
        self._locations = cartridge.location_map()
        self._items = cartridge.item_map()
        self._npcs = cartridge.npc_map()
        self._facts = cartridge.fact_map()

    @property
    def state(self) -> WorldState:
        return self.gate.state

    def start(self) -> list[GameEvent]:
        """Emit opening narration, initial room description, and initial status."""
        events: list[GameEvent] = [
            NarrationEvent(text=sanitize_text(self.cartridge.intro), style="intro"),
            self.build_room_event(),
        ]
        # Allow any turn-0 initial events (once=True) to trigger cleanly if configured.
        events.extend(evaluate_events(self.gate, clock_advanced=False))
        events.append(self.build_status_event())
        return events

    def build_status_event(self) -> StatusEvent:
        loc = self._locations[self.state.player_location]
        clock_cfg = self.cartridge.config.clock
        active_id = self.state.active_npc_id
        active_name = (
            sanitize_text(self._npcs[active_id].name, allow_newlines=False)
            if active_id is not None and active_id in self._npcs
            else None
        )
        return StatusEvent(
            location_id=loc.id,
            location_name=sanitize_text(loc.name, allow_newlines=False),
            clock=clock_cfg.format_time(self.state.minutes_elapsed),
            phase=clock_cfg.current_phase(self.state.minutes_elapsed),
            turn=self.state.turn,
            active_npc_id=active_id,
            active_npc_name=active_name,
            game_over=self.state.game_over,
        )

    def build_room_event(self) -> RoomEvent:
        loc = self._locations[self.state.player_location]
        clock_cfg = self.cartridge.config.clock
        exits = [
            ExitSummary(
                direction=direction,
                to_id=ex.to,
                to_name=sanitize_text(self._locations[ex.to].name, allow_newlines=False),
                locked=self.state.is_exit_locked(loc.id, direction),
                description=sanitize_text(ex.description, allow_newlines=False),
            )
            for direction, ex in loc.exits.items()
        ]
        items = [
            ItemSummary(
                id=iid,
                name=sanitize_text(self._items[iid].name, allow_newlines=False),
                description=sanitize_text(self._items[iid].description),
            )
            for iid in self.state.items_in_location(loc.id)
        ]
        npcs = [
            NpcSummary(
                id=nid,
                name=sanitize_text(self._npcs[nid].name, allow_newlines=False),
                role=sanitize_text(self._npcs[nid].role, allow_newlines=False),
                mood=sanitize_text(self.state.npcs[nid].mood, allow_newlines=False),
            )
            for nid in self.state.npcs_in_location(loc.id)
        ]
        return RoomEvent(
            location_id=loc.id,
            name=sanitize_text(loc.name, allow_newlines=False),
            description=sanitize_text(loc.description),
            clock=clock_cfg.format_time(self.state.minutes_elapsed),
            phase=clock_cfg.current_phase(self.state.minutes_elapsed),
            turn=self.state.turn,
            exits=exits,
            items=items,
            npcs=npcs,
        )

    def handle_line(self, raw_line: str) -> list[GameEvent]:
        """Process a single player input line and return typed GameEvents."""
        line = sanitize_text(raw_line, allow_newlines=False).strip()
        if not line:
            return []

        lower = line.lower()
        # Quit and load remain available even after game over.
        if lower in ("quit", "exit"):
            return [QuitEvent()]
        if lower == "load" or re.fullmatch(r"load\s+[a-z0-9][a-z0-9_-]*", lower):
            slot = lower.split(None, 1)[1] if " " in lower else "default"
            events = self._cmd_load(slot)
            events.append(self.build_status_event())
            return events

        if self.state.game_over:
            return [
                NarrationEvent(
                    text="The story has ended. Type 'load [slot]' to restore a save or 'quit' to exit.",
                    style="system",
                ),
                self.build_status_event(),
            ]

        if self.state.active_npc_id is not None:
            events, clock_advanced = self._handle_conversation_line(line)
        else:
            events, clock_advanced = self._handle_exploration_line(line)

        if not self.state.game_over:
            # Evaluate scripted events after every player turn.
            events.extend(evaluate_events(self.gate, clock_advanced=clock_advanced))
            # Check max_turns limit if configured and no ending has fired yet.
            max_turns = self.cartridge.config.max_turns
            if not self.state.game_over and max_turns is not None and self.state.turn >= max_turns:
                from parlour.gate import EndGame

                res = self.gate.apply(
                    EndGame(
                        ending_id="time_up",
                        title="Time Runs Out",
                        text="The clock runs out before the mystery can be resolved.",
                        outcome="defeat",
                    )
                )
                events.extend(res.events)

        events.append(self.build_status_event())
        return events

    # --- Conversation mode disambiguation ---

    def _handle_conversation_line(self, line: str) -> tuple[list[GameEvent], bool]:
        assert self.state.active_npc_id is not None
        npc_id = self.state.active_npc_id
        npc = self._npcs[npc_id]
        lower = line.lower().strip()
        stripped_punct = lower.rstrip(".!?").strip()

        # Whole-line exit phrases end conversation cleanly.
        if stripped_punct in CONVERSATION_EXIT_PHRASES:
            res = self.gate.apply(EndConversation(reason="player_left"))
            return res.events, False

        # Whole-line console commands only.
        if lower in ("look", "l"):
            return [self.build_room_event()], False
        if lower in ("inventory", "inv", "i"):
            return [self._build_inventory_event()], False
        if lower in ("notes", "clues"):
            return [self._build_notes_event()], False
        if lower in ("help", "?"):
            return [NarrationEvent(text=HELP_TEXT, style="system")], False
        if lower == "save" or re.fullmatch(r"save\s+[a-z0-9][a-z0-9_-]*", lower):
            slot = lower.split(None, 1)[1] if " " in lower else "default"
            return self._cmd_save(slot), False

        # Allow `show <item>` / `give <item>` directly during conversation if the item matches inventory.
        if lower.startswith("show ") or lower.startswith("give "):
            verb, rest = line.split(None, 1)
            item_query, target_npc_query = self._split_item_and_npc(rest)
            inv_match = self._match_player_item(item_query)
            if inv_match.match is not None and (
                not target_npc_query
                or self._match_room_npc(target_npc_query).match == Candidate(npc.id, npc.name)
            ):
                if verb.lower() == "show":
                    return self._exec_show(inv_match.match.id, npc_id)
                return self._exec_give(inv_match.match.id, npc_id)

        # Gentle reminder if player types an exploration verb targeting something actually present.
        reminder = self._check_exploration_verb_in_conversation(line, npc)
        if reminder is not None:
            return [NarrationEvent(text=reminder, style="hint")], False

        # Otherwise treat the whole line as speech to the active NPC!
        self.gate.apply(AdvanceClock(turns=1))
        events = self.responder.respond(self.gate, npc_id, line)
        return events, True

    def _check_exploration_verb_in_conversation(self, line: str, active_npc: NpcDef) -> str | None:
        parts = line.split(None, 1)
        if len(parts) < 2:
            return None
        verb, arg = parts[0].lower(), parts[1].strip()
        loc = self._locations[self.state.player_location]

        if verb == "go":
            direction = self._resolve_exit_direction(arg)
            if direction is not None:
                return (
                    f"You are still talking to {active_npc.name}. "
                    f"Say 'bye' first to end the conversation before going {direction}."
                )
        elif verb in ("take", "get"):
            if self._match_room_item(arg).match is not None:
                return (
                    f"You are still talking to {active_npc.name}. "
                    "Say 'bye' first if you want to explore the room."
                )
        elif verb == "drop":
            if self._match_player_item(arg).match is not None:
                return (
                    f"You are still talking to {active_npc.name}. "
                    "Say 'bye' first if you want to drop items."
                )
        elif verb in ("examine", "inspect"):
            if (
                self._match_room_item(arg).match is not None
                or self._match_player_item(arg).match is not None
                or arg.lower() in {k.lower() for k in loc.details}
            ):
                return (
                    f"You are still talking to {active_npc.name}. "
                    "Say 'bye' first if you want to inspect the room."
                )
        return None

    # --- Exploration mode command parser ---

    def _handle_exploration_line(self, line: str) -> tuple[list[GameEvent], bool]:
        lower = line.lower()

        if lower in ("look", "l"):
            return [self.build_room_event()], False
        if lower in ("inventory", "inv", "i"):
            return [self._build_inventory_event()], False
        if lower in ("notes", "clues"):
            return [self._build_notes_event()], False
        if lower in ("help", "?"):
            return [NarrationEvent(text=HELP_TEXT, style="system")], False
        if lower in ("wait", "z"):
            self.gate.apply(AdvanceClock(turns=1))
            return [NarrationEvent(text="A few quiet minutes slip by.")], True

        if lower == "save" or lower.startswith("save "):
            slot = line.split(None, 1)[1].strip() if " " in line else "default"
            return self._cmd_save(slot), False

        # Bare direction shortcut (e.g. "n", "north", "upstairs", exact exit key).
        bare_dir = self._resolve_exit_direction(line)
        if bare_dir is not None:
            return self._cmd_go(bare_dir)

        parts = line.split(None, 1)
        verb = parts[0].lower()
        rest = parts[1].strip() if len(parts) > 1 else ""

        if verb in ("go", "move", "walk", "enter"):
            if not rest:
                return [NarrationEvent(text="Go where?", style="error")], False
            direction = self._resolve_exit_direction(rest)
            if direction is None:
                return [
                    NarrationEvent(text=f"There is no way to go '{rest}' from here.", style="error")
                ], False
            return self._cmd_go(direction)

        if verb in ("examine", "x", "inspect", "read"):
            if not rest:
                return [self.build_room_event()], False
            return self._cmd_examine(rest), False

        if verb in ("take", "get", "grab") or lower.startswith("pick up "):
            target = line[8:].strip() if lower.startswith("pick up ") else rest
            if not target:
                return [NarrationEvent(text="Take what?", style="error")], False
            return self._cmd_take(target)

        if verb == "drop":
            if not rest:
                return [NarrationEvent(text="Drop what?", style="error")], False
            return self._cmd_drop(rest)

        if verb == "use":
            if not rest:
                return [
                    NarrationEvent(
                        text="Use what on what? Try: use <item> on <target>", style="error"
                    )
                ], False
            return self._cmd_use(rest)

        if verb in ("talk", "speak", "chat", "question", "ask"):
            return self._cmd_talk(rest)

        if verb == "show":
            if not rest:
                return [
                    NarrationEvent(text="Show what? Try: show <item> [to <person>]", style="error")
                ], False
            return self._cmd_show_or_give(rest, give=False)

        if verb == "give":
            if not rest:
                return [
                    NarrationEvent(text="Give what? Try: give <item> [to <person>]", style="error")
                ], False
            return self._cmd_show_or_give(rest, give=True)

        return [
            NarrationEvent(
                text=f"I didn't understand '{line}'. Type 'help' to see available commands.",
                style="error",
            )
        ], False

    # --- Individual command handlers ---

    def _cmd_go(self, direction: str) -> tuple[list[GameEvent], bool]:
        res = self.gate.apply(MovePlayer(direction=direction))
        if not res.ok:
            return [
                NarrationEvent(text=res.error or "You can't go that way.", style="error")
            ], False
        self.gate.apply(AdvanceClock(turns=1))
        return [self.build_room_event()], True

    def _cmd_examine(self, target: str) -> list[GameEvent]:
        loc = self._locations[self.state.player_location]
        candidates: list[tuple[str, Candidate, str]] = []

        for iid in self.state.items_held_by_player() + self.state.items_in_location(loc.id):
            item = self._items[iid]
            text = sanitize_text(item.examine_text or item.description)
            candidates.append(("item", Candidate(item.id, item.name), text))

        for nid in self.state.npcs_in_location(loc.id):
            npc = self._npcs[nid]
            mood = sanitize_text(self.state.npcs[nid].mood, allow_newlines=False)
            text = f"{sanitize_text(npc.description)} ({npc.role}; mood: {mood})"
            candidates.append(("npc", Candidate(npc.id, npc.name, (npc.role,)), text))

        for detail_name, detail_text in loc.details.items():
            candidates.append(
                ("detail", Candidate(detail_name, detail_name), sanitize_text(detail_text))
            )

        for direction, ex in loc.exits.items():
            dest_name = self._locations[ex.to].name
            lock_note = (
                " It appears to be locked." if self.state.is_exit_locked(loc.id, direction) else ""
            )
            desc = ex.description or f"A passage leading {direction} toward {dest_name}."
            candidates.append(
                (
                    "exit",
                    Candidate(direction, direction, (dest_name,)),
                    sanitize_text(desc + lock_note),
                )
            )

        result = match_entity(target, [c[1] for c in candidates])
        if result.is_ambiguous:
            return [NarrationEvent(text=result.disambiguation_prompt(), style="hint")]
        if result.match is None:
            return [
                NarrationEvent(text=f"You don't see any '{target}' here to examine.", style="error")
            ]

        for _, cand, text in candidates:
            if cand == result.match:
                return [NarrationEvent(text=text)]
        return []

    def _cmd_take(self, target: str) -> tuple[list[GameEvent], bool]:
        res_match = self._match_room_item(target)
        if res_match.is_ambiguous:
            return [NarrationEvent(text=res_match.disambiguation_prompt(), style="hint")], False
        if res_match.match is None:
            # Check if already held
            if self._match_player_item(target).match is not None:
                return [NarrationEvent(text="You are already carrying that.", style="hint")], False
            return [NarrationEvent(text=f"You don't see '{target}' here.", style="error")], False

        gate_res = self.gate.apply(TakeItem(item_id=res_match.match.id))
        if not gate_res.ok:
            return [
                NarrationEvent(text=gate_res.error or "You can't take that.", style="error")
            ], False
        self.gate.apply(AdvanceClock(turns=1))
        return gate_res.events, True

    def _cmd_drop(self, target: str) -> tuple[list[GameEvent], bool]:
        res_match = self._match_player_item(target)
        if res_match.is_ambiguous:
            return [NarrationEvent(text=res_match.disambiguation_prompt(), style="hint")], False
        if res_match.match is None:
            return [NarrationEvent(text=f"You aren't carrying '{target}'.", style="error")], False
        gate_res = self.gate.apply(DropItem(item_id=res_match.match.id))
        if not gate_res.ok:
            return [
                NarrationEvent(text=gate_res.error or "You can't drop that.", style="error")
            ], False
        self.gate.apply(AdvanceClock(turns=1))
        return gate_res.events, True

    def _cmd_use(self, rest: str) -> tuple[list[GameEvent], bool]:
        m = re.match(r"(.+?)\s+(?:on|with)\s+(.+)", rest, flags=re.IGNORECASE)
        if not m:
            return [NarrationEvent(text="Try: use <item> on <target>", style="error")], False
        item_query, target_query = m.group(1).strip(), m.group(2).strip()

        item_match = self._match_player_item(item_query)
        if item_match.is_ambiguous:
            return [NarrationEvent(text=item_match.disambiguation_prompt(), style="hint")], False
        if item_match.match is None:
            return [
                NarrationEvent(text=f"You aren't carrying '{item_query}'.", style="error")
            ], False

        item = self._items[item_match.match.id]
        loc = self._locations[self.state.player_location]

        # 1. Check built-in key_item unlocking a locked exit in current location.
        exit_dir = self._resolve_exit_direction(target_query)
        if exit_dir is not None:
            ex = loc.exits[exit_dir]
            if ex.key_item == item.id:
                if not self.state.is_exit_locked(loc.id, exit_dir):
                    return [
                        NarrationEvent(
                            text=f"The way {exit_dir} is already unlocked.", style="hint"
                        )
                    ], False
                self.gate.apply(SetExitLock(location_id=loc.id, direction=exit_dir, locked=False))
                self.gate.apply(AdvanceClock(turns=1))
                dest_name = sanitize_text(self._locations[ex.to].name, allow_newlines=False)
                return [
                    NarrationEvent(
                        text=f"You use {sanitize_text(item.name, allow_newlines=False)} to unlock the way {exit_dir} to {dest_name}.",
                        style="event",
                    )
                ], True

        # 2. Check authored use_targets on the item.
        matched_use = self._match_item_use(item, target_query)
        if matched_use is None:
            return [
                NarrationEvent(
                    text=f"Using {sanitize_text(item.name, allow_newlines=False)} on '{target_query}' doesn't accomplish anything.",
                    style="error",
                )
            ], False

        if matched_use.required_location and matched_use.required_location != loc.id:
            return [NarrationEvent(text="You can't do that here.", style="error")], False

        for req_flag, req_val in matched_use.required_flags.items():
            if self.state.flags.get(req_flag, False) is not req_val:
                return [NarrationEvent(text="Nothing happens yet.", style="hint")], False

        events: list[GameEvent] = [
            NarrationEvent(text=sanitize_text(matched_use.message), style="event")
        ]
        for flag, val in matched_use.set_flags.items():
            self.gate.apply(SetFlag(flag=flag, value=val))
        for reveal_iid in matched_use.reveal_items:
            res = self.gate.apply(RevealItem(item_id=reveal_iid))
            events.extend(res.events)
        for fid in matched_use.reveal_facts:
            res = self.gate.apply(RevealFact(fact_id=fid))
            events.extend(res.events)
        for ex_ref in matched_use.unlock_exits:
            self.gate.apply(
                SetExitLock(
                    location_id=ex_ref.location_id, direction=ex_ref.direction, locked=False
                )
            )
        if matched_use.consume_item:
            self.gate.apply(ConsumeItem(item_id=item.id))

        self.gate.apply(AdvanceClock(turns=1))
        return events, True

    def _match_item_use(self, item: ItemDef, target_query: str) -> ItemUseDef | None:
        loc = self._locations[self.state.player_location]
        reachable_targets: list[tuple[Candidate, str]] = []

        for iid in self.state.items_in_location(loc.id) + self.state.items_held_by_player():
            it = self._items[iid]
            reachable_targets.append((Candidate(it.id, it.name), it.id))
        for nid in self.state.npcs_in_location(loc.id):
            npc = self._npcs[nid]
            reachable_targets.append((Candidate(npc.id, npc.name, (npc.role,)), npc.id))
        for detail_name in loc.details:
            reachable_targets.append((Candidate(detail_name, detail_name), detail_name))
        for direction, ex in loc.exits.items():
            dest_name = self._locations[ex.to].name
            reachable_targets.append((Candidate(direction, direction, (dest_name,)), direction))

        match = match_entity(target_query, [c for c, _ in reachable_targets])
        resolved_ids: set[str] = {target_query.strip().lower()}
        if match.match is not None:
            resolved_ids.add(match.match.id.lower())
            resolved_ids.add(match.match.name.lower())

        for use_def in item.use_targets:
            if use_def.target.lower() in resolved_ids:
                return use_def
        return None

    def _cmd_talk(self, rest: str) -> tuple[list[GameEvent], bool]:
        query = re.sub(r"^(?:to|with)\s+", "", rest, flags=re.IGNORECASE).strip()
        room_npcs = self.state.npcs_in_location(self.state.player_location)
        if not room_npcs:
            return [NarrationEvent(text="There is no one here to talk to.", style="error")], False

        if not query:
            if len(room_npcs) == 1:
                npc_id = room_npcs[0]
            else:
                names = ", ".join(self._npcs[nid].name for nid in room_npcs)
                return [NarrationEvent(text=f"Talk to whom? ({names})", style="hint")], False
        else:
            match = self._match_room_npc(query)
            if match.is_ambiguous:
                return [NarrationEvent(text=match.disambiguation_prompt(), style="hint")], False
            if match.match is None:
                return [NarrationEvent(text=f"You don't see '{query}' here.", style="error")], False
            npc_id = match.match.id

        res = self.gate.apply(StartConversation(npc_id=npc_id))
        if not res.ok:
            return [
                NarrationEvent(text=res.error or "Cannot start conversation.", style="error")
            ], False
        return res.events, False

    def _cmd_show_or_give(self, rest: str, *, give: bool) -> tuple[list[GameEvent], bool]:
        item_query, npc_query = self._split_item_and_npc(rest)
        item_match = self._match_player_item(item_query)
        if item_match.is_ambiguous:
            return [NarrationEvent(text=item_match.disambiguation_prompt(), style="hint")], False
        if item_match.match is None:
            return [
                NarrationEvent(text=f"You aren't carrying '{item_query}'.", style="error")
            ], False

        room_npcs = self.state.npcs_in_location(self.state.player_location)
        if not room_npcs:
            return [NarrationEvent(text="There is no one here.", style="error")], False

        if not npc_query:
            if len(room_npcs) == 1:
                npc_id = room_npcs[0]
            else:
                names = ", ".join(self._npcs[nid].name for nid in room_npcs)
                verb = "Give" if give else "Show"
                return [NarrationEvent(text=f"{verb} to whom? ({names})", style="hint")], False
        else:
            npc_match = self._match_room_npc(npc_query)
            if npc_match.is_ambiguous:
                return [NarrationEvent(text=npc_match.disambiguation_prompt(), style="hint")], False
            if npc_match.match is None:
                return [
                    NarrationEvent(text=f"You don't see '{npc_query}' here.", style="error")
                ], False
            npc_id = npc_match.match.id

        if give:
            return self._exec_give(item_match.match.id, npc_id)
        return self._exec_show(item_match.match.id, npc_id)

    def _exec_show(self, item_id: str, npc_id: str) -> tuple[list[GameEvent], bool]:
        item = self._items[item_id]
        npc = self._npcs[npc_id]
        events: list[GameEvent] = []
        if self.state.active_npc_id != npc_id:
            start_res = self.gate.apply(StartConversation(npc_id=npc_id))
            events.extend(start_res.events)
        events.append(
            NarrationEvent(
                text=f"You show {sanitize_text(item.name, allow_newlines=False)} to {sanitize_text(npc.name, allow_newlines=False)}."
            )
        )
        self.gate.apply(AdvanceClock(turns=1))
        interaction = PlayerInteraction(
            action="show_item",
            item_id=item.id,
            item_name=sanitize_text(item.name, allow_newlines=False),
            item_description=sanitize_text(item.examine_text or item.description),
        )
        prompt_text = f"[Shows you {interaction.item_name}]"
        events.extend(
            self.responder.respond(self.gate, npc_id, prompt_text, interaction=interaction)
        )
        return events, True

    def _exec_give(self, item_id: str, npc_id: str) -> tuple[list[GameEvent], bool]:
        item = self._items[item_id]
        events: list[GameEvent] = []
        if self.state.active_npc_id != npc_id:
            start_res = self.gate.apply(StartConversation(npc_id=npc_id))
            events.extend(start_res.events)
        give_res = self.gate.apply(PlayerGiveItem(item_id=item_id, npc_id=npc_id))
        if not give_res.ok:
            return [
                NarrationEvent(text=give_res.error or "Cannot give item.", style="error")
            ], False
        events.extend(give_res.events)
        self.gate.apply(AdvanceClock(turns=1))
        interaction = PlayerInteraction(
            action="give_item",
            item_id=item.id,
            item_name=sanitize_text(item.name, allow_newlines=False),
            item_description=sanitize_text(item.examine_text or item.description),
        )
        prompt_text = f"[Hands you {interaction.item_name}]"
        events.extend(
            self.responder.respond(self.gate, npc_id, prompt_text, interaction=interaction)
        )
        return events, True

    def _cmd_save(self, slot: str) -> list[GameEvent]:
        try:
            self.saves.save(self.state, slot=slot)
        except ValueError as exc:
            return [NarrationEvent(text=str(exc), style="error")]
        return [NarrationEvent(text=f"Game saved to slot '{slot}'.", style="system")]

    def _cmd_load(self, slot: str) -> list[GameEvent]:
        try:
            save_file = self.saves.load(slot=slot)
        except (FileNotFoundError, ValueError) as exc:
            return [NarrationEvent(text=str(exc), style="error")]
        self.gate.apply(RestoreState(new_state=save_file.state))
        return [
            NarrationEvent(text=f"Loaded save from slot '{slot}'.", style="system"),
            self.build_room_event(),
        ]

    # --- Helpers ---

    def _build_inventory_event(self) -> InventoryEvent:
        items = [
            ItemSummary(
                id=iid,
                name=sanitize_text(self._items[iid].name, allow_newlines=False),
                description=sanitize_text(self._items[iid].description),
            )
            for iid in self.state.items_held_by_player()
        ]
        return InventoryEvent(items=items)

    def _build_notes_event(self) -> NotesEvent:
        facts = [
            FactSummary(
                id=fid,
                summary=sanitize_text(self._facts[fid].summary),
            )
            for fid in self.state.revealed_facts
            if fid in self._facts
        ]
        return NotesEvent(facts=facts)

    def _resolve_exit_direction(self, raw: str) -> str | None:
        loc = self._locations[self.state.player_location]
        q = raw.strip().lower()
        q = DIRECTION_ALIASES.get(q, q)
        if q in loc.exits:
            return q
        # Also allow matching by destination name or exit direction via matcher.
        candidates = [
            Candidate(direction, direction, (self._locations[ex.to].name, ex.to))
            for direction, ex in loc.exits.items()
        ]
        m = match_entity(q, candidates)
        return m.match.id if m.match is not None else None

    def _match_room_item(self, query: str):
        cands = [
            Candidate(iid, self._items[iid].name)
            for iid in self.state.items_in_location(self.state.player_location)
        ]
        return match_entity(query, cands)

    def _match_player_item(self, query: str):
        cands = [Candidate(iid, self._items[iid].name) for iid in self.state.items_held_by_player()]
        return match_entity(query, cands)

    def _match_room_npc(self, query: str):
        cands = [
            Candidate(nid, self._npcs[nid].name, (self._npcs[nid].role,))
            for nid in self.state.npcs_in_location(self.state.player_location)
        ]
        return match_entity(query, cands)

    @staticmethod
    def _split_item_and_npc(rest: str) -> tuple[str, str]:
        m = re.match(r"(.+?)\s+to\s+(.+)", rest, flags=re.IGNORECASE)
        if m:
            return m.group(1).strip(), m.group(2).strip()
        return rest.strip(), ""
