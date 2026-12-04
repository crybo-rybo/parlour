"""Single deterministic action gate for all world state mutations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from parlour.models.cartridge import Cartridge, NpcToolName
from parlour.models.events import (
    ClueRevealedEvent,
    ConversationEvent,
    DialogueEvent,
    EndingEvent,
    GameEvent,
    NarrationEvent,
)
from parlour.models.state import (
    EndingState,
    ItemPlacement,
    NpcMemory,
    WorldState,
    exit_key,
)
from parlour.sanitize import sanitize_text


@dataclass(frozen=True)
class MovePlayer:
    direction: str


@dataclass(frozen=True)
class TakeItem:
    item_id: str


@dataclass(frozen=True)
class DropItem:
    item_id: str


@dataclass(frozen=True)
class PlayerGiveItem:
    item_id: str
    npc_id: str


@dataclass(frozen=True)
class ConsumeItem:
    item_id: str


@dataclass(frozen=True)
class StartConversation:
    npc_id: str


@dataclass(frozen=True)
class EndConversation:
    reason: str = ""


@dataclass(frozen=True)
class AdvanceClock:
    turns: int = 1


@dataclass(frozen=True)
class SetFlag:
    flag: str
    value: bool = True


@dataclass(frozen=True)
class RevealFact:
    fact_id: str


@dataclass(frozen=True)
class RevealItem:
    item_id: str


@dataclass(frozen=True)
class SpawnItem:
    item_id: str
    owner_type: Literal["location", "npc", "player"]
    owner_id: str | None = None


@dataclass(frozen=True)
class MoveNpc:
    npc_id: str
    location_id: str


@dataclass(frozen=True)
class SetExitLock:
    location_id: str
    direction: str
    locked: bool


@dataclass(frozen=True)
class MarkEventFired:
    event_id: str


@dataclass(frozen=True)
class EndGame:
    ending_id: str
    title: str
    text: str
    outcome: Literal["victory", "defeat", "neutral"]


@dataclass(frozen=True)
class RestoreState:
    new_state: WorldState


# --- NPC tool actions (policy-checked) ---


@dataclass(frozen=True)
class NpcSay:
    npc_id: str
    text: str
    is_stub: bool = False


@dataclass(frozen=True)
class NpcGiveItem:
    npc_id: str
    item_id: str


@dataclass(frozen=True)
class NpcTakeItem:
    npc_id: str
    item_id: str


@dataclass(frozen=True)
class NpcInspectItem:
    npc_id: str
    item_id: str


@dataclass(frozen=True)
class NpcUpdateMood:
    npc_id: str
    mood: str


@dataclass(frozen=True)
class NpcUpdateTrust:
    npc_id: str
    delta: int
    reason: str = ""


@dataclass(frozen=True)
class NpcMoveSelf:
    npc_id: str
    location_id: str


@dataclass(frozen=True)
class NpcRevealKnowledge:
    npc_id: str
    fact_id: str


@dataclass(frozen=True)
class NpcRemember:
    npc_id: str
    content: str
    importance: int = 5


@dataclass(frozen=True)
class NpcSetFlag:
    npc_id: str
    flag: str
    value: bool = True


GateAction = (
    MovePlayer
    | TakeItem
    | DropItem
    | PlayerGiveItem
    | ConsumeItem
    | StartConversation
    | EndConversation
    | AdvanceClock
    | SetFlag
    | RevealFact
    | RevealItem
    | SpawnItem
    | MoveNpc
    | SetExitLock
    | MarkEventFired
    | EndGame
    | RestoreState
    | NpcSay
    | NpcGiveItem
    | NpcTakeItem
    | NpcInspectItem
    | NpcUpdateMood
    | NpcUpdateTrust
    | NpcMoveSelf
    | NpcRevealKnowledge
    | NpcRemember
    | NpcSetFlag
)


@dataclass
class GateResult:
    ok: bool
    error: str | None = None
    message: str | None = None
    data: dict[str, Any] = field(default_factory=dict)
    events: list[GameEvent] = field(default_factory=list)
    mutated: bool = False

    def to_tool_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"ok": self.ok}
        if self.error is not None:
            payload["error"] = self.error
        if self.message is not None:
            payload["message"] = self.message
        if self.data:
            payload.update(self.data)
        return payload


class ActionGate:
    """Validates and applies every typed mutation to WorldState."""

    def __init__(self, cartridge: Cartridge, state: WorldState) -> None:
        self.cartridge = cartridge
        self.state = state
        self._locations = cartridge.location_map()
        self._items = cartridge.item_map()
        self._npcs = cartridge.npc_map()
        self._facts = cartridge.fact_map()

    def apply(self, action: GateAction) -> GateResult:
        if isinstance(action, RestoreState):
            self.state = action.new_state
            return GateResult(ok=True, message="State restored.", mutated=True)

        if self.state.game_over:
            return GateResult(ok=False, error="The game has already ended.")

        match action:
            case MovePlayer(direction=direction):
                return self._move_player(direction)
            case TakeItem(item_id=item_id):
                return self._take_item(item_id)
            case DropItem(item_id=item_id):
                return self._drop_item(item_id)
            case PlayerGiveItem(item_id=item_id, npc_id=npc_id):
                return self._player_give_item(item_id, npc_id)
            case ConsumeItem(item_id=item_id):
                return self._consume_item(item_id)
            case StartConversation(npc_id=npc_id):
                return self._start_conversation(npc_id)
            case EndConversation(reason=reason):
                return self._end_conversation(reason)
            case AdvanceClock(turns=turns):
                return self._advance_clock(turns)
            case SetFlag(flag=flag, value=value):
                return self._set_flag(flag, value)
            case RevealFact(fact_id=fact_id):
                return self._reveal_fact(fact_id)
            case RevealItem(item_id=item_id):
                return self._reveal_item(item_id)
            case SpawnItem(item_id=item_id, owner_type=owner_type, owner_id=owner_id):
                return self._spawn_item(item_id, owner_type, owner_id)
            case MoveNpc(npc_id=npc_id, location_id=location_id):
                return self._move_npc(npc_id, location_id)
            case SetExitLock(location_id=location_id, direction=direction, locked=locked):
                return self._set_exit_lock(location_id, direction, locked)
            case MarkEventFired(event_id=event_id):
                return self._mark_event_fired(event_id)
            case EndGame(ending_id=ending_id, title=title, text=text, outcome=outcome):
                return self._end_game(ending_id, title, text, outcome)
            # NPC tools
            case NpcSay(npc_id=npc_id, text=text, is_stub=is_stub):
                return self._npc_say(npc_id, text, is_stub=is_stub)
            case NpcGiveItem(npc_id=npc_id, item_id=item_id):
                return self._npc_give_item(npc_id, item_id)
            case NpcTakeItem(npc_id=npc_id, item_id=item_id):
                return self._npc_take_item(npc_id, item_id)
            case NpcInspectItem(npc_id=npc_id, item_id=item_id):
                return self._npc_inspect_item(npc_id, item_id)
            case NpcUpdateMood(npc_id=npc_id, mood=mood):
                return self._npc_update_mood(npc_id, mood)
            case NpcUpdateTrust(npc_id=npc_id, delta=delta, reason=reason):
                return self._npc_update_trust(npc_id, delta, reason)
            case NpcMoveSelf(npc_id=npc_id, location_id=location_id):
                return self._npc_move_self(npc_id, location_id)
            case NpcRevealKnowledge(npc_id=npc_id, fact_id=fact_id):
                return self._npc_reveal_knowledge(npc_id, fact_id)
            case NpcRemember(npc_id=npc_id, content=content, importance=importance):
                return self._npc_remember(npc_id, content, importance)
            case NpcSetFlag(npc_id=npc_id, flag=flag, value=value):
                return self._npc_set_flag(npc_id, flag, value)
            case _:
                return GateResult(ok=False, error=f"Unsupported action: {type(action).__name__}")

    # --- Player / Engine handlers ---

    def _move_player(self, direction: str) -> GateResult:
        loc = self._locations.get(self.state.player_location)
        if loc is None:
            return GateResult(ok=False, error="Current location is invalid.")
        exit_def = loc.exits.get(direction)
        if exit_def is None:
            return GateResult(ok=False, error=f"There is no exit '{direction}' from here.")
        if self.state.is_exit_locked(loc.id, direction):
            msg = exit_def.locked_message or f"The way {direction} is locked."
            return GateResult(ok=False, error=sanitize_text(msg))
        if exit_def.to not in self._locations:
            return GateResult(ok=False, error=f"Destination '{exit_def.to}' does not exist.")
        self.state.player_location = exit_def.to
        self.state.active_npc_id = None
        return GateResult(
            ok=True, message=f"Moved to {self._locations[exit_def.to].name}.", mutated=True
        )

    def _take_item(self, item_id: str) -> GateResult:
        item = self._items.get(item_id)
        if item is None:
            return GateResult(ok=False, error=f"Unknown item '{item_id}'.")
        placement = self.state.item_locations.get(item_id)
        if (
            placement is None
            or placement.owner_type != "location"
            or placement.owner_id != self.state.player_location
            or self.state.item_hidden.get(item_id, False)
        ):
            return GateResult(ok=False, error=f"You don't see '{item.name}' here.")
        if not item.portable:
            return GateResult(ok=False, error=f"You can't take {item.name}.")
        self.state.item_locations[item_id] = ItemPlacement(owner_type="player", owner_id=None)
        return GateResult(
            ok=True,
            message=f"You take {sanitize_text(item.name, allow_newlines=False)}.",
            events=[
                NarrationEvent(text=f"You take {sanitize_text(item.name, allow_newlines=False)}.")
            ],
            mutated=True,
        )

    def _drop_item(self, item_id: str) -> GateResult:
        item = self._items.get(item_id)
        if item is None:
            return GateResult(ok=False, error=f"Unknown item '{item_id}'.")
        placement = self.state.item_locations.get(item_id)
        if placement is None or placement.owner_type != "player":
            return GateResult(ok=False, error=f"You aren't carrying {item.name}.")
        self.state.item_locations[item_id] = ItemPlacement(
            owner_type="location", owner_id=self.state.player_location
        )
        self.state.item_hidden[item_id] = False
        return GateResult(
            ok=True,
            message=f"You set down {sanitize_text(item.name, allow_newlines=False)}.",
            events=[
                NarrationEvent(
                    text=f"You set down {sanitize_text(item.name, allow_newlines=False)}."
                )
            ],
            mutated=True,
        )

    def _player_give_item(self, item_id: str, npc_id: str) -> GateResult:
        item = self._items.get(item_id)
        if item is None:
            return GateResult(ok=False, error=f"Unknown item '{item_id}'.")
        npc = self._npcs.get(npc_id)
        npc_state = self.state.npcs.get(npc_id)
        if npc is None or npc_state is None:
            return GateResult(ok=False, error=f"Unknown character '{npc_id}'.")
        if npc_state.location_id != self.state.player_location:
            return GateResult(ok=False, error=f"{npc.name} is not here.")
        placement = self.state.item_locations.get(item_id)
        if placement is None or placement.owner_type != "player":
            return GateResult(ok=False, error=f"You aren't carrying {item.name}.")
        self.state.item_locations[item_id] = ItemPlacement(owner_type="npc", owner_id=npc_id)
        msg = f"You hand {sanitize_text(item.name, allow_newlines=False)} to {sanitize_text(npc.name, allow_newlines=False)}."
        return GateResult(
            ok=True,
            message=msg,
            events=[NarrationEvent(text=msg)],
            mutated=True,
        )

    def _consume_item(self, item_id: str) -> GateResult:
        if item_id not in self._items:
            return GateResult(ok=False, error=f"Unknown item '{item_id}'.")
        self.state.item_locations[item_id] = ItemPlacement(owner_type="unplaced", owner_id=None)
        return GateResult(ok=True, mutated=True)

    def _start_conversation(self, npc_id: str) -> GateResult:
        npc = self._npcs.get(npc_id)
        npc_state = self.state.npcs.get(npc_id)
        if npc is None or npc_state is None:
            return GateResult(ok=False, error=f"Unknown character '{npc_id}'.")
        if npc_state.location_id != self.state.player_location:
            return GateResult(ok=False, error=f"{npc.name} is not here.")
        self.state.active_npc_id = npc_id
        return GateResult(
            ok=True,
            events=[
                ConversationEvent(
                    status="started",
                    npc_id=npc.id,
                    npc_name=sanitize_text(npc.name, allow_newlines=False),
                )
            ],
            mutated=True,
        )

    def _end_conversation(self, reason: str) -> GateResult:
        if self.state.active_npc_id is None:
            return GateResult(ok=False, error="You are not talking to anyone.")
        npc = self._npcs[self.state.active_npc_id]
        self.state.active_npc_id = None
        return GateResult(
            ok=True,
            events=[
                ConversationEvent(
                    status="ended",
                    npc_id=npc.id,
                    npc_name=sanitize_text(npc.name, allow_newlines=False),
                    reason=sanitize_text(reason, allow_newlines=False),
                )
            ],
            mutated=True,
        )

    def _advance_clock(self, turns: int) -> GateResult:
        if turns < 1:
            return GateResult(ok=False, error="turns must be >= 1.")
        self.state.turn += turns
        self.state.minutes_elapsed += turns * self.cartridge.config.clock.minutes_per_turn
        return GateResult(ok=True, mutated=True)

    def _set_flag(self, flag: str, value: bool) -> GateResult:
        if flag not in self.cartridge.flags:
            return GateResult(ok=False, error=f"Unknown flag '{flag}'.")
        self.state.flags[flag] = value
        return GateResult(ok=True, mutated=True)

    def _reveal_fact(self, fact_id: str) -> GateResult:
        fact = self._facts.get(fact_id)
        if fact is None:
            return GateResult(ok=False, error=f"Unknown fact '{fact_id}'.")
        if fact_id in self.state.revealed_facts:
            return GateResult(
                ok=True, message="Fact was already recorded in your notes.", mutated=False
            )
        self.state.revealed_facts.append(fact_id)
        summary = sanitize_text(fact.summary)
        return GateResult(
            ok=True,
            message=f"Recorded clue: {summary}",
            events=[ClueRevealedEvent(fact_id=fact_id, summary=summary)],
            mutated=True,
        )

    def _reveal_item(self, item_id: str) -> GateResult:
        item = self._items.get(item_id)
        if item is None:
            return GateResult(ok=False, error=f"Unknown item '{item_id}'.")
        was_hidden = self.state.item_hidden.get(item_id, False)
        self.state.item_hidden[item_id] = False
        return GateResult(ok=True, mutated=was_hidden)

    def _spawn_item(
        self,
        item_id: str,
        owner_type: Literal["location", "npc", "player"],
        owner_id: str | None,
    ) -> GateResult:
        if item_id not in self._items:
            return GateResult(ok=False, error=f"Unknown item '{item_id}'.")
        if owner_type == "location" and owner_id not in self._locations:
            return GateResult(ok=False, error=f"Unknown location '{owner_id}'.")
        if owner_type == "npc" and owner_id not in self._npcs:
            return GateResult(ok=False, error=f"Unknown NPC '{owner_id}'.")
        self.state.item_locations[item_id] = ItemPlacement(
            owner_type=owner_type,
            owner_id=owner_id if owner_type != "player" else None,
        )
        self.state.item_hidden[item_id] = False
        return GateResult(ok=True, mutated=True)

    def _move_npc(self, npc_id: str, location_id: str) -> GateResult:
        npc = self._npcs.get(npc_id)
        npc_state = self.state.npcs.get(npc_id)
        if npc is None or npc_state is None:
            return GateResult(ok=False, error=f"Unknown NPC '{npc_id}'.")
        if location_id not in self._locations:
            return GateResult(ok=False, error=f"Unknown location '{location_id}'.")
        old_loc = npc_state.location_id
        npc_state.location_id = location_id
        events: list[GameEvent] = []
        if self.state.active_npc_id == npc_id and location_id != self.state.player_location:
            self.state.active_npc_id = None
            events.append(
                ConversationEvent(
                    status="ended",
                    npc_id=npc.id,
                    npc_name=sanitize_text(npc.name, allow_newlines=False),
                    reason="departed",
                )
            )
        return GateResult(ok=True, events=events, mutated=(old_loc != location_id))

    def _set_exit_lock(self, location_id: str, direction: str, locked: bool) -> GateResult:
        loc = self._locations.get(location_id)
        if loc is None or direction not in loc.exits:
            return GateResult(ok=False, error=f"Unknown exit '{direction}' at '{location_id}'.")
        key = exit_key(location_id, direction)
        changed = self.state.exit_locks.get(key) != locked
        self.state.exit_locks[key] = locked
        return GateResult(ok=True, mutated=changed)

    def _mark_event_fired(self, event_id: str) -> GateResult:
        if event_id not in self.state.fired_events:
            self.state.fired_events.append(event_id)
            return GateResult(ok=True, mutated=True)
        return GateResult(ok=True, mutated=False)

    def _end_game(
        self,
        ending_id: str,
        title: str,
        text: str,
        outcome: Literal["victory", "defeat", "neutral"],
    ) -> GateResult:
        clean_title = sanitize_text(title, allow_newlines=False)
        clean_text = sanitize_text(text)
        self.state.game_over = True
        self.state.active_npc_id = None
        self.state.ending = EndingState(
            ending_id=ending_id,
            title=clean_title,
            text=clean_text,
            outcome=outcome,
        )
        return GateResult(
            ok=True,
            events=[
                EndingEvent(
                    ending_id=ending_id,
                    title=clean_title,
                    text=clean_text,
                    outcome=outcome,
                )
            ],
            mutated=True,
        )

    # --- NPC Tool handlers (strict policy + proximity checks) ---

    def _check_npc_tool(
        self,
        npc_id: str,
        tool_name: NpcToolName,
        *,
        require_proximity: bool = False,
        allow_stub_bypass: bool = False,
    ) -> str | None:
        npc = self._npcs.get(npc_id)
        npc_state = self.state.npcs.get(npc_id)
        if npc is None or npc_state is None:
            return f"Unknown NPC '{npc_id}'."
        if not allow_stub_bypass and tool_name not in npc.tool_policy.allowed_tools:
            return f"Tool '{tool_name}' is not permitted for {npc.name}."
        if require_proximity and npc_state.location_id != self.state.player_location:
            return f"You are no longer in the same room as the player, so '{tool_name}' cannot be used."
        return None

    def _npc_say(self, npc_id: str, text: str, *, is_stub: bool = False) -> GateResult:
        err = self._check_npc_tool(npc_id, "say", require_proximity=True, allow_stub_bypass=is_stub)
        if err:
            return GateResult(ok=False, error=err)
        cleaned = sanitize_text(text).strip()
        if not cleaned:
            return GateResult(ok=False, error="Dialogue text cannot be empty.")
        npc = self._npcs[npc_id]
        npc_state = self.state.npcs[npc_id]
        return GateResult(
            ok=True,
            events=[
                DialogueEvent(
                    npc_id=npc.id,
                    npc_name=sanitize_text(npc.name, allow_newlines=False),
                    text=cleaned,
                    mood=sanitize_text(npc_state.mood, allow_newlines=False),
                    is_stub=is_stub,
                )
            ],
            mutated=True,
        )

    def _npc_give_item(self, npc_id: str, item_id: str) -> GateResult:
        err = self._check_npc_tool(npc_id, "give_item", require_proximity=True)
        if err:
            return GateResult(ok=False, error=err)
        npc = self._npcs[npc_id]
        if item_id not in npc.tool_policy.allowed_items:
            return GateResult(
                ok=False, error=f"You are not permitted to transfer item [{item_id}]."
            )
        item = self._items.get(item_id)
        if item is None:
            return GateResult(ok=False, error=f"Unknown item [{item_id}].")
        placement = self.state.item_locations.get(item_id)
        if placement is None or placement.owner_type != "npc" or placement.owner_id != npc_id:
            return GateResult(ok=False, error=f"You are not currently holding [{item_id}].")
        self.state.item_locations[item_id] = ItemPlacement(owner_type="player", owner_id=None)
        self.state.item_hidden[item_id] = False
        msg = f"{sanitize_text(npc.name, allow_newlines=False)} hands you {sanitize_text(item.name, allow_newlines=False)}."
        return GateResult(
            ok=True,
            message=f"You handed [{item_id}] to the player.",
            events=[NarrationEvent(text=msg, style="event")],
            mutated=True,
        )

    def _npc_take_item(self, npc_id: str, item_id: str) -> GateResult:
        err = self._check_npc_tool(npc_id, "take_item", require_proximity=True)
        if err:
            return GateResult(ok=False, error=err)
        npc = self._npcs[npc_id]
        if item_id not in npc.tool_policy.allowed_items:
            return GateResult(ok=False, error=f"You are not permitted to take item [{item_id}].")
        item = self._items.get(item_id)
        if item is None:
            return GateResult(ok=False, error=f"Unknown item [{item_id}].")
        placement = self.state.item_locations.get(item_id)
        if placement is None or placement.owner_type != "player":
            return GateResult(ok=False, error=f"The player is not holding [{item_id}].")
        self.state.item_locations[item_id] = ItemPlacement(owner_type="npc", owner_id=npc_id)
        msg = f"{sanitize_text(npc.name, allow_newlines=False)} takes {sanitize_text(item.name, allow_newlines=False)} from you."
        return GateResult(
            ok=True,
            message=f"You took [{item_id}] from the player.",
            events=[NarrationEvent(text=msg, style="event")],
            mutated=True,
        )

    def _npc_inspect_item(self, npc_id: str, item_id: str) -> GateResult:
        err = self._check_npc_tool(npc_id, "inspect_item", require_proximity=False)
        if err:
            return GateResult(ok=False, error=err)
        npc = self._npcs[npc_id]
        npc_state = self.state.npcs[npc_id]
        if item_id not in npc.tool_policy.allowed_items:
            return GateResult(ok=False, error=f"You are not permitted to inspect item [{item_id}].")
        item = self._items.get(item_id)
        if item is None:
            return GateResult(ok=False, error=f"Unknown item [{item_id}].")
        placement = self.state.item_locations.get(item_id)
        if placement is None:
            return GateResult(ok=False, error=f"Item [{item_id}] is not accessible.")
        reachable = (
            (placement.owner_type == "npc" and placement.owner_id == npc_id)
            or (
                placement.owner_type == "player"
                and npc_state.location_id == self.state.player_location
            )
            or (
                placement.owner_type == "location"
                and placement.owner_id == npc_state.location_id
                and not self.state.item_hidden.get(item_id, False)
            )
        )
        if not reachable:
            return GateResult(ok=False, error=f"Item [{item_id}] is not within your reach.")
        detail = sanitize_text(item.examine_text or item.description)
        return GateResult(
            ok=True,
            message=detail,
            data={"item_id": item_id, "name": sanitize_text(item.name, allow_newlines=False)},
            mutated=False,
        )

    def _npc_update_mood(self, npc_id: str, mood: str) -> GateResult:
        err = self._check_npc_tool(npc_id, "update_mood", require_proximity=False)
        if err:
            return GateResult(ok=False, error=err)
        cleaned = sanitize_text(mood, allow_newlines=False).strip()
        if not cleaned:
            return GateResult(ok=False, error="Mood cannot be empty.")
        self.state.npcs[npc_id].mood = cleaned[:64]
        return GateResult(
            ok=True, message=f"Mood updated to '{self.state.npcs[npc_id].mood}'.", mutated=True
        )

    def _npc_update_trust(self, npc_id: str, delta: int, reason: str) -> GateResult:
        err = self._check_npc_tool(npc_id, "update_trust", require_proximity=False)
        if err:
            return GateResult(ok=False, error=err)
        cap = self.cartridge.config.max_trust_delta
        clamped_delta = max(-cap, min(cap, delta))
        npc_state = self.state.npcs[npc_id]
        old_trust = npc_state.trust
        npc_state.trust = max(0, min(100, old_trust + clamped_delta))
        return GateResult(
            ok=True,
            message=f"Trust changed from {old_trust} to {npc_state.trust}.",
            data={"trust": npc_state.trust},
            mutated=(npc_state.trust != old_trust),
        )

    def _npc_move_self(self, npc_id: str, location_id: str) -> GateResult:
        err = self._check_npc_tool(npc_id, "move_self", require_proximity=False)
        if err:
            return GateResult(ok=False, error=err)
        npc = self._npcs[npc_id]
        if location_id not in npc.tool_policy.allowed_locations:
            return GateResult(ok=False, error=f"You are not permitted to move to [{location_id}].")
        loc = self._locations.get(location_id)
        if loc is None:
            return GateResult(ok=False, error=f"Unknown location [{location_id}].")
        res = self._move_npc(npc_id, location_id)
        if res.ok and location_id != self.state.player_location:
            res.events.insert(
                0,
                NarrationEvent(
                    text=f"{sanitize_text(npc.name, allow_newlines=False)} leaves for {sanitize_text(loc.name, allow_newlines=False)}.",
                    style="event",
                ),
            )
        res.message = f"You moved to [{location_id}] ({loc.name})."
        return res

    def _npc_reveal_knowledge(self, npc_id: str, fact_id: str) -> GateResult:
        err = self._check_npc_tool(npc_id, "reveal_knowledge", require_proximity=True)
        if err:
            return GateResult(ok=False, error=err)
        npc = self._npcs[npc_id]
        if fact_id not in npc.tool_policy.allowed_facts:
            return GateResult(ok=False, error=f"You are not permitted to reveal fact [{fact_id}].")
        if fact_id not in npc.known_facts:
            return GateResult(ok=False, error=f"You do not know fact [{fact_id}].")
        return self._reveal_fact(fact_id)

    def _npc_remember(self, npc_id: str, content: str, importance: int) -> GateResult:
        err = self._check_npc_tool(npc_id, "remember", require_proximity=False)
        if err:
            return GateResult(ok=False, error=err)
        cleaned = sanitize_text(content, allow_newlines=False).strip()
        if not cleaned:
            return GateResult(ok=False, error="Memory content cannot be empty.")
        clamped_imp = max(1, min(10, importance))
        self.state.npcs[npc_id].memories.append(
            NpcMemory(content=cleaned[:300], importance=clamped_imp, turn=self.state.turn)
        )
        return GateResult(ok=True, message="Memory recorded.", mutated=True)

    def _npc_set_flag(self, npc_id: str, flag: str, value: bool) -> GateResult:
        err = self._check_npc_tool(npc_id, "set_flag", require_proximity=False)
        if err:
            return GateResult(ok=False, error=err)
        npc = self._npcs[npc_id]
        if flag not in npc.tool_policy.allowed_flags:
            return GateResult(ok=False, error=f"You are not permitted to change flag [{flag}].")
        return self._set_flag(flag, value)
