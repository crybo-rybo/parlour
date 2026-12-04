"""Static cartridge schema models (Pydantic v2, extra='forbid')."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SLUG_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,63}$"
CLOCK_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")

NpcToolName = Literal[
    "say",
    "give_item",
    "take_item",
    "update_mood",
    "update_trust",
    "move_self",
    "reveal_knowledge",
    "remember",
    "set_flag",
    "inspect_item",
]

SCOPED_TOOLS: dict[str, str] = {
    "give_item": "allowed_items",
    "take_item": "allowed_items",
    "inspect_item": "allowed_items",
    "reveal_knowledge": "allowed_facts",
    "set_flag": "allowed_flags",
    "move_self": "allowed_locations",
}


def parse_clock_minutes(hhmm: str) -> int:
    """Convert 'HH:MM' to minutes since midnight."""
    m = CLOCK_RE.match(hhmm)
    if not m:
        raise ValueError(f"Invalid clock time {hhmm!r}: expected 24h HH:MM")
    return int(m.group(1)) * 60 + int(m.group(2))


def format_clock_minutes(total_minutes: int) -> str:
    """Format total minutes (wrapping 24h) as 'HH:MM'."""
    wrapped = total_minutes % (24 * 60)
    hours, minutes = divmod(wrapped, 60)
    return f"{hours:02d}:{minutes:02d}"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ClockPhase(StrictModel):
    name: str = Field(min_length=1, max_length=64)
    start: str = Field(description="24h HH:MM when this phase begins.")

    @field_validator("start")
    @classmethod
    def _validate_start(cls, v: str) -> str:
        parse_clock_minutes(v)
        return v


class ClockConfig(StrictModel):
    start: str = Field(default="20:00", description="Initial 24h HH:MM clock time.")
    minutes_per_turn: int = Field(default=5, ge=1, le=240)
    phases: list[ClockPhase] = Field(default_factory=list)

    @field_validator("start")
    @classmethod
    def _validate_start(cls, v: str) -> str:
        parse_clock_minutes(v)
        return v

    def format_time(self, minutes_elapsed: int) -> str:
        return format_clock_minutes(parse_clock_minutes(self.start) + minutes_elapsed)

    def current_phase(self, minutes_elapsed: int) -> str | None:
        if not self.phases:
            return None
        start_base = parse_clock_minutes(self.start)
        current_mod = (start_base + minutes_elapsed) % (24 * 60)
        # Order phases relative to clock.start so midnight wrap-around works cleanly.
        ordered = sorted(
            self.phases,
            key=lambda p: (parse_clock_minutes(p.start) - start_base) % (24 * 60),
        )
        cur_rel = (current_mod - start_base) % (24 * 60)
        active: str | None = ordered[0].name
        for phase in ordered:
            p_rel = (parse_clock_minutes(phase.start) - start_base) % (24 * 60)
            if p_rel <= cur_rel:
                active = phase.name
        return active


class GameConfig(StrictModel):
    start_location: str = Field(pattern=SLUG_PATTERN)
    clock: ClockConfig = Field(default_factory=ClockConfig)
    max_turns: int | None = Field(default=None, ge=1)
    player_name: str = Field(default="Investigator", min_length=1, max_length=64)
    max_trust_delta: int = Field(default=20, ge=1, le=100)


class ExitDef(StrictModel):
    to: str = Field(pattern=SLUG_PATTERN)
    description: str = ""
    locked: bool = False
    key_item: str | None = Field(default=None, pattern=SLUG_PATTERN)
    locked_message: str = ""


class LocationDef(StrictModel):
    id: str = Field(pattern=SLUG_PATTERN)
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1)
    exits: dict[str, ExitDef] = Field(default_factory=dict)
    details: dict[str, str] = Field(
        default_factory=dict,
        description="Non-portable room details the player can examine.",
    )


class ExitRef(StrictModel):
    location_id: str = Field(pattern=SLUG_PATTERN)
    direction: str = Field(min_length=1, max_length=64)


class ItemUseDef(StrictModel):
    target: str = Field(
        min_length=1,
        description="Item ID, NPC ID, room detail name, or exit direction this item can be used on.",
    )
    message: str = Field(min_length=1)
    required_location: str | None = Field(default=None, pattern=SLUG_PATTERN)
    required_flags: dict[str, bool] = Field(default_factory=dict)
    set_flags: dict[str, bool] = Field(default_factory=dict)
    reveal_items: list[str] = Field(default_factory=list)
    reveal_facts: list[str] = Field(default_factory=list)
    unlock_exits: list[ExitRef] = Field(default_factory=list)
    consume_item: bool = False


class ItemDef(StrictModel):
    id: str = Field(pattern=SLUG_PATTERN)
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1)
    examine_text: str | None = None
    owner_type: Literal["location", "npc", "player", "unplaced"] = "location"
    owner_id: str | None = Field(default=None, pattern=SLUG_PATTERN)
    portable: bool = True
    hidden: bool = False
    use_targets: list[ItemUseDef] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_owner(self) -> ItemDef:
        if self.owner_type in ("location", "npc") and not self.owner_id:
            raise ValueError(
                f"Item {self.id!r} with owner_type={self.owner_type!r} requires owner_id"
            )
        if self.owner_type in ("player", "unplaced") and self.owner_id is not None:
            raise ValueError(
                f"Item {self.id!r} with owner_type={self.owner_type!r} must not set owner_id"
            )
        return self


class ToolPolicy(StrictModel):
    allowed_tools: list[NpcToolName] = Field(default_factory=lambda: ["say"])
    allowed_items: list[str] = Field(default_factory=list)
    allowed_facts: list[str] = Field(default_factory=list)
    allowed_flags: list[str] = Field(default_factory=list)
    allowed_locations: list[str] = Field(default_factory=list)


class NpcDef(StrictModel):
    id: str = Field(pattern=SLUG_PATTERN)
    name: str = Field(min_length=1, max_length=120)
    role: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1)
    start_location: str = Field(pattern=SLUG_PATTERN)
    personality: str = Field(min_length=1)
    backstory: str = Field(min_length=1)
    goals: list[str] = Field(min_length=1)
    speech_style: str = ""
    mood: str = Field(default="composed", min_length=1, max_length=64)
    trust: int = Field(default=30, ge=0, le=100)
    secret: str | None = None
    trust_reveal_threshold: int = Field(default=70, ge=0, le=100)
    known_facts: list[str] = Field(default_factory=list)
    stub_responses: list[str] = Field(default_factory=list)
    tool_policy: ToolPolicy = Field(default_factory=ToolPolicy)


class FactDef(StrictModel):
    id: str = Field(pattern=SLUG_PATTERN)
    summary: str = Field(min_length=1)
    detail: str = ""


# --- Event Conditions (discriminated union) ---


class ClockIsCondition(StrictModel):
    type: Literal["clock_is"] = "clock_is"
    value: str = Field(min_length=1, description="24h HH:MM time or named clock phase.")


class PlayerAtCondition(StrictModel):
    type: Literal["player_at"] = "player_at"
    location_id: str = Field(pattern=SLUG_PATTERN)


class FlagSetCondition(StrictModel):
    type: Literal["flag_set"] = "flag_set"
    flag: str = Field(pattern=SLUG_PATTERN)
    value: bool = True


class FactRevealedCondition(StrictModel):
    type: Literal["fact_revealed"] = "fact_revealed"
    fact_id: str = Field(pattern=SLUG_PATTERN)
    value: bool = True


class NpcTrustGeCondition(StrictModel):
    type: Literal["npc_trust_ge"] = "npc_trust_ge"
    npc_id: str = Field(pattern=SLUG_PATTERN)
    value: int = Field(ge=0, le=100)


class NpcAtCondition(StrictModel):
    type: Literal["npc_at"] = "npc_at"
    npc_id: str = Field(pattern=SLUG_PATTERN)
    location_id: str = Field(pattern=SLUG_PATTERN)


class ItemInPlayerInvCondition(StrictModel):
    type: Literal["item_in_player_inv"] = "item_in_player_inv"
    item_id: str = Field(pattern=SLUG_PATTERN)
    value: bool = True


class TurnGeCondition(StrictModel):
    type: Literal["turn_ge"] = "turn_ge"
    value: int = Field(ge=0)


EventCondition = Annotated[
    ClockIsCondition
    | PlayerAtCondition
    | FlagSetCondition
    | FactRevealedCondition
    | NpcTrustGeCondition
    | NpcAtCondition
    | ItemInPlayerInvCondition
    | TurnGeCondition,
    Field(discriminator="type"),
]


# --- Event Actions (discriminated union) ---


class NarrateAction(StrictModel):
    type: Literal["narrate"] = "narrate"
    text: str = Field(min_length=1)


class SetFlagAction(StrictModel):
    type: Literal["set_flag"] = "set_flag"
    flag: str = Field(pattern=SLUG_PATTERN)
    value: bool = True


class MoveNpcAction(StrictModel):
    type: Literal["move_npc"] = "move_npc"
    npc_id: str = Field(pattern=SLUG_PATTERN)
    location_id: str = Field(pattern=SLUG_PATTERN)


class SpawnItemAction(StrictModel):
    type: Literal["spawn_item"] = "spawn_item"
    item_id: str = Field(pattern=SLUG_PATTERN)
    owner_type: Literal["location", "npc", "player"] = "location"
    owner_id: str | None = Field(default=None, pattern=SLUG_PATTERN)

    @model_validator(mode="after")
    def _validate_owner(self) -> SpawnItemAction:
        if self.owner_type in ("location", "npc") and not self.owner_id:
            raise ValueError(f"spawn_item for {self.item_id!r} requires owner_id")
        if self.owner_type == "player" and self.owner_id is not None:
            raise ValueError(
                f"spawn_item for {self.item_id!r} with owner_type='player' forbids owner_id"
            )
        return self


class RevealItemAction(StrictModel):
    type: Literal["reveal_item"] = "reveal_item"
    item_id: str = Field(pattern=SLUG_PATTERN)


class UnlockExitAction(StrictModel):
    type: Literal["unlock_exit"] = "unlock_exit"
    location_id: str = Field(pattern=SLUG_PATTERN)
    direction: str = Field(min_length=1, max_length=64)


class LockExitAction(StrictModel):
    type: Literal["lock_exit"] = "lock_exit"
    location_id: str = Field(pattern=SLUG_PATTERN)
    direction: str = Field(min_length=1, max_length=64)


class EndGameAction(StrictModel):
    type: Literal["end_game"] = "end_game"
    ending_id: str = Field(pattern=SLUG_PATTERN)
    title: str = Field(min_length=1, max_length=120)
    text: str = Field(min_length=1)
    outcome: Literal["victory", "defeat", "neutral"] = "neutral"


EventAction = Annotated[
    NarrateAction
    | SetFlagAction
    | MoveNpcAction
    | SpawnItemAction
    | RevealItemAction
    | UnlockExitAction
    | LockExitAction
    | EndGameAction,
    Field(discriminator="type"),
]


class EventDef(StrictModel):
    id: str = Field(pattern=SLUG_PATTERN)
    once: bool = True
    conditions: list[EventCondition] = Field(min_length=1)
    actions: list[EventAction] = Field(min_length=1)


class Cartridge(StrictModel):
    schema_version: Literal[1] = 1
    id: str = Field(pattern=SLUG_PATTERN)
    title: str = Field(min_length=1, max_length=120)
    author: str = ""
    version: str = Field(default="0.1.0", min_length=1, max_length=32)
    synopsis: str = ""
    intro: str = Field(min_length=1)
    config: GameConfig
    locations: list[LocationDef] = Field(min_length=1)
    items: list[ItemDef] = Field(default_factory=list)
    npcs: list[NpcDef] = Field(default_factory=list)
    facts: list[FactDef] = Field(default_factory=list)
    flags: dict[str, bool] = Field(default_factory=dict)
    events: list[EventDef] = Field(default_factory=list)

    def location_map(self) -> dict[str, LocationDef]:
        return {loc.id: loc for loc in self.locations}

    def item_map(self) -> dict[str, ItemDef]:
        return {item.id: item for item in self.items}

    def npc_map(self) -> dict[str, NpcDef]:
        return {npc.id: npc for npc in self.npcs}

    def fact_map(self) -> dict[str, FactDef]:
        return {fact.id: fact for fact in self.facts}

    def event_map(self) -> dict[str, EventDef]:
        return {event.id: event for event in self.events}


def resolve_cartridge_file(path: str | Path) -> Path:
    """Resolve a cartridge path (either a .json file or a directory containing cartridge.json)."""
    p = Path(path).expanduser().resolve()
    if p.is_dir():
        candidate = p / "cartridge.json"
        if not candidate.is_file():
            raise FileNotFoundError(f"Directory {p} does not contain cartridge.json")
        return candidate
    if not p.is_file():
        raise FileNotFoundError(f"Cartridge file not found: {p}")
    return p


def load_cartridge(path: str | Path) -> Cartridge:
    """Load and parse a Cartridge from a JSON file or directory."""
    file_path = resolve_cartridge_file(path)
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    return Cartridge.model_validate(raw)
