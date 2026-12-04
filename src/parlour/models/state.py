"""Mutable runtime world state and save file models."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from parlour.models.cartridge import Cartridge


class StrictStateModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ItemPlacement(StrictStateModel):
    """Single source of truth for where an item currently resides."""

    owner_type: Literal["location", "npc", "player", "unplaced"]
    owner_id: str | None = None


class NpcMemory(StrictStateModel):
    content: str
    importance: int = Field(ge=1, le=10)
    turn: int = Field(ge=0)


class NpcRuntimeState(StrictStateModel):
    location_id: str
    mood: str
    trust: int = Field(ge=0, le=100)
    memories: list[NpcMemory] = Field(default_factory=list)


class ChatMessage(StrictStateModel):
    """Stored NPC conversation message (stripped of ephemeral [Context] blocks)."""

    role: Literal["user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    name: str | None = None


class EndingState(StrictStateModel):
    ending_id: str
    title: str
    text: str
    outcome: Literal["victory", "defeat", "neutral"]


class WorldState(StrictStateModel):
    """All mutable runtime state. Static lore & prompts always come from Cartridge."""

    turn: int = 0
    minutes_elapsed: int = 0
    player_location: str
    active_npc_id: str | None = None
    # Single source of truth for item ownership: item_id -> ItemPlacement.
    item_locations: dict[str, ItemPlacement] = Field(default_factory=dict)
    item_hidden: dict[str, bool] = Field(default_factory=dict)
    # Keyed by "<location_id>:<direction>" -> locked bool.
    exit_locks: dict[str, bool] = Field(default_factory=dict)
    flags: dict[str, bool] = Field(default_factory=dict)
    revealed_facts: list[str] = Field(default_factory=list)
    fired_events: list[str] = Field(default_factory=list)
    npcs: dict[str, NpcRuntimeState] = Field(default_factory=dict)
    npc_histories: dict[str, list[ChatMessage]] = Field(default_factory=dict)
    stub_turn_counts: dict[str, int] = Field(default_factory=dict)
    game_over: bool = False
    ending: EndingState | None = None

    @classmethod
    def from_cartridge(cls, cartridge: Cartridge) -> WorldState:
        item_locations: dict[str, ItemPlacement] = {}
        item_hidden: dict[str, bool] = {}
        for item in cartridge.items:
            item_locations[item.id] = ItemPlacement(
                owner_type=item.owner_type,
                owner_id=item.owner_id,
            )
            item_hidden[item.id] = item.hidden

        exit_locks: dict[str, bool] = {}
        for loc in cartridge.locations:
            for direction, exit_def in loc.exits.items():
                exit_locks[exit_key(loc.id, direction)] = exit_def.locked

        npcs: dict[str, NpcRuntimeState] = {}
        npc_histories: dict[str, list[ChatMessage]] = {}
        for npc in cartridge.npcs:
            npcs[npc.id] = NpcRuntimeState(
                location_id=npc.start_location,
                mood=npc.mood,
                trust=npc.trust,
            )
            npc_histories[npc.id] = []

        return cls(
            player_location=cartridge.config.start_location,
            item_locations=item_locations,
            item_hidden=item_hidden,
            exit_locks=exit_locks,
            flags=dict(cartridge.flags),
            npcs=npcs,
            npc_histories=npc_histories,
        )

    def items_in_location(self, location_id: str, *, include_hidden: bool = False) -> list[str]:
        result: list[str] = []
        for item_id, placement in self.item_locations.items():
            if placement.owner_type == "location" and placement.owner_id == location_id:
                if include_hidden or not self.item_hidden.get(item_id, False):
                    result.append(item_id)
        return result

    def items_held_by_player(self) -> list[str]:
        return [
            item_id
            for item_id, placement in self.item_locations.items()
            if placement.owner_type == "player"
        ]

    def items_held_by_npc(self, npc_id: str) -> list[str]:
        return [
            item_id
            for item_id, placement in self.item_locations.items()
            if placement.owner_type == "npc" and placement.owner_id == npc_id
        ]

    def npcs_in_location(self, location_id: str) -> list[str]:
        return [
            npc_id
            for npc_id, npc_state in self.npcs.items()
            if npc_state.location_id == location_id
        ]

    def is_exit_locked(self, location_id: str, direction: str) -> bool:
        return self.exit_locks.get(exit_key(location_id, direction), False)


def exit_key(location_id: str, direction: str) -> str:
    return f"{location_id}:{direction}"


class SaveFile(StrictStateModel):
    save_version: Literal[1] = 1
    cartridge_id: str
    cartridge_version: str
    saved_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    state: WorldState
