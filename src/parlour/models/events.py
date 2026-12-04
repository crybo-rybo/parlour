"""Typed output events emitted by the game engine for CLI and headless JSON modes."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


class EventModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExitSummary(EventModel):
    direction: str
    to_id: str
    to_name: str
    locked: bool = False
    description: str = ""


class ItemSummary(EventModel):
    id: str
    name: str
    description: str = ""


class NpcSummary(EventModel):
    id: str
    name: str
    role: str
    mood: str


class FactSummary(EventModel):
    id: str
    summary: str


class RoomEvent(EventModel):
    type: Literal["room"] = "room"
    location_id: str
    name: str
    description: str
    clock: str
    phase: str | None = None
    turn: int
    exits: list[ExitSummary] = Field(default_factory=list)
    items: list[ItemSummary] = Field(default_factory=list)
    npcs: list[NpcSummary] = Field(default_factory=list)


class NarrationEvent(EventModel):
    type: Literal["narration"] = "narration"
    text: str
    style: Literal["normal", "intro", "event", "system", "hint", "error"] = "normal"


class DialogueEvent(EventModel):
    type: Literal["dialogue"] = "dialogue"
    npc_id: str
    npc_name: str
    text: str
    mood: str
    is_stub: bool = False


class ClueRevealedEvent(EventModel):
    type: Literal["clue_revealed"] = "clue_revealed"
    fact_id: str
    summary: str


class InventoryEvent(EventModel):
    type: Literal["inventory"] = "inventory"
    items: list[ItemSummary] = Field(default_factory=list)


class NotesEvent(EventModel):
    type: Literal["notes"] = "notes"
    facts: list[FactSummary] = Field(default_factory=list)


class ConversationEvent(EventModel):
    type: Literal["conversation"] = "conversation"
    status: Literal["started", "ended"]
    npc_id: str
    npc_name: str
    reason: str = ""


class StatusEvent(EventModel):
    type: Literal["status"] = "status"
    location_id: str
    location_name: str
    clock: str
    phase: str | None = None
    turn: int
    active_npc_id: str | None = None
    active_npc_name: str | None = None
    game_over: bool = False


class EndingEvent(EventModel):
    type: Literal["ending"] = "ending"
    ending_id: str
    title: str
    text: str
    outcome: Literal["victory", "defeat", "neutral"]


class QuitEvent(EventModel):
    type: Literal["quit"] = "quit"


GameEvent = Annotated[
    RoomEvent
    | NarrationEvent
    | DialogueEvent
    | ClueRevealedEvent
    | InventoryEvent
    | NotesEvent
    | ConversationEvent
    | StatusEvent
    | EndingEvent
    | QuitEvent,
    Field(discriminator="type"),
]
