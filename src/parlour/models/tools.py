"""Pydantic v2 argument schemas for all NPC tools and OpenAI function-calling export."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from parlour.models.cartridge import NpcToolName


class ToolArgsModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SayArgs(ToolArgsModel):
    text: str = Field(
        min_length=1, max_length=2000, description="Dialogue spoken aloud to the player."
    )


class GiveItemArgs(ToolArgsModel):
    item_id: str = Field(
        min_length=1, description="Exact item ID (in brackets) to hand to the player."
    )


class TakeItemArgs(ToolArgsModel):
    item_id: str = Field(
        min_length=1, description="Exact item ID (in brackets) to accept from the player."
    )


class InspectItemArgs(ToolArgsModel):
    item_id: str = Field(
        min_length=1, description="Exact item ID (in brackets) to inspect closely."
    )


class UpdateMoodArgs(ToolArgsModel):
    mood: str = Field(
        min_length=1,
        max_length=64,
        description="New short emotional state (e.g. 'guarded', 'shaken').",
    )


class UpdateTrustArgs(ToolArgsModel):
    delta: int = Field(
        description="Signed change to trust (positive increases trust, negative decreases it)."
    )
    reason: str = Field(
        default="", max_length=200, description="Brief internal reason for the trust shift."
    )


class MoveSelfArgs(ToolArgsModel):
    location_id: str = Field(
        min_length=1, description="Exact location ID (in brackets) to move to."
    )


class RevealKnowledgeArgs(ToolArgsModel):
    fact_id: str = Field(
        min_length=1, description="Exact fact ID (in brackets) to formally reveal to the player."
    )


class RememberArgs(ToolArgsModel):
    content: str = Field(
        min_length=1, max_length=300, description="Concise fact or impression to remember."
    )
    importance: int = Field(
        default=5, ge=1, le=10, description="Importance from 1 (trivial) to 10 (critical)."
    )


class SetFlagArgs(ToolArgsModel):
    flag: str = Field(min_length=1, description="Exact flag ID (in brackets) to update.")
    value: bool = Field(default=True, description="Boolean value to set.")


TOOL_REGISTRY: dict[NpcToolName, tuple[type[ToolArgsModel], str]] = {
    "say": (SayArgs, "Speak aloud in character to the player."),
    "give_item": (GiveItemArgs, "Give an item you are carrying to the player."),
    "take_item": (TakeItemArgs, "Take an item the player is carrying."),
    "inspect_item": (InspectItemArgs, "Examine a visible or carried item for its details."),
    "update_mood": (UpdateMoodArgs, "Update your current emotional mood."),
    "update_trust": (UpdateTrustArgs, "Adjust your trust in the player by a small delta."),
    "move_self": (
        MoveSelfArgs,
        "Move yourself to an allowed location (ends the current conversation if you leave).",
    ),
    "reveal_knowledge": (
        RevealKnowledgeArgs,
        "Formally record an allowed fact into the player's clue notes.",
    ),
    "remember": (RememberArgs, "Store an important memory for future turns."),
    "set_flag": (SetFlagArgs, "Set an allowed story flag."),
}


def build_openai_tools(allowed_tools: list[NpcToolName]) -> list[dict[str, Any]]:
    """Build OpenAI-compatible function tool definitions for the NPC's exact allowed_tools."""
    tools: list[dict[str, Any]] = []
    seen: set[str] = set()
    for tool_name in allowed_tools:
        if tool_name in seen:
            continue
        seen.add(tool_name)
        schema_cls, description = TOOL_REGISTRY[tool_name]
        json_schema = schema_cls.model_json_schema()
        json_schema.pop("title", None)
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": tool_name,
                    "description": description,
                    "parameters": json_schema,
                },
            }
        )
    return tools
