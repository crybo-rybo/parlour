"""Pydantic v2 argument schemas for all NPC tools and OpenAI function-calling export."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from parlour.models.cartridge import SCOPED_TOOLS, NpcToolName, ToolPolicy


class ToolArgsModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SayArgs(ToolArgsModel):
    text: str = Field(
        min_length=1, max_length=2000, description="Dialogue spoken aloud to the player."
    )


class GiveItemArgs(ToolArgsModel):
    item_id: str = Field(
        min_length=1,
        description="Bare item ID (without brackets) to hand to the player.",
    )


class TakeItemArgs(ToolArgsModel):
    item_id: str = Field(
        min_length=1,
        description="Bare item ID (without brackets) to accept from the player.",
    )


class InspectItemArgs(ToolArgsModel):
    item_id: str = Field(
        min_length=1,
        description="Bare item ID (without brackets) to inspect closely.",
    )


class UpdateMoodArgs(ToolArgsModel):
    mood: str = Field(
        min_length=1,
        max_length=64,
        description="New short emotional state (e.g. 'guarded', 'shaken', 'relieved').",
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
        min_length=1,
        description="Bare location ID (without brackets) to move to.",
    )


class RevealKnowledgeArgs(ToolArgsModel):
    fact_id: str = Field(
        min_length=1,
        description="Bare fact ID (without brackets) to record into the player's case notes.",
    )


class RememberArgs(ToolArgsModel):
    content: str = Field(
        min_length=1, max_length=300, description="Concise fact or impression to remember."
    )
    importance: int = Field(
        default=5, ge=1, le=10, description="Importance from 1 (trivial) to 10 (critical)."
    )


class SetFlagArgs(ToolArgsModel):
    flag: str = Field(
        min_length=1,
        description="Bare flag ID (without brackets) to update.",
    )
    value: bool = Field(default=True, description="Boolean value to set.")


TOOL_REGISTRY: dict[NpcToolName, tuple[type[ToolArgsModel], str]] = {
    "say": (SayArgs, "Speak aloud in character to the player."),
    "give_item": (GiveItemArgs, "Give an item you are carrying to the player."),
    "take_item": (TakeItemArgs, "Take an item the player is carrying."),
    "inspect_item": (InspectItemArgs, "Examine a visible or carried item for its details."),
    "update_mood": (UpdateMoodArgs, "Update your current emotional mood."),
    "update_trust": (UpdateTrustArgs, "Adjust your trust in the player by a small signed delta."),
    "move_self": (
        MoveSelfArgs,
        "Move yourself to an allowed location (ends the current conversation if you leave).",
    ),
    "reveal_knowledge": (
        RevealKnowledgeArgs,
        "Formally record an allowed fact into the player's clue notes when you share it.",
    ),
    "remember": (RememberArgs, "Store an important memory for future turns."),
    "set_flag": (SetFlagArgs, "Set an allowed story flag."),
}

_SCOPED_PARAM_FIELD: dict[str, str] = {
    "give_item": "item_id",
    "take_item": "item_id",
    "inspect_item": "item_id",
    "reveal_knowledge": "fact_id",
    "set_flag": "flag",
    "move_self": "location_id",
}


def build_openai_tools(
    allowed_tools: list[NpcToolName],
    *,
    tool_policy: ToolPolicy | None = None,
    max_trust_delta: int | None = None,
) -> list[dict[str, Any]]:
    """Build OpenAI-compatible function tool definitions scoped to this NPC's exact policy.

    When `tool_policy` is provided:
    - Injects JSON Schema `enum` constraints for every scoped tool parameter so models
      cannot guess invalid IDs or wrap IDs in stray brackets.
    - Omits scoped tools whose allow-list is empty (fail-closed at both registration & gate).
    """
    tools: list[dict[str, Any]] = []
    seen: set[str] = set()
    for tool_name in allowed_tools:
        if tool_name in seen:
            continue
        seen.add(tool_name)

        scope_attr = SCOPED_TOOLS.get(tool_name)
        allowed_values: list[str] | None = None
        if tool_policy is not None and scope_attr is not None:
            allowed_values = list(getattr(tool_policy, scope_attr))
            if not allowed_values:
                # Fail-closed: don't even expose a scoped tool with an empty allow-list.
                continue

        schema_cls, description = TOOL_REGISTRY[tool_name]
        json_schema = schema_cls.model_json_schema()
        json_schema.pop("title", None)

        props = json_schema.get("properties", {})
        if allowed_values is not None and tool_name in _SCOPED_PARAM_FIELD:
            field_name = _SCOPED_PARAM_FIELD[tool_name]
            if field_name in props:
                props[field_name]["enum"] = allowed_values

        if tool_name == "update_trust" and max_trust_delta is not None and "delta" in props:
            props["delta"]["minimum"] = -max_trust_delta
            props["delta"]["maximum"] = max_trust_delta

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
