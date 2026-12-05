"""Static system prompt builder, ephemeral [Context] renderer, and deterministic token budgeting."""

from __future__ import annotations

import json
import re
from typing import Any

from parlour.engine import PlayerInteraction
from parlour.models.cartridge import Cartridge, NpcDef
from parlour.models.state import ChatMessage, WorldState

CONTEXT_START = "[Context]"
CONTEXT_END = "[/Context]"
_CONTEXT_BLOCK_RE = re.compile(
    r"\[Context\].*?\[/Context\]\s*",
    flags=re.DOTALL,
)


def without_turn_context(content: str) -> str:
    """Strip any ephemeral [Context]...[/Context] prefix from a user message."""
    return _CONTEXT_BLOCK_RE.sub("", content).strip()


def build_system_prompt(cartridge: Cartridge, npc: NpcDef) -> str:
    """Build the static NPC system prompt from cartridge data (never saved to disk)."""
    fact_map = cartridge.fact_map()
    item_map = cartridge.item_map()
    loc_map = cartridge.location_map()
    tp = npc.tool_policy

    revealable = [fid for fid in npc.known_facts if fid in tp.allowed_facts and fid in fact_map]
    private = [fid for fid in npc.known_facts if fid not in tp.allowed_facts and fid in fact_map]

    lines: list[str] = [
        f"You are {npc.name}, {npc.role} in '{cartridge.title}'.",
        f"You are speaking directly with {cartridge.config.player_name} (never confuse them with other characters).",
        "",
        "## Character",
        f"- Personality: {npc.personality}",
        f"- Backstory: {npc.backstory}",
    ]
    if npc.speech_style:
        lines.append(f"- Speech style: {npc.speech_style}")
    lines.append("- Goals:")
    for goal in npc.goals:
        lines.append(f"  - {goal}")

    lines.append("")
    lines.append("## Knowledge")
    if revealable:
        lines.append(
            "Facts you know and can formally record with `reveal_knowledge` "
            '(pass the bare ID string WITHOUT square brackets, e.g. `"fact_id"`):'
        )
        for fid in revealable:
            f = fact_map[fid]
            detail = f" — {f.detail}" if f.detail else ""
            lines.append(f"  - [{fid}] {f.summary}{detail}")
    else:
        lines.append("You have no facts you are permitted to formally record via reveal_knowledge.")

    if private:
        lines.append("Private knowledge (you know this, but NEVER call reveal_knowledge on these):")
        for fid in private:
            f = fact_map[fid]
            detail = f" — {f.detail}" if f.detail else ""
            lines.append(f"  - {f.summary}{detail}")

    scope_lines: list[str] = []
    if tp.allowed_items:
        items_str = ", ".join(
            f"[{iid}] {item_map[iid].name}" for iid in tp.allowed_items if iid in item_map
        )
        scope_lines.append(f"- Allowed items: {items_str}")
    if tp.allowed_facts:
        scope_lines.append(f"- Allowed facts: {', '.join(f'[{fid}]' for fid in tp.allowed_facts)}")
    if tp.allowed_flags:
        scope_lines.append(f"- Allowed flags: {', '.join(f'[{fl}]' for fl in tp.allowed_flags)}")
    if tp.allowed_locations:
        locs_str = ", ".join(
            f"[{lid}] {loc_map[lid].name}" for lid in tp.allowed_locations if lid in loc_map
        )
        scope_lines.append(f"- Allowed locations: {locs_str}")
    if scope_lines:
        lines.append("")
        lines.append("## Allowed Tool Scopes (pass bare IDs without brackets)")
        lines.extend(scope_lines)

    rules = [
        "",
        "## Rules",
        "- Stay strictly in character. Speak concisely (1–4 sentences unless pressed).",
        "- Never invent new physical items, locations, or formal facts not authored above.",
        "- Use your function-calling tools for speech (`say`) and state changes. You may call `say` and state tools in the same turn; once `say` succeeds, end your turn without speaking again.",
        "- Never write function names, commands, or JSON inside your spoken dialogue.",
        "- When calling any tool that takes an ID (`fact_id`, `item_id`, `flag`, `location_id`), pass ONLY the bare ID string without square brackets.",
    ]
    if "reveal_knowledge" in tp.allowed_tools and revealable:
        rules.append(
            "- IMPORTANT: Whenever you share or confirm one of your revealable facts in dialogue, you MUST also call `reveal_knowledge` with its bare `fact_id` in that same turn so it is recorded in the player's case notes (skip facts already listed under 'Facts already revealed to player')."
        )
    if "update_trust" in tp.allowed_tools:
        rules.append(
            "- Call `update_trust` whenever the player's reassurance, empathy, solid evidence, or rudeness/accusations meaningfully shifts your trust (e.g. +10 to +15 for strong evidence or rapport, -10 for hostility)."
        )
    if "update_mood" in tp.allowed_tools:
        rules.append(
            "- Call `update_mood` when your emotional state noticeably shifts (e.g. anxious -> relieved, guarded -> alarmed)."
        )
    if "set_flag" in tp.allowed_tools and tp.allowed_flags:
        rules.append(
            "- Call `set_flag` when the player satisfies the narrative condition for one of your allowed flags."
        )
    rules.extend(
        [
            "- Only reveal sensitive facts or your secret when earned by persuasion, evidence, or trust.",
            "- If a tool returns `{ok: false, error: ...}`, adapt gracefully in character.",
        ]
    )
    lines.extend(rules)
    return "\n".join(lines)


def build_turn_context(
    cartridge: Cartridge,
    state: WorldState,
    npc: NpcDef,
    *,
    memory_budget_chars: int = 1200,
    context_budget_chars: int = 3600,
) -> str:
    """Build ephemeral per-turn [Context] block (stripped before saving or next turn)."""
    loc_map = cartridge.location_map()
    item_map = cartridge.item_map()
    npc_map = cartridge.npc_map()
    fact_map = cartridge.fact_map()
    npc_state = state.npcs[npc.id]

    clock_cfg = cartridge.config.clock
    clock_str = clock_cfg.format_time(state.minutes_elapsed)
    phase = clock_cfg.current_phase(state.minutes_elapsed)
    phase_str = f" ({phase})" if phase else ""
    cur_loc = loc_map[npc_state.location_id]

    sections: list[str] = [
        f"Time: {clock_str}{phase_str} | Turn: {state.turn}",
        f"Location: [{cur_loc.id}] {cur_loc.name}",
        f"Mood: {npc_state.mood} | Trust in player: {npc_state.trust}/100",
    ]

    # Inject secret ONLY when trust meets or exceeds threshold.
    if npc.secret and npc_state.trust >= npc.trust_reveal_threshold:
        sections.append(f"Unlocked Secret (trust threshold reached): {npc.secret}")

    npc_items = state.items_held_by_npc(npc.id)
    if npc_items:
        sections.append(
            "Your inventory: "
            + ", ".join(f"[{iid}] {item_map[iid].name}" for iid in npc_items if iid in item_map)
        )
    else:
        sections.append("Your inventory: none")

    player_items = state.items_held_by_player()
    if player_items:
        sections.append(
            "Player's visible belongings: "
            + ", ".join(f"[{iid}] {item_map[iid].name}" for iid in player_items if iid in item_map)
        )

    other_npcs = [nid for nid in state.npcs_in_location(cur_loc.id) if nid != npc.id]
    if other_npcs:
        sections.append(
            "Others present: "
            + ", ".join(f"[{nid}] {npc_map[nid].name}" for nid in other_npcs if nid in npc_map)
        )

    visible_items = state.items_in_location(cur_loc.id)
    if visible_items:
        sections.append(
            "Visible items in room: "
            + ", ".join(f"[{iid}] {item_map[iid].name}" for iid in visible_items if iid in item_map)
        )

    if state.revealed_facts:
        sections.append(
            "Facts already revealed to player: "
            + "; ".join(
                f"[{fid}] {fact_map[fid].summary}"
                for fid in state.revealed_facts
                if fid in fact_map
            )
        )

    # Relevant flags: allowed_flags first, then any active True flags.
    relevant_flags: list[str] = []
    seen_flags: set[str] = set()
    for fl in npc.tool_policy.allowed_flags:
        if fl in state.flags and fl not in seen_flags:
            relevant_flags.append(f"[{fl}]={str(state.flags[fl]).lower()}")
            seen_flags.add(fl)
    for fl, val in sorted(state.flags.items()):
        if val and fl not in seen_flags:
            relevant_flags.append(f"[{fl}]=true")
            seen_flags.add(fl)
    if relevant_flags:
        sections.append("Relevant flags: " + ", ".join(relevant_flags))

    # Memories: highest-importance first, newest turn tie-break, drop whole entries within budget.
    if npc_state.memories:
        ranked = sorted(npc_state.memories, key=lambda m: (-m.importance, -m.turn))
        mem_lines: list[str] = []
        used_chars = 0
        for mem in ranked:
            entry = f"  - (imp {mem.importance}, turn {mem.turn}) {mem.content}"
            if used_chars + len(entry) + 1 > memory_budget_chars:
                continue
            mem_lines.append(entry)
            used_chars += len(entry) + 1
        if mem_lines:
            sections.append("Memories:\n" + "\n".join(mem_lines))

    # Enforce overall context budget by dropping trailing optional sections cleanly.
    kept: list[str] = []
    total = len(CONTEXT_START) + len(CONTEXT_END) + 4
    for sec in sections:
        if kept and total + len(sec) + 1 > context_budget_chars:
            break
        kept.append(sec)
        total += len(sec) + 1

    return f"{CONTEXT_START}\n" + "\n".join(kept) + f"\n{CONTEXT_END}"


def format_player_payload(
    player_text: str,
    interaction: PlayerInteraction | None = None,
) -> str:
    payload: dict[str, Any] = {}
    if interaction is not None:
        verb = "hands you" if interaction.action == "give_item" else "shows you"
        payload["action"] = f"The player {verb} {interaction.item_name}."
        payload["interaction"] = interaction.to_payload()
    else:
        payload["said"] = player_text
    return "[Player]\n" + json.dumps(payload, ensure_ascii=False)


def trim_history(messages: list[ChatMessage], budget_chars: int = 12000) -> list[ChatMessage]:
    """Drop oldest complete turns first to fit within budget, always keeping the latest turn."""
    if not messages:
        return []

    turns: list[list[ChatMessage]] = []
    current: list[ChatMessage] = []
    for msg in messages:
        if msg.role == "user" and current:
            turns.append(current)
            current = [msg]
        else:
            current.append(msg)
    if current:
        turns.append(current)

    def _turn_size(turn: list[ChatMessage]) -> int:
        size = 0
        for m in turn:
            size += len(m.content or "")
            if m.tool_calls:
                size += len(json.dumps(m.tool_calls))
        return size

    kept: list[list[ChatMessage]] = [turns[-1]]
    used = _turn_size(turns[-1])
    for turn in reversed(turns[:-1]):
        sz = _turn_size(turn)
        if used + sz > budget_chars:
            break
        kept.append(turn)
        used += sz
    kept.reverse()
    return [m for turn in kept for m in turn]


def chat_message_to_openai(msg: ChatMessage) -> dict[str, Any]:
    out: dict[str, Any] = {"role": msg.role}
    if msg.content is not None:
        out["content"] = msg.content
    elif msg.role == "assistant":
        out["content"] = ""
    if msg.tool_calls:
        out["tool_calls"] = msg.tool_calls
    if msg.tool_call_id is not None:
        out["tool_call_id"] = msg.tool_call_id
    if msg.name is not None:
        out["name"] = msg.name
    return out
