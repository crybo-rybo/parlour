"""Transactional NPC tool-calling session manager with anti-loop and rollback defenses."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import ValidationError

from parlour.engine import PlayerInteraction, StubNpcResponder
from parlour.gate import (
    ActionGate,
    GateResult,
    NpcGiveItem,
    NpcInspectItem,
    NpcMoveSelf,
    NpcRemember,
    NpcRevealKnowledge,
    NpcSay,
    NpcSetFlag,
    NpcTakeItem,
    NpcUpdateMood,
    NpcUpdateTrust,
    RestoreState,
)
from parlour.llm.client import LLMClient, LLMError, ToolCall
from parlour.llm.prompts import (
    build_system_prompt,
    build_turn_context,
    chat_message_to_openai,
    format_player_payload,
    trim_history,
    without_turn_context,
)
from parlour.models.events import GameEvent
from parlour.models.state import ChatMessage
from parlour.models.tools import (
    TOOL_REGISTRY,
    GiveItemArgs,
    InspectItemArgs,
    MoveSelfArgs,
    RememberArgs,
    RevealKnowledgeArgs,
    SayArgs,
    SetFlagArgs,
    TakeItemArgs,
    UpdateMoodArgs,
    UpdateTrustArgs,
    build_openai_tools,
)
from parlour.sanitize import sanitize_text

SPEECH_ACK = (
    "The player heard you. Finish acting if you must, then end your turn without speaking again."
)

_THINK_TAG_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL | re.IGNORECASE)
_STRAY_SAY_PREFIX_RE = re.compile(r"^\s*say(?:\s*:\s*|\s+)", flags=re.IGNORECASE)
_INLINE_PSEUDO_TOOL_RE = re.compile(
    r"(?:^|\n|\s)(?:say|give_item|take_item|inspect_item|update_mood|update_trust|move_self|reveal_knowledge|remember|set_flag)\s*(?:\{|\(|\"|'|[a-z0-9_-]+=|\n\s*\{|[a-z0-9_-]+\s+(?:true|false|-?\d+|\"))",
    flags=re.IGNORECASE,
)
_BARE_TOOL_LINE_RE = re.compile(
    r"^\s*(?:say|give_item|take_item|inspect_item|update_mood|update_trust|move_self|reveal_knowledge|remember|set_flag)\b.*$",
    flags=re.IGNORECASE,
)
_ID_FIELDS = ("item_id", "fact_id", "flag", "location_id")


def _strip_outer_quotes(text: str) -> str:
    s = text.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        inner = s[1:-1].strip()
        if inner:
            return inner
    return s


def _clean_fallback_speech(text: str) -> str:
    """Strip leaked <think> tags, pseudo-tool artifacts, or accidental plain-text 'say ' prefixes."""
    cleaned = _THINK_TAG_RE.sub("", sanitize_text(text)).strip()
    if _STRAY_SAY_PREFIX_RE.match(cleaned):
        cleaned = _STRAY_SAY_PREFIX_RE.sub("", cleaned).strip()
    # Cut off any leaked inline/trailing pseudo-tool syntax (e.g. `update_mood {...}` or `say {...}`).
    m = _INLINE_PSEUDO_TOOL_RE.search(cleaned)
    if m and m.start() > 0:
        cleaned = cleaned[: m.start()].strip()
    kept_lines: list[str] = []
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _BARE_TOOL_LINE_RE.match(line) or line.startswith("{"):
            continue
        kept_lines.append(_strip_outer_quotes(line))
    return _strip_outer_quotes(" ".join(kept_lines))


def _normalize_id_args(raw_obj: dict[str, Any]) -> dict[str, Any]:
    """Defensively strip stray [brackets] or `backticks` models sometimes copy from prompts."""
    out = dict(raw_obj)
    for key in _ID_FIELDS:
        val = out.get(key)
        if isinstance(val, str):
            stripped = val.strip()
            if len(stripped) >= 2 and stripped[0] == "[" and stripped[-1] == "]":
                stripped = stripped[1:-1].strip()
            if len(stripped) >= 2 and stripped[0] == "`" and stripped[-1] == "`":
                stripped = stripped[1:-1].strip()
            out[key] = stripped
    return out


class _RetryableTurnFailure(Exception):
    """Raised when an empty/broken response occurs before any visible action."""


class NpcSessionManager:
    """Runs bounded, transactional LLM NPC turns through the single ActionGate."""

    def __init__(
        self,
        client: LLMClient,
        *,
        max_rounds: int = 6,
        max_say_calls: int = 3,
        history_budget_chars: int = 12000,
        memory_budget_chars: int = 1200,
        context_budget_chars: int = 3600,
    ) -> None:
        self.client = client
        self.max_rounds = max_rounds
        self.max_say_calls = max_say_calls
        self.history_budget_chars = history_budget_chars
        self.memory_budget_chars = memory_budget_chars
        self.context_budget_chars = context_budget_chars
        self._stub = StubNpcResponder()
        self._system_prompts: dict[str, str] = {}

    def _get_system_prompt(self, gate: ActionGate, npc_id: str) -> str:
        cache_key = f"{gate.cartridge.id}:{npc_id}"
        if cache_key not in self._system_prompts:
            npc = gate.cartridge.npc_map()[npc_id]
            self._system_prompts[cache_key] = build_system_prompt(gate.cartridge, npc)
        return self._system_prompts[cache_key]

    def respond(
        self,
        gate: ActionGate,
        npc_id: str,
        player_text: str,
        *,
        interaction: PlayerInteraction | None = None,
    ) -> list[GameEvent]:
        checkpoint = gate.state.model_copy(deep=True)

        for attempt in range(2):
            try:
                return self._run_turn(gate, npc_id, player_text, interaction=interaction)
            except _RetryableTurnFailure:
                # Roll back cleanly and retry once before falling back to stub.
                gate.apply(RestoreState(new_state=checkpoint.model_copy(deep=True)))
                if attempt == 0:
                    continue
                return self._stub.respond(gate, npc_id, player_text, interaction=interaction)
            except Exception:
                gate.apply(RestoreState(new_state=checkpoint.model_copy(deep=True)))
                return self._stub.respond(gate, npc_id, player_text, interaction=interaction)

        return self._stub.respond(gate, npc_id, player_text, interaction=interaction)

    def _run_turn(
        self,
        gate: ActionGate,
        npc_id: str,
        player_text: str,
        *,
        interaction: PlayerInteraction | None,
    ) -> list[GameEvent]:
        npc = gate.cartridge.npc_map()[npc_id]
        system_prompt = self._get_system_prompt(gate, npc_id)
        tools = build_openai_tools(
            npc.tool_policy.allowed_tools,
            tool_policy=npc.tool_policy,
            max_trust_delta=gate.cartridge.config.max_trust_delta,
        )

        # Stored history is always stripped of ephemeral [Context] blocks.
        raw_history = gate.state.npc_histories.get(npc_id, [])
        clean_history = [
            ChatMessage(
                role=m.role,
                content=without_turn_context(m.content)
                if (m.role == "user" and m.content)
                else m.content,
                tool_calls=m.tool_calls,
                tool_call_id=m.tool_call_id,
                name=m.name,
            )
            for m in raw_history
        ]
        budgeted_history = trim_history(clean_history, budget_chars=self.history_budget_chars)

        context_block = build_turn_context(
            gate.cartridge,
            gate.state,
            npc,
            memory_budget_chars=self.memory_budget_chars,
            context_budget_chars=self.context_budget_chars,
        )
        player_payload = format_player_payload(player_text, interaction)
        live_user_content = f"{context_block}\n\n{player_payload}"
        stored_user_msg = ChatMessage(role="user", content=player_payload)

        request_messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        request_messages.extend(chat_message_to_openai(m) for m in budgeted_history)
        request_messages.append({"role": "user", "content": live_user_content})

        turn_messages: list[ChatMessage] = []
        turn_events: list[GameEvent] = []
        spoke_texts: list[str] = []
        had_player_visible_event = False
        fallback_text: str | None = None

        for _round_idx in range(self.max_rounds):
            try:
                response = self.client.complete(request_messages, tools)
            except LLMError as exc:
                if had_player_visible_event:
                    # Commit completed rounds that already produced player-visible output.
                    break
                raise _RetryableTurnFailure(str(exc)) from exc

            cleaned_content = sanitize_text(response.content).strip() if response.content else ""
            if cleaned_content:
                fallback_text = cleaned_content

            if not response.tool_calls:
                if not cleaned_content and not had_player_visible_event and not fallback_text:
                    raise _RetryableTurnFailure("Empty model response before any visible action.")
                if cleaned_content:
                    # Store cleaned speech so pseudo-tool-call lines never poison future turns.
                    stored_text = (
                        _clean_fallback_speech(cleaned_content)
                        if not spoke_texts
                        else cleaned_content
                    )
                    if stored_text:
                        assistant_msg = ChatMessage(role="assistant", content=stored_text)
                        turn_messages.append(assistant_msg)
                        request_messages.append(chat_message_to_openai(assistant_msg))
                break

            # Model emitted tool calls.
            serialized_calls = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments
                        if isinstance(tc.arguments, str)
                        else json.dumps(tc.arguments, ensure_ascii=False),
                    },
                }
                for tc in response.tool_calls
            ]
            assistant_msg = ChatMessage(
                role="assistant",
                content=cleaned_content or None,
                tool_calls=serialized_calls,
            )
            turn_messages.append(assistant_msg)
            request_messages.append(chat_message_to_openai(assistant_msg))

            for tc in response.tool_calls:
                payload, events, _mutated, spoken_text = self._dispatch_tool_call(
                    gate, npc_id, tc, spoke_texts
                )
                if spoken_text is not None:
                    spoke_texts.append(spoken_text)
                    had_player_visible_event = True
                if events:
                    had_player_visible_event = True
                turn_events.extend(events)

                tool_msg = ChatMessage(
                    role="tool",
                    tool_call_id=tc.id,
                    name=tc.name,
                    content=json.dumps(payload, ensure_ascii=False),
                )
                turn_messages.append(tool_msg)
                request_messages.append(chat_message_to_openai(tool_msg))

        # If model never called `say`, fall back cleanly to closing/accompanying assistant text.
        if not spoke_texts and fallback_text:
            clean_fallback = _clean_fallback_speech(fallback_text)
            npc_state = gate.state.npcs[npc_id]
            if clean_fallback and npc_state.location_id == gate.state.player_location:
                say_res = gate.apply(NpcSay(npc_id=npc_id, text=clean_fallback))
                if say_res.ok:
                    turn_events.extend(say_res.events)
                    spoke_texts.append(clean_fallback.strip().lower())
                    had_player_visible_event = True

        if not had_player_visible_event and not spoke_texts:
            raise _RetryableTurnFailure("No dialogue or visible action produced during turn.")

        # Commit stripped user message + turn messages to durable history.
        history = gate.state.npc_histories.setdefault(npc_id, [])
        history.append(stored_user_msg)
        history.extend(turn_messages)

        return turn_events

    def _dispatch_tool_call(
        self,
        gate: ActionGate,
        npc_id: str,
        tc: ToolCall,
        spoke_texts: list[str],
    ) -> tuple[dict[str, Any], list[GameEvent], bool, str | None]:
        """Validate tool args via Pydantic and execute through the single ActionGate."""
        if tc.name not in TOOL_REGISTRY:
            return (
                {"ok": False, "error": f"Unknown tool '{tc.name}'."},
                [],
                False,
                None,
            )

        schema_cls, _ = TOOL_REGISTRY[tc.name]
        try:
            raw_obj = json.loads(tc.arguments) if isinstance(tc.arguments, str) else tc.arguments
            if not isinstance(raw_obj, dict):
                raise ValueError("Tool arguments must be a JSON object.")
            parsed = schema_cls.model_validate(_normalize_id_args(raw_obj))
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            return (
                {"ok": False, "error": f"Invalid arguments for '{tc.name}': {exc}"},
                [],
                False,
                None,
            )

        # Anti-loop defenses specifically for `say`.
        if isinstance(parsed, SayArgs):
            clean_say_text = _strip_outer_quotes(sanitize_text(parsed.text))
            norm = clean_say_text.lower()
            if len(spoke_texts) >= self.max_say_calls:
                return (
                    {
                        "ok": False,
                        "error": (
                            f"You have already spoken {self.max_say_calls} times this turn. "
                            "End your turn without calling say again."
                        ),
                    },
                    [],
                    False,
                    None,
                )
            if norm in spoke_texts:
                return (
                    {
                        "ok": False,
                        "error": (
                            "You already said that exact line this turn. "
                            "Do not repeat yourself; end your turn."
                        ),
                    },
                    [],
                    False,
                    None,
                )
            res = gate.apply(NpcSay(npc_id=npc_id, text=clean_say_text))
            if res.ok:
                return (
                    {"ok": True, "message": SPEECH_ACK},
                    res.events,
                    True,
                    norm,
                )
            return res.to_tool_payload(), [], False, None

        res: GateResult
        if isinstance(parsed, GiveItemArgs):
            res = gate.apply(NpcGiveItem(npc_id=npc_id, item_id=parsed.item_id))
        elif isinstance(parsed, TakeItemArgs):
            res = gate.apply(NpcTakeItem(npc_id=npc_id, item_id=parsed.item_id))
        elif isinstance(parsed, InspectItemArgs):
            res = gate.apply(NpcInspectItem(npc_id=npc_id, item_id=parsed.item_id))
        elif isinstance(parsed, UpdateMoodArgs):
            res = gate.apply(NpcUpdateMood(npc_id=npc_id, mood=parsed.mood))
        elif isinstance(parsed, UpdateTrustArgs):
            res = gate.apply(
                NpcUpdateTrust(npc_id=npc_id, delta=parsed.delta, reason=parsed.reason)
            )
        elif isinstance(parsed, MoveSelfArgs):
            res = gate.apply(NpcMoveSelf(npc_id=npc_id, location_id=parsed.location_id))
        elif isinstance(parsed, RevealKnowledgeArgs):
            res = gate.apply(NpcRevealKnowledge(npc_id=npc_id, fact_id=parsed.fact_id))
        elif isinstance(parsed, RememberArgs):
            res = gate.apply(
                NpcRemember(npc_id=npc_id, content=parsed.content, importance=parsed.importance)
            )
        elif isinstance(parsed, SetFlagArgs):
            res = gate.apply(NpcSetFlag(npc_id=npc_id, flag=parsed.flag, value=parsed.value))
        else:
            return {"ok": False, "error": f"Unhandled tool '{tc.name}'."}, [], False, None

        return res.to_tool_payload(), res.events, (res.ok and res.mutated), None
