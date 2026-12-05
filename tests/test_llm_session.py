"""Tests for NpcSessionManager, prompt context stripping, budgets, anti-loop, and rollback."""

from __future__ import annotations

import json
from pathlib import Path

from parlour.engine import GameEngine
from parlour.llm.client import (
    LLMConfig,
    LLMError,
    LLMResponse,
    ScriptedLLMClient,
    ToolCall,
    parse_openai_response,
)
from parlour.llm.prompts import (
    build_system_prompt,
    build_turn_context,
    trim_history,
    without_turn_context,
)
from parlour.llm.session import SPEECH_ACK, NpcSessionManager, _clean_fallback_speech
from parlour.models.cartridge import ToolPolicy, load_cartridge
from parlour.models.state import ChatMessage, NpcMemory, WorldState
from parlour.models.tools import build_openai_tools

STARTER_PATH = Path(__file__).resolve().parent.parent / "cartridges" / "the-velvet-ledger"


def test_prompts_bracket_ids_and_gate_secret_on_trust() -> None:
    cart = load_cartridge(STARTER_PATH)
    hale = cart.npc_map()["hale"]
    state = WorldState.from_cartridge(cart)

    sys_prompt = build_system_prompt(cart, hale)
    assert "[clara_had_motive]" in sys_prompt
    assert "[brass_study_key]" in sys_prompt
    assert "[hale_convinced]" in sys_prompt
    # Private fact is NOT listed with [id] under revealable.
    assert "[clara_seal_at_door]" not in sys_prompt

    # Secret must NOT appear before trust_reveal_threshold (65).
    ctx_low = build_turn_context(cart, state, hale)
    assert "Unlocked Secret" not in ctx_low

    # Secret appears once trust >= threshold.
    state.npcs["hale"].trust = 65
    ctx_high = build_turn_context(cart, state, hale)
    assert "Unlocked Secret" in ctx_high
    assert "red wax" in ctx_high


def test_memory_and_history_token_budgets() -> None:
    cart = load_cartridge(STARTER_PATH)
    hale = cart.npc_map()["hale"]
    state = WorldState.from_cartridge(cart)
    state.npcs["hale"].memories = [
        NpcMemory(content="Low priority old note " + "x" * 60, importance=2, turn=1),
        NpcMemory(content="Critical clue older", importance=10, turn=2),
        NpcMemory(content="Critical clue newer", importance=10, turn=5),
        NpcMemory(content="Medium note " + "y" * 60, importance=5, turn=4),
    ]
    ctx = build_turn_context(cart, state, hale, memory_budget_chars=120)
    # Highest importance first, newest tie-break; low priority dropped cleanly.
    assert "Critical clue newer" in ctx
    assert "Critical clue older" in ctx
    assert ctx.index("Critical clue newer") < ctx.index("Critical clue older")
    assert "Low priority old note" not in ctx

    # History trimming drops oldest complete turns first, always keeping latest.
    msgs = [
        ChatMessage(role="user", content="turn1 " + "a" * 80),
        ChatMessage(role="assistant", content="reply1 " + "a" * 80),
        ChatMessage(role="user", content="turn2 " + "b" * 80),
        ChatMessage(role="assistant", content="reply2 " + "b" * 80),
        ChatMessage(role="user", content="turn3 latest"),
        ChatMessage(role="assistant", content="reply3 latest"),
    ]
    trimmed = trim_history(msgs, budget_chars=250)
    assert trimmed[0].content.startswith("turn2")
    assert trimmed[-1].content == "reply3 latest"


def test_session_tools_strip_context_and_enforce_say_anti_loop(tmp_path: Path) -> None:
    cart = load_cartridge(STARTER_PATH)
    client = ScriptedLLMClient(
        [
            # Turn 1, round 1: call say + reveal_knowledge + duplicate say
            LLMResponse(
                tool_calls=[
                    ToolCall(id="c1", name="say", arguments={"text": "She has debts."}),
                    ToolCall(
                        id="c2",
                        name="reveal_knowledge",
                        arguments={"fact_id": "clara_had_motive"},
                    ),
                    ToolCall(id="c3", name="say", arguments={"text": "She has debts."}),
                ]
            ),
            # Turn 1, round 2: model ends cleanly
            LLMResponse(content=""),
            # Turn 2: plain assistant text fallback (no say tool call)
            LLMResponse(content="Mind the clock, Investigator."),
        ]
    )
    session = NpcSessionManager(client)
    engine = GameEngine(cart, responder=session, save_dir=tmp_path)
    engine.start()
    engine.handle_line("talk hale")

    evs1 = engine.handle_line("Tell me about Lady Clara.")
    dialogues = [ev for ev in evs1 if ev.type == "dialogue"]
    assert len(dialogues) == 1
    assert dialogues[0].text == "She has debts."
    assert "clara_had_motive" in engine.state.revealed_facts

    # Verify tool registration only included Hale's allowed_tools.
    _, sent_tools = client.recorded_requests[0]
    tool_names = {t["function"]["name"] for t in sent_tools}
    assert tool_names == set(cart.npc_map()["hale"].tool_policy.allowed_tools)

    # Verify SPEECH_ACK and duplicate rejection were sent to model on round 2.
    round2_msgs, _ = client.recorded_requests[1]
    tool_msgs = [m for m in round2_msgs if m["role"] == "tool"]
    assert json.loads(tool_msgs[0]["content"])["message"] == SPEECH_ACK
    assert json.loads(tool_msgs[2]["content"])["ok"] is False

    # Verify stored history stripped [Context]!
    stored_users = [m for m in engine.state.npc_histories["hale"] if m.role == "user"]
    assert len(stored_users) == 1
    assert "[Context]" not in (stored_users[0].content or "")
    assert without_turn_context("[Context]\nfoo\n[/Context]\n[Player]\n{}") == "[Player]\n{}"

    # Turn 2: plain assistant text falls back through NpcSay cleanly.
    evs2 = engine.handle_line("Anything else?")
    assert any(ev.type == "dialogue" and "Mind the clock" in ev.text for ev in evs2)


def test_transactional_rollback_and_partial_commit(tmp_path: Path) -> None:
    cart = load_cartridge(STARTER_PATH)

    # Case A: Error BEFORE any visible action -> retries once, then rolls back to checkpoint & stubs.
    client_fail = ScriptedLLMClient(
        [
            LLMError("temporary timeout"),
            LLMError("still down"),
        ]
    )
    eng = GameEngine(cart, responder=NpcSessionManager(client_fail), save_dir=tmp_path)
    eng.start()
    eng.handle_line("talk hale")
    evs = eng.handle_line("Hello?")
    assert len(client_fail.recorded_requests) == 2  # Retried once!
    assert any(ev.type == "dialogue" and ev.is_stub for ev in evs)

    # Case B: Error AFTER visible action -> commits completed round instead of throwing it away!
    client_partial = ScriptedLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(id="c1", name="say", arguments={"text": "Here is the key."}),
                    ToolCall(id="c2", name="give_item", arguments={"item_id": "brass_study_key"}),
                ]
            ),
            LLMError("connection dropped on round 2"),
        ]
    )
    eng2 = GameEngine(cart, responder=NpcSessionManager(client_partial), save_dir=tmp_path)
    eng2.start()
    eng2.handle_line("talk hale")
    evs2 = eng2.handle_line("Give me the key.")
    assert any(
        ev.type == "dialogue" and not ev.is_stub and "Here is the key." in ev.text for ev in evs2
    )
    assert "brass_study_key" in eng2.state.items_held_by_player()


def test_openai_response_parser_and_env_config(monkeypatch) -> None:
    monkeypatch.setenv("PARLOUR_MODEL", "qwen3:8b")
    monkeypatch.setenv("PARLOUR_DISABLE_REASONING", "1")
    cfg = LLMConfig.from_env()
    assert cfg is not None
    assert cfg.model == "qwen3:8b"
    assert cfg.disable_reasoning is True
    assert cfg.base_url == "http://localhost:11434/v1"

    parsed = parse_openai_response(
        {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "say", "arguments": {"text": "Hi"}},
                            }
                        ],
                    }
                }
            ]
        }
    )
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].arguments == {"text": "Hi"}


def test_per_npc_tool_enums_bracket_normalization_and_fallback_cleanup(tmp_path: Path) -> None:
    policy = ToolPolicy(
        allowed_tools=["say", "reveal_knowledge", "set_flag", "give_item", "update_trust"],
        allowed_facts=["f1"],
        allowed_flags=[],  # Empty -> fail-closed: set_flag omitted from tool list!
        allowed_items=["key1"],
    )
    tools = build_openai_tools(policy.allowed_tools, tool_policy=policy, max_trust_delta=15)
    by_name = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in tools}
    assert "set_flag" not in by_name
    assert by_name["reveal_knowledge"]["fact_id"]["enum"] == ["f1"]
    assert by_name["give_item"]["item_id"]["enum"] == ["key1"]
    assert by_name["update_trust"]["delta"]["minimum"] == -15
    assert by_name["update_trust"]["delta"]["maximum"] == 15

    # Fallback cleanup strips <think>, stray "say ", outer quotes, and leaked pseudo-tool lines.
    messy = (
        "<think>internal thought</think>\n"
        'say "I know nothing of the ledger."\n'
        'update_mood {"mood": "guarded"}\n'
        'reveal_knowledge fact_id="clara_confession_fact"'
    )
    assert _clean_fallback_speech(messy) == "I know nothing of the ledger."

    # Bracketed IDs passed by small models still normalize cleanly before gate validation.
    cart = load_cartridge(STARTER_PATH)
    client = ScriptedLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(id="c1", name="say", arguments={"text": '"She owes a fortune."'}),
                    ToolCall(
                        id="c2",
                        name="reveal_knowledge",
                        arguments={"fact_id": "[clara_had_motive]"},
                    ),
                ]
            ),
            LLMResponse(content=""),
        ]
    )
    eng = GameEngine(cart, responder=NpcSessionManager(client), save_dir=tmp_path)
    eng.start()
    eng.handle_line("talk hale")
    evs = eng.handle_line("Does Clara have a motive?")
    assert "clara_had_motive" in eng.state.revealed_facts
    assert any(ev.type == "dialogue" and ev.text == "She owes a fortune." for ev in evs)


def test_invisible_mutation_before_error_retries_instead_of_silent_turn(tmp_path: Path) -> None:
    cart = load_cartridge(STARTER_PATH)
    client = ScriptedLLMClient(
        [
            # Attempt 1: invisible update_trust then server 500 -> must NOT return silent turn!
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c1", name="update_trust", arguments={"delta": -5, "reason": "tense"}
                    )
                ]
            ),
            LLMError("XML syntax error"),
            # Attempt 2 (after rollback): succeeds with visible speech
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c2", name="say", arguments={"text": "Mind your tone, Investigator."}
                    )
                ]
            ),
            LLMResponse(content=""),
        ]
    )
    eng = GameEngine(cart, responder=NpcSessionManager(client), save_dir=tmp_path)
    eng.start()
    eng.handle_line("talk hale")
    evs = eng.handle_line("You're hiding something!")
    assert any(
        ev.type == "dialogue" and not ev.is_stub and "Mind your tone" in ev.text for ev in evs
    )
    # Trust was rolled back before retry, so it remains 35 instead of double-applying -5.
    assert eng.state.npcs["hale"].trust == 35
