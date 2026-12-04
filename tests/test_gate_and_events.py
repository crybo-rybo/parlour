"""Tests for the single ActionGate and deterministic scripted-event semantics."""

from __future__ import annotations

from parlour.events_eval import evaluate_events
from parlour.gate import (
    ActionGate,
    AdvanceClock,
    NpcGiveItem,
    NpcInspectItem,
    NpcMoveSelf,
    NpcRevealKnowledge,
    NpcSay,
    NpcSetFlag,
    NpcTakeItem,
    NpcUpdateTrust,
    StartConversation,
)
from parlour.models.cartridge import Cartridge
from parlour.models.state import WorldState


def _build_test_cartridge() -> Cartridge:
    return Cartridge.model_validate(
        {
            "schema_version": 1,
            "id": "gate-test",
            "title": "Gate Test",
            "intro": "Begin.",
            "config": {
                "start_location": "room_a",
                "clock": {
                    "start": "20:00",
                    "minutes_per_turn": 10,
                    "phases": [
                        {"name": "early", "start": "20:00"},
                        {"name": "late", "start": "20:20"},
                    ],
                },
                "max_trust_delta": 15,
            },
            "locations": [
                {
                    "id": "room_a",
                    "name": "Room A",
                    "description": "First room.",
                    "exits": {
                        "east": {"to": "room_b", "locked": True},
                    },
                },
                {
                    "id": "room_b",
                    "name": "Room B",
                    "description": "Second room.",
                    "exits": {"west": {"to": "room_a"}},
                },
            ],
            "items": [
                {
                    "id": "coin",
                    "name": "gold coin",
                    "description": "Shiny.",
                    "examine_text": "Stamped 1899.",
                    "owner_type": "npc",
                    "owner_id": "guide",
                },
                {
                    "id": "secret_key",
                    "name": "secret key",
                    "description": "Hidden key.",
                    "owner_type": "location",
                    "owner_id": "room_a",
                    "hidden": True,
                },
            ],
            "npcs": [
                {
                    "id": "guide",
                    "name": "Guide",
                    "role": "Host",
                    "description": "Helpful.",
                    "start_location": "room_a",
                    "personality": "Polite",
                    "backstory": "Lives here.",
                    "goals": ["Help"],
                    "trust": 50,
                    "known_facts": ["f_public", "f_private"],
                    "tool_policy": {
                        "allowed_tools": [
                            "say",
                            "give_item",
                            "take_item",
                            "inspect_item",
                            "update_trust",
                            "move_self",
                            "reveal_knowledge",
                            "set_flag",
                        ],
                        "allowed_items": ["coin"],
                        "allowed_facts": ["f_public"],
                        "allowed_flags": ["f_allowed"],
                        "allowed_locations": ["room_b"],
                    },
                },
                {
                    "id": "locked_down",
                    "name": "Silent",
                    "role": "Statue",
                    "description": "Still.",
                    "start_location": "room_a",
                    "personality": "Mute",
                    "backstory": "Stone.",
                    "goals": ["Wait"],
                    "tool_policy": {
                        "allowed_tools": [
                            "say",
                            "give_item",
                            "set_flag",
                            "reveal_knowledge",
                            "move_self",
                        ],
                        "allowed_items": [],
                        "allowed_facts": [],
                        "allowed_flags": [],
                        "allowed_locations": [],
                    },
                },
            ],
            "facts": [
                {"id": "f_public", "summary": "Public clue."},
                {"id": "f_private", "summary": "Private clue."},
            ],
            "flags": {
                "f_allowed": False,
                "f_forbidden": False,
                "step1": False,
                "step2": False,
                "undone": True,
                "trigger_end": False,
            },
            "events": [
                {
                    "id": "e01_chain_a",
                    "once": True,
                    "conditions": [{"type": "flag_set", "flag": "f_allowed", "value": True}],
                    "actions": [
                        {"type": "set_flag", "flag": "step1", "value": True},
                        {"type": "set_flag", "flag": "undone", "value": False},
                        {"type": "reveal_item", "item_id": "secret_key"},
                        {"type": "unlock_exit", "location_id": "room_a", "direction": "east"},
                    ],
                },
                {
                    "id": "e02_chain_b_waits_for_next_turn",
                    "once": True,
                    "conditions": [{"type": "flag_set", "flag": "step1", "value": True}],
                    "actions": [{"type": "set_flag", "flag": "step2", "value": True}],
                },
                {
                    "id": "e03_undone_precondition_skipped",
                    "once": True,
                    "conditions": [
                        {"type": "flag_set", "flag": "f_allowed", "value": True},
                        {"type": "flag_set", "flag": "undone", "value": True},
                    ],
                    "actions": [{"type": "narrate", "text": "SHOULD NOT FIRE"}],
                },
                {
                    "id": "e04_repeating_tick",
                    "once": False,
                    "conditions": [{"type": "clock_is", "value": "late"}],
                    "actions": [{"type": "narrate", "text": "Clock ticks late."}],
                },
                {
                    "id": "e05_fact_triggered",
                    "once": True,
                    "conditions": [{"type": "fact_revealed", "fact_id": "f_public", "value": True}],
                    "actions": [{"type": "narrate", "text": "Fact triggered!"}],
                },
                {
                    "id": "e06_end_stops_everything",
                    "once": True,
                    "conditions": [{"type": "flag_set", "flag": "trigger_end", "value": True}],
                    "actions": [
                        {
                            "type": "end_game",
                            "ending_id": "win",
                            "title": "Win",
                            "text": "Stopped immediately.",
                            "outcome": "victory",
                        },
                        {"type": "narrate", "text": "AFTER END MUST NOT RUN"},
                    ],
                },
                {
                    "id": "e07_after_end_event",
                    "once": True,
                    "conditions": [{"type": "flag_set", "flag": "trigger_end", "value": True}],
                    "actions": [{"type": "narrate", "text": "LATER EVENT MUST NOT RUN"}],
                },
            ],
        }
    )


def test_fail_closed_tool_policies_and_single_ownership() -> None:
    cart = _build_test_cartridge()
    state = WorldState.from_cartridge(cart)
    gate = ActionGate(cart, state)

    # Empty allow-lists fail closed.
    assert not gate.apply(NpcSetFlag(npc_id="locked_down", flag="f_allowed", value=True)).ok
    assert not gate.apply(NpcMoveSelf(npc_id="locked_down", location_id="room_b")).ok
    assert not gate.apply(NpcRevealKnowledge(npc_id="locked_down", fact_id="f_public")).ok

    # Non-allowed flag & private fact rejected for guide.
    assert not gate.apply(NpcSetFlag(npc_id="guide", flag="f_forbidden", value=True)).ok
    assert not gate.apply(NpcRevealKnowledge(npc_id="guide", fact_id="f_private")).ok

    # Inspect item returns detail without mutating.
    insp = gate.apply(NpcInspectItem(npc_id="guide", item_id="coin"))
    assert insp.ok and "1899" in (insp.message or "") and not insp.mutated

    # Single source of truth for item ownership across give -> take.
    give = gate.apply(NpcGiveItem(npc_id="guide", item_id="coin"))
    assert give.ok
    assert state.items_held_by_player() == ["coin"]
    assert state.items_held_by_npc("guide") == []
    assert not gate.apply(NpcGiveItem(npc_id="guide", item_id="coin")).ok

    take = gate.apply(NpcTakeItem(npc_id="guide", item_id="coin"))
    assert take.ok
    assert state.items_held_by_player() == []
    assert state.items_held_by_npc("guide") == ["coin"]

    # Trust delta clamped to max_trust_delta (15).
    trust_res = gate.apply(NpcUpdateTrust(npc_id="guide", delta=99))
    assert trust_res.ok
    assert state.npcs["guide"].trust == 65


def test_move_self_ends_conversation_and_blocks_proximity_tools() -> None:
    cart = _build_test_cartridge()
    state = WorldState.from_cartridge(cart)
    gate = ActionGate(cart, state)

    gate.apply(StartConversation(npc_id="guide"))
    assert state.active_npc_id == "guide"

    mv = gate.apply(NpcMoveSelf(npc_id="guide", location_id="room_b"))
    assert mv.ok
    assert state.active_npc_id is None
    assert any(ev.type == "conversation" and ev.status == "ended" for ev in mv.events)

    # Proximity-only tools now fail cleanly.
    assert not gate.apply(NpcSay(npc_id="guide", text="Can you hear me?")).ok
    assert not gate.apply(NpcGiveItem(npc_id="guide", item_id="coin")).ok
    assert not gate.apply(NpcRevealKnowledge(npc_id="guide", fact_id="f_public")).ok


def test_event_snapshot_recheck_repeating_and_end_game_semantics() -> None:
    cart = _build_test_cartridge()
    state = WorldState.from_cartridge(cart)
    gate = ActionGate(cart, state)

    # Trigger f_allowed -> e01 fires; e02 must NOT fire until next pass; e03 undone precondition skipped!
    gate.apply(NpcSetFlag(npc_id="guide", flag="f_allowed", value=True))
    events_pass1 = evaluate_events(gate, clock_advanced=True)
    assert state.flags["step1"] is True
    assert state.flags["step2"] is False  # Waits for next turn!
    assert state.item_hidden["secret_key"] is False
    assert state.is_exit_locked("room_a", "east") is False
    assert not any(ev.type == "narration" and "SHOULD NOT FIRE" in ev.text for ev in events_pass1)

    # Next pass: e02 fires now; e01 does not repeat.
    evaluate_events(gate, clock_advanced=False)
    assert state.flags["step2"] is True

    # fact_revealed condition works directly.
    gate.apply(NpcRevealKnowledge(npc_id="guide", fact_id="f_public"))
    ev_fact = evaluate_events(gate, clock_advanced=False)
    assert any(ev.type == "narration" and "Fact triggered!" in ev.text for ev in ev_fact)

    # Repeating (once=False) event checks clock_advanced!
    gate.apply(AdvanceClock(turns=2))  # 20:00 -> 20:20 ("late" phase)
    ev_no_advance = evaluate_events(gate, clock_advanced=False)
    assert not any(ev.type == "narration" and "Clock ticks late" in ev.text for ev in ev_no_advance)
    ev_with_advance = evaluate_events(gate, clock_advanced=True)
    assert any(ev.type == "narration" and "Clock ticks late" in ev.text for ev in ev_with_advance)

    # end_game stops all subsequent actions and events immediately.
    state.flags["trigger_end"] = True
    ev_end = evaluate_events(gate, clock_advanced=True)
    assert state.game_over is True
    assert any(ev.type == "ending" and ev.ending_id == "win" for ev in ev_end)
    assert not any(
        ev.type == "narration" and ("AFTER END" in ev.text or "LATER EVENT" in ev.text)
        for ev in ev_end
    )
