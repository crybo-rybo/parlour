"""Tests for GameEngine, scoped noun matching, conversation disambiguation, and saves."""

from __future__ import annotations

from pathlib import Path

from parlour.engine import GameEngine
from parlour.matcher import Candidate, match_entity
from parlour.models.cartridge import load_cartridge
from parlour.sanitize import sanitize_text

STARTER_PATH = Path(__file__).resolve().parent.parent / "cartridges" / "the-velvet-ledger"


def test_scoped_natural_noun_matching_and_disambiguation() -> None:
    cands = [
        Candidate("brass_key", "brass key"),
        Candidate("silver_key", "silver key"),
        Candidate("brass_lamp", "old brass lamp"),
    ]
    # Exact match ignoring articles
    assert match_entity("the brass key", cands).match == Candidate("brass_key", "brass key")
    # Exact ID match
    assert match_entity("silver_key", cands).match == Candidate("silver_key", "silver key")
    # Ambiguous tie asks instead of guessing
    amb = match_entity("key", cands)
    assert amb.is_ambiguous
    assert "brass key" in amb.disambiguation_prompt()
    assert "silver key" in amb.disambiguation_prompt()
    # Whole word disambiguates
    assert match_entity("lamp", cands).match == Candidate("brass_lamp", "old brass lamp")


def test_conversation_command_disambiguation(tmp_path: Path) -> None:
    cart = load_cartridge(STARTER_PATH)
    engine = GameEngine(cart, save_dir=tmp_path)
    engine.start()

    # Start talking to Hale in foyer.
    evs = engine.handle_line("talk hale")
    assert engine.state.active_npc_id == "hale"
    assert any(ev.type == "conversation" and ev.status == "started" for ev in evs)

    # Lines starting with command words that are actually sentences must pass through as speech!
    for speech in (
        "quit lying to me",
        "look at this mess",
        "load of nonsense",
        "go ahead and speak",
    ):
        res = engine.handle_line(speech)
        assert not any(ev.type == "quit" for ev in res)
        assert any(ev.type == "dialogue" and ev.npc_id == "hale" for ev in res)

    # Exploration verb targeting a real exit gives gentle reminder instead of moving or speaking.
    rem = engine.handle_line("go north")
    assert engine.state.player_location == "foyer"
    assert any(ev.type == "narration" and ev.style == "hint" and "bye" in ev.text for ev in rem)

    # Whole-line console commands work without advancing turn.
    turn_before = engine.state.turn
    assert any(ev.type == "notes" for ev in engine.handle_line("notes"))
    assert any(ev.type == "inventory" for ev in engine.handle_line("inv"))
    assert engine.state.turn == turn_before

    # Exit phrase with trailing punctuation ends conversation cleanly.
    end_evs = engine.handle_line("bye!")
    assert engine.state.active_npc_id is None
    assert any(ev.type == "conversation" and ev.status == "ended" for ev in end_evs)


def test_show_and_give_during_conversation(tmp_path: Path) -> None:
    cart = load_cartridge(STARTER_PATH)
    engine = GameEngine(cart, save_dir=tmp_path)
    engine.start()

    # Grab letter opener from coatroom and return to Hale.
    engine.handle_line("west")
    engine.handle_line("take letter opener")
    engine.handle_line("east")
    engine.handle_line("talk hale")

    show_evs = engine.handle_line("show letter opener")
    assert any(ev.type == "dialogue" and "silver letter opener" in ev.text for ev in show_evs)
    assert "silver_letter_opener" in engine.state.items_held_by_player()

    give_evs = engine.handle_line("give letter opener")
    assert any(ev.type == "dialogue" and "silver letter opener" in ev.text for ev in give_evs)
    assert "silver_letter_opener" in engine.state.items_held_by_npc("hale")
    assert "silver_letter_opener" not in engine.state.items_held_by_player()


def test_starter_mystery_victory_and_neutral_endings(tmp_path: Path) -> None:
    cart = load_cartridge(STARTER_PATH)

    # Victory walkthrough
    eng = GameEngine(cart, save_dir=tmp_path)
    eng.start()
    steps = [
        "west",
        "take letter opener",
        "use letter opener on coat rack",
        "take receipt",
        "east",
        "north",
        "take wax seal",
        "use receipt on brennan",
        "south",
        "use wax seal on hale",
        "north",
        "north",
        "use letter opener on mahogany desk",
        "take velvet ledger",
        "south",
        "south",
        "east",
        "use velvet ledger on clara",
    ]
    last_events = []
    for cmd in steps:
        last_events = eng.handle_line(cmd)
    assert eng.state.game_over is True
    assert eng.state.ending is not None
    assert eng.state.ending.ending_id == "full_truth"
    assert eng.state.ending.outcome == "victory"
    assert any(ev.type == "ending" and ev.ending_id == "full_truth" for ev in last_events)

    # Quiet neutral walkthrough (return ledger to Hale)
    eng2 = GameEngine(cart, save_dir=tmp_path)
    eng2.start()
    for cmd in [
        "west",
        "take letter opener",
        "east",
        "north",
        "take wax seal",
        "south",
        "use wax seal on hale",
        "north",
        "north",
        "use letter opener on mahogany desk",
        "take velvet ledger",
        "south",
        "south",
        "use velvet ledger on hale",
    ]:
        eng2.handle_line(cmd)
    assert eng2.state.game_over is True
    assert eng2.state.ending is not None
    assert eng2.state.ending.ending_id == "quiet_recovery"
    assert eng2.state.ending.outcome == "neutral"


def test_atomic_save_and_load_roundtrip(tmp_path: Path) -> None:
    cart = load_cartridge(STARTER_PATH)
    eng = GameEngine(cart, save_dir=tmp_path)
    eng.start()
    eng.handle_line("west")
    eng.handle_line("take letter opener")
    eng.handle_line("use letter opener on coat rack")
    save_evs = eng.handle_line("save mystery1")
    assert any(ev.type == "narration" and "saved" in ev.text.lower() for ev in save_evs)

    # Reject path traversal slot names.
    bad_save = eng.handle_line("save ../escape")
    assert any(ev.type == "narration" and ev.style == "error" for ev in bad_save)

    # Load into fresh engine instance.
    eng2 = GameEngine(cart, save_dir=tmp_path)
    eng2.start()
    assert eng2.state.player_location == "foyer"
    eng2.handle_line("load mystery1")
    assert eng2.state.player_location == "coatroom"
    assert "silver_letter_opener" in eng2.state.items_held_by_player()
    assert "clara_bought_solvents" in eng2.state.revealed_facts


def test_ansi_control_sanitization() -> None:
    dirty = "\x1b[31mDanger\x1b[0m\x07\x1b]0;evil title\x07\nLine 2"
    assert sanitize_text(dirty) == "Danger\nLine 2"
    assert sanitize_text(dirty, allow_newlines=False) == "Danger Line 2"
