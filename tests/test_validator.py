"""Tests for cartridge schema validation and mystery-solvability linting."""

from __future__ import annotations

from pathlib import Path

from parlour.models.cartridge import Cartridge, load_cartridge
from parlour.validator import validate_cartridge, validate_cartridge_path

STARTER_PATH = Path(__file__).resolve().parent.parent / "cartridges" / "the-velvet-ledger"


def _minimal_cartridge_dict() -> dict:
    return {
        "schema_version": 1,
        "id": "mini-mystery",
        "title": "Mini Mystery",
        "intro": "A dark hallway.",
        "config": {"start_location": "hall"},
        "locations": [{"id": "hall", "name": "Hall", "description": "A quiet hall.", "exits": {}}],
        "items": [],
        "npcs": [],
        "facts": [],
        "flags": {},
        "events": [
            {
                "id": "e_end",
                "once": True,
                "conditions": [{"type": "turn_ge", "value": 5}],
                "actions": [
                    {
                        "type": "end_game",
                        "ending_id": "done",
                        "title": "Done",
                        "text": "The end.",
                        "outcome": "neutral",
                    }
                ],
            }
        ],
    }


def test_starter_cartridge_is_strictly_valid() -> None:
    report = validate_cartridge_path(STARTER_PATH)
    assert report.valid is True
    assert report.errors == []
    assert report.warnings == []


def test_extra_forbid_rejects_unknown_fields(tmp_path: Path) -> None:
    data = _minimal_cartridge_dict()
    data["unexpected_key"] = "nope"
    p = tmp_path / "cartridge.json"
    p.write_text(__import__("json").dumps(data), encoding="utf-8")

    report = validate_cartridge_path(p)
    assert not report.valid
    assert any(e.code == "schema_error" and "unexpected_key" in e.path for e in report.errors)


def test_cross_ref_and_unowned_allowed_fact_errors() -> None:
    data = _minimal_cartridge_dict()
    data["facts"] = [{"id": "secret_fact", "summary": "A secret."}]
    data["npcs"] = [
        {
            "id": "alice",
            "name": "Alice",
            "role": "Witness",
            "description": "Calm.",
            "start_location": "missing_room",
            "personality": "Sharp",
            "backstory": "Saw it.",
            "goals": ["Survive"],
            "known_facts": [],
            "tool_policy": {
                "allowed_tools": ["say", "reveal_knowledge"],
                "allowed_facts": ["secret_fact"],
            },
        }
    ]
    cart = Cartridge.model_validate(data)
    report = validate_cartridge(cart)
    assert not report.valid
    codes = {e.code for e in report.errors}
    assert "dangling_ref" in codes
    assert "unowned_allowed_fact" in codes


def test_mystery_linter_warnings() -> None:
    data = _minimal_cartridge_dict()
    data["locations"].append({"id": "attic", "name": "Attic", "description": "Dusty.", "exits": {}})
    data["items"] = [
        {
            "id": "hidden_note",
            "name": "hidden note",
            "description": "Tucked away.",
            "owner_type": "location",
            "owner_id": "hall",
            "hidden": True,
        },
        {
            "id": "ghost_key",
            "name": "ghost key",
            "description": "Never spawned.",
            "owner_type": "unplaced",
        },
    ]
    data["facts"] = [{"id": "orphan", "summary": "Nobody knows this."}]
    data["flags"] = {"never_used": False, "never_written": False}
    data["npcs"] = [
        {
            "id": "bob",
            "name": "Bob",
            "role": "Guard",
            "description": "Stern.",
            "start_location": "hall",
            "personality": "Quiet",
            "backstory": "Watches.",
            "goals": ["Guard"],
            "tool_policy": {
                "allowed_tools": ["say", "set_flag"],
                "allowed_flags": [],
            },
        }
    ]
    data["events"] = [
        {
            "id": "e_impossible",
            "once": True,
            "conditions": [{"type": "flag_set", "flag": "never_written", "value": True}],
            "actions": [{"type": "narrate", "text": "Never happens."}],
        }
    ]
    cart = Cartridge.model_validate(data)
    report = validate_cartridge(cart)
    assert report.valid is True
    warn_codes = {w.code for w in report.warnings}
    assert {
        "unreachable_location",
        "unwritten_flag",
        "unread_flag",
        "orphan_fact",
        "unrevealed_hidden_item",
        "unspawned_item",
        "empty_tool_scope",
        "unsatisfiable_event",
        "no_ending",
    }.issubset(warn_codes)


def test_load_cartridge_from_file_and_dir() -> None:
    c1 = load_cartridge(STARTER_PATH)
    c2 = load_cartridge(STARTER_PATH / "cartridge.json")
    assert c1.id == c2.id == "the-velvet-ledger"
