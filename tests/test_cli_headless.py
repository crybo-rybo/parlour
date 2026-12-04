"""End-to-end CLI and headless NDJSON mode tests."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from parlour.cli import app
from parlour.library import install_cartridge, list_installed, resolve_cartridge_target

STARTER_PATH = Path(__file__).resolve().parent.parent / "cartridges" / "the-velvet-ledger"
runner = CliRunner()


def test_cli_validate_and_schema() -> None:
    res = runner.invoke(app, ["validate", "--json", "--strict", str(STARTER_PATH)])
    assert res.exit_code == 0
    payload = json.loads(res.stdout)
    assert payload["valid"] is True
    assert payload["errors"] == []
    assert payload["warnings"] == []

    sch = runner.invoke(app, ["schema"])
    assert sch.exit_code == 0
    schema_obj = json.loads(sch.stdout)
    assert schema_obj["title"] == "Cartridge"
    assert "locations" in schema_obj["properties"]


def test_cli_headless_ndjson_full_walkthrough(tmp_path: Path) -> None:
    script = (
        "\n".join(
            [
                "west",
                "take letter opener",
                "use letter opener on coat rack",
                "take receipt",
                "notes",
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
                "quit",
            ]
        )
        + "\n"
    )

    res = runner.invoke(
        app,
        ["play", "--headless", "--json", "--save-dir", str(tmp_path), str(STARTER_PATH)],
        input=script,
    )
    assert res.exit_code == 0
    events = [json.loads(line) for line in res.stdout.splitlines() if line.strip()]
    assert any(ev["type"] == "room" and ev["location_id"] == "foyer" for ev in events)
    assert any(ev["type"] == "notes" and len(ev["facts"]) >= 1 for ev in events)
    assert any(
        ev["type"] == "ending" and ev["ending_id"] == "full_truth" and ev["outcome"] == "victory"
        for ev in events
    )
    assert events[-1]["type"] == "quit"


def test_library_install_list_and_resolve(tmp_path: Path) -> None:
    installed = install_cartridge(STARTER_PATH, library_dir=tmp_path)
    assert installed.id == "the-velvet-ledger"
    assert installed.path.is_file()

    found = list_installed(library_dir=tmp_path)
    assert [c.id for c in found] == ["the-velvet-ledger"]

    resolved = resolve_cartridge_target("the-velvet-ledger", library_dir=tmp_path)
    assert resolved == installed.path
