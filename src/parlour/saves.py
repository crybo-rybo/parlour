"""Atomic, path-safe JSON save/load persistence for mutable WorldState."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from parlour.models.cartridge import Cartridge
from parlour.models.state import SaveFile, WorldState
from parlour.sanitize import resolve_safe_child, validate_safe_slug


def default_save_root() -> Path:
    return Path.home() / ".parlour" / "saves"


class SaveStore:
    """Stores saves under <root>/<cartridge_id>/<slot>.json using atomic replace."""

    def __init__(self, cartridge: Cartridge, root_dir: Path | None = None) -> None:
        self.cartridge = cartridge
        self.root_dir = (root_dir or default_save_root()).expanduser().resolve()
        self.cartridge_dir = resolve_safe_child(
            self.root_dir, validate_safe_slug(cartridge.id, "cartridge_id")
        )

    def slot_path(self, slot: str = "default") -> Path:
        safe_slot = validate_safe_slug(slot, "save slot")
        return resolve_safe_child(self.cartridge_dir, f"{safe_slot}.json")

    def save(self, state: WorldState, slot: str = "default") -> Path:
        path = self.slot_path(slot)
        self.cartridge_dir.mkdir(parents=True, exist_ok=True)
        save_obj = SaveFile(
            cartridge_id=self.cartridge.id,
            cartridge_version=self.cartridge.version,
            state=state,
        )
        payload = save_obj.model_dump_json(indent=2)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.cartridge_dir), prefix=f".{slot}.", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return path

    def load(self, slot: str = "default") -> SaveFile:
        path = self.slot_path(slot)
        if not path.is_file():
            raise FileNotFoundError(f"No save found in slot '{slot}'.")
        raw = json.loads(path.read_text(encoding="utf-8"))
        save_file = SaveFile.model_validate(raw)
        if save_file.cartridge_id != self.cartridge.id:
            raise ValueError(
                f"Save slot '{slot}' belongs to cartridge '{save_file.cartridge_id}', "
                f"not '{self.cartridge.id}'."
            )
        return save_file

    def list_slots(self) -> list[str]:
        if not self.cartridge_dir.is_dir():
            return []
        return sorted(p.stem for p in self.cartridge_dir.glob("*.json"))
