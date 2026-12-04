"""Local cartridge library management (~/.parlour/cartridges/)."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from parlour.models.cartridge import load_cartridge, resolve_cartridge_file
from parlour.sanitize import resolve_safe_child, validate_safe_slug
from parlour.validator import validate_cartridge_path


@dataclass(frozen=True)
class InstalledCartridge:
    id: str
    title: str
    version: str
    author: str
    synopsis: str
    path: Path


def default_library_dir() -> Path:
    return Path.home() / ".parlour" / "cartridges"


def install_cartridge(source: str | Path, *, library_dir: Path | None = None) -> InstalledCartridge:
    """Validate and install a cartridge into ~/.parlour/cartridges/<id>/cartridge.json."""
    report = validate_cartridge_path(source)
    if not report.valid:
        err_lines = "; ".join(f"{e.path}: {e.message}" for e in report.errors)
        raise ValueError(f"Cannot install invalid cartridge: {err_lines}")

    src_file = resolve_cartridge_file(source)
    cart = load_cartridge(src_file)
    lib_root = (library_dir or default_library_dir()).expanduser().resolve()
    dest_dir = resolve_safe_child(lib_root, validate_safe_slug(cart.id, "cartridge_id"))
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_file = dest_dir / "cartridge.json"
    shutil.copy2(src_file, dest_file)
    return InstalledCartridge(
        id=cart.id,
        title=cart.title,
        version=cart.version,
        author=cart.author,
        synopsis=cart.synopsis,
        path=dest_file,
    )


def list_installed(*, library_dir: Path | None = None) -> list[InstalledCartridge]:
    lib_root = (library_dir or default_library_dir()).expanduser().resolve()
    if not lib_root.is_dir():
        return []
    found: list[InstalledCartridge] = []
    for child in sorted(lib_root.iterdir()):
        cand = child / "cartridge.json"
        if not cand.is_file():
            continue
        try:
            cart = load_cartridge(cand)
        except Exception:
            continue
        found.append(
            InstalledCartridge(
                id=cart.id,
                title=cart.title,
                version=cart.version,
                author=cart.author,
                synopsis=cart.synopsis,
                path=cand,
            )
        )
    return found


def resolve_cartridge_target(target: str | Path, *, library_dir: Path | None = None) -> Path:
    """Resolve either a filesystem path or an installed cartridge ID."""
    p = Path(target).expanduser()
    if p.exists():
        return resolve_cartridge_file(p)
    lib_root = (library_dir or default_library_dir()).expanduser().resolve()
    safe_id = validate_safe_slug(str(target), "cartridge_id")
    candidate = resolve_safe_child(lib_root, safe_id) / "cartridge.json"
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(
        f"Cartridge '{target}' not found as a file/directory or installed ID in {lib_root}."
    )
