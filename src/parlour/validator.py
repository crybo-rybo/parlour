"""Schema, cross-reference, and mystery-solvability linter for Parlour cartridges."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from parlour.models.cartridge import (
    SCOPED_TOOLS,
    Cartridge,
    ClockIsCondition,
    EndGameAction,
    FactRevealedCondition,
    FlagSetCondition,
    ItemInPlayerInvCondition,
    LockExitAction,
    MoveNpcAction,
    NpcAtCondition,
    NpcTrustGeCondition,
    PlayerAtCondition,
    RevealItemAction,
    SetFlagAction,
    SpawnItemAction,
    UnlockExitAction,
    parse_clock_minutes,
    resolve_cartridge_file,
)


class ValidationIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    severity: Literal["error", "warning"]
    code: str
    path: str
    message: str


class ValidationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    valid: bool
    cartridge_id: str | None = None
    errors: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []


def validate_cartridge_path(path: str | Path) -> ValidationReport:
    """Load, schema-validate, cross-reference check, and lint a cartridge from disk."""
    try:
        file_path = resolve_cartridge_file(path)
    except FileNotFoundError as exc:
        return ValidationReport(
            valid=False,
            errors=[
                ValidationIssue(
                    severity="error",
                    code="file_not_found",
                    path=str(path),
                    message=str(exc),
                )
            ],
        )

    try:
        raw = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return ValidationReport(
            valid=False,
            errors=[
                ValidationIssue(
                    severity="error",
                    code="invalid_json",
                    path=str(file_path),
                    message=f"JSON parse error at line {exc.lineno}, col {exc.colno}: {exc.msg}",
                )
            ],
        )

    try:
        cartridge = Cartridge.model_validate(raw)
    except ValidationError as exc:
        issues = [
            ValidationIssue(
                severity="error",
                code="schema_error",
                path=".".join(str(part) for part in err["loc"]) or "$",
                message=err["msg"],
            )
            for err in exc.errors()
        ]
        return ValidationReport(valid=False, errors=issues)

    return validate_cartridge(cartridge)


def validate_cartridge(cartridge: Cartridge) -> ValidationReport:
    """Run all cross-reference checks (errors) and mystery-solvability lints (warnings)."""
    errors: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []

    def add_error(code: str, path: str, message: str) -> None:
        errors.append(ValidationIssue(severity="error", code=code, path=path, message=message))

    def add_warning(code: str, path: str, message: str) -> None:
        warnings.append(ValidationIssue(severity="warning", code=code, path=path, message=message))

    # --- Duplicate ID checks ---
    def _check_dupes(objs: list, section: str) -> set[str]:
        seen: set[str] = set()
        for idx, obj in enumerate(objs):
            if obj.id in seen:
                add_error(
                    "duplicate_id", f"{section}[{idx}].id", f"Duplicate {section} id {obj.id!r}"
                )
            seen.add(obj.id)
        return seen

    loc_ids = _check_dupes(cartridge.locations, "locations")
    item_ids = _check_dupes(cartridge.items, "items")
    npc_ids = _check_dupes(cartridge.npcs, "npcs")
    fact_ids = _check_dupes(cartridge.facts, "facts")
    _check_dupes(cartridge.events, "events")

    loc_map = cartridge.location_map()
    flag_ids = set(cartridge.flags.keys())
    phase_names = {p.name for p in cartridge.config.clock.phases}

    # --- Config references ---
    if cartridge.config.start_location not in loc_ids:
        add_error(
            "dangling_ref",
            "config.start_location",
            f"Unknown start_location {cartridge.config.start_location!r}",
        )

    # --- Location exit references ---
    for loc in cartridge.locations:
        for direction, exit_def in loc.exits.items():
            ep = f"locations.{loc.id}.exits.{direction}"
            if exit_def.to not in loc_ids:
                add_error("dangling_ref", f"{ep}.to", f"Exit target {exit_def.to!r} does not exist")
            if exit_def.key_item is not None and exit_def.key_item not in item_ids:
                add_error(
                    "dangling_ref",
                    f"{ep}.key_item",
                    f"Exit key_item {exit_def.key_item!r} does not exist",
                )

    # Track writers/readers for mystery linting.
    flags_written: set[str] = set()
    flags_read: set[str] = set()
    facts_known: set[str] = set()
    facts_revealable: set[str] = set()
    items_revealed: set[str] = set()
    items_spawned: set[str] = set()
    has_end_game = False

    # --- Item references ---
    for item in cartridge.items:
        ip = f"items.{item.id}"
        if item.owner_type == "location" and item.owner_id not in loc_ids:
            add_error("dangling_ref", f"{ip}.owner_id", f"Unknown location {item.owner_id!r}")
        if item.owner_type == "npc" and item.owner_id not in npc_ids:
            add_error("dangling_ref", f"{ip}.owner_id", f"Unknown NPC {item.owner_id!r}")
        for idx, use in enumerate(item.use_targets):
            up = f"{ip}.use_targets[{idx}]"
            if use.required_location is not None and use.required_location not in loc_ids:
                add_error(
                    "dangling_ref",
                    f"{up}.required_location",
                    f"Unknown location {use.required_location!r}",
                )
            for flag in use.required_flags:
                if flag not in flag_ids:
                    add_error("dangling_ref", f"{up}.required_flags", f"Unknown flag {flag!r}")
                else:
                    flags_read.add(flag)
            for flag in use.set_flags:
                if flag not in flag_ids:
                    add_error("dangling_ref", f"{up}.set_flags", f"Unknown flag {flag!r}")
                else:
                    flags_written.add(flag)
            for target_item in use.reveal_items:
                if target_item not in item_ids:
                    add_error("dangling_ref", f"{up}.reveal_items", f"Unknown item {target_item!r}")
                else:
                    items_revealed.add(target_item)
            for fact_id in use.reveal_facts:
                if fact_id not in fact_ids:
                    add_error("dangling_ref", f"{up}.reveal_facts", f"Unknown fact {fact_id!r}")
                else:
                    facts_revealable.add(fact_id)
            for exit_ref in use.unlock_exits:
                target_loc = loc_map.get(exit_ref.location_id)
                if target_loc is None or exit_ref.direction not in target_loc.exits:
                    add_error(
                        "dangling_ref",
                        f"{up}.unlock_exits",
                        f"Unknown exit {exit_ref.location_id}:{exit_ref.direction}",
                    )

    # --- NPC references & tool policy lints ---
    for npc in cartridge.npcs:
        np = f"npcs.{npc.id}"
        if npc.start_location not in loc_ids:
            add_error(
                "dangling_ref", f"{np}.start_location", f"Unknown location {npc.start_location!r}"
            )
        known_set = set(npc.known_facts)
        for fid in npc.known_facts:
            if fid not in fact_ids:
                add_error("dangling_ref", f"{np}.known_facts", f"Unknown fact {fid!r}")
            else:
                facts_known.add(fid)

        tp = npc.tool_policy
        for iid in tp.allowed_items:
            if iid not in item_ids:
                add_error(
                    "dangling_ref", f"{np}.tool_policy.allowed_items", f"Unknown item {iid!r}"
                )
        for fid in tp.allowed_facts:
            if fid not in fact_ids:
                add_error(
                    "dangling_ref", f"{np}.tool_policy.allowed_facts", f"Unknown fact {fid!r}"
                )
            elif fid not in known_set:
                add_error(
                    "unowned_allowed_fact",
                    f"{np}.tool_policy.allowed_facts",
                    f"NPC {npc.id!r} has {fid!r} in allowed_facts but not in known_facts",
                )
            else:
                facts_revealable.add(fid)
        for flag in tp.allowed_flags:
            if flag not in flag_ids:
                add_error(
                    "dangling_ref", f"{np}.tool_policy.allowed_flags", f"Unknown flag {flag!r}"
                )
            else:
                flags_written.add(flag)
        for lid in tp.allowed_locations:
            if lid not in loc_ids:
                add_error(
                    "dangling_ref",
                    f"{np}.tool_policy.allowed_locations",
                    f"Unknown location {lid!r}",
                )

        # Lint: scoped tool enabled with empty allow-list.
        for tool_name in tp.allowed_tools:
            scope_attr = SCOPED_TOOLS.get(tool_name)
            if scope_attr and not getattr(tp, scope_attr):
                add_warning(
                    "empty_tool_scope",
                    f"{np}.tool_policy.{scope_attr}",
                    f"NPC {npc.id!r} allows tool {tool_name!r} but {scope_attr} is empty (fail-closed).",
                )

    # --- Event references ---
    for event in cartridge.events:
        ep = f"events.{event.id}"
        for idx, cond in enumerate(event.conditions):
            cp = f"{ep}.conditions[{idx}]"
            match cond:
                case ClockIsCondition(value=value):
                    if value not in phase_names:
                        try:
                            parse_clock_minutes(value)
                        except ValueError:
                            add_error(
                                "invalid_clock_ref",
                                cp,
                                f"clock_is value {value!r} is neither a valid HH:MM nor a declared clock phase",
                            )
                case PlayerAtCondition(location_id=lid):
                    if lid not in loc_ids:
                        add_error("dangling_ref", cp, f"Unknown location {lid!r}")
                case FlagSetCondition(flag=flag):
                    if flag not in flag_ids:
                        add_error("dangling_ref", cp, f"Unknown flag {flag!r}")
                    else:
                        flags_read.add(flag)
                case FactRevealedCondition(fact_id=fid):
                    if fid not in fact_ids:
                        add_error("dangling_ref", cp, f"Unknown fact {fid!r}")
                case NpcTrustGeCondition(npc_id=nid):
                    if nid not in npc_ids:
                        add_error("dangling_ref", cp, f"Unknown NPC {nid!r}")
                case NpcAtCondition(npc_id=nid, location_id=lid):
                    if nid not in npc_ids:
                        add_error("dangling_ref", cp, f"Unknown NPC {nid!r}")
                    if lid not in loc_ids:
                        add_error("dangling_ref", cp, f"Unknown location {lid!r}")
                case ItemInPlayerInvCondition(item_id=iid):
                    if iid not in item_ids:
                        add_error("dangling_ref", cp, f"Unknown item {iid!r}")

        for idx, action in enumerate(event.actions):
            ap = f"{ep}.actions[{idx}]"
            match action:
                case SetFlagAction(flag=flag):
                    if flag not in flag_ids:
                        add_error("dangling_ref", ap, f"Unknown flag {flag!r}")
                    else:
                        flags_written.add(flag)
                case MoveNpcAction(npc_id=nid, location_id=lid):
                    if nid not in npc_ids:
                        add_error("dangling_ref", ap, f"Unknown NPC {nid!r}")
                    if lid not in loc_ids:
                        add_error("dangling_ref", ap, f"Unknown location {lid!r}")
                case SpawnItemAction(item_id=iid, owner_type=ot, owner_id=oid):
                    if iid not in item_ids:
                        add_error("dangling_ref", ap, f"Unknown item {iid!r}")
                    else:
                        items_spawned.add(iid)
                    if ot == "location" and oid not in loc_ids:
                        add_error("dangling_ref", ap, f"Unknown location {oid!r}")
                    if ot == "npc" and oid not in npc_ids:
                        add_error("dangling_ref", ap, f"Unknown NPC {oid!r}")
                case RevealItemAction(item_id=iid):
                    if iid not in item_ids:
                        add_error("dangling_ref", ap, f"Unknown item {iid!r}")
                    else:
                        items_revealed.add(iid)
                case (
                    UnlockExitAction(location_id=lid, direction=direction)
                    | LockExitAction(location_id=lid, direction=direction)
                ):
                    target_loc = loc_map.get(lid)
                    if target_loc is None or direction not in target_loc.exits:
                        add_error("dangling_ref", ap, f"Unknown exit {lid}:{direction}")
                case EndGameAction():
                    has_end_game = True

    # --- Mystery solvability lints (warnings) ---

    # 1. Reachability from start_location
    if cartridge.config.start_location in loc_ids:
        visited: set[str] = {cartridge.config.start_location}
        queue: deque[str] = deque([cartridge.config.start_location])
        while queue:
            cur = queue.popleft()
            for exit_def in loc_map[cur].exits.values():
                if exit_def.to in loc_ids and exit_def.to not in visited:
                    visited.add(exit_def.to)
                    queue.append(exit_def.to)
        for loc in cartridge.locations:
            if loc.id not in visited:
                add_warning(
                    "unreachable_location",
                    f"locations.{loc.id}",
                    f"Location {loc.id!r} is unreachable from start_location {cartridge.config.start_location!r}.",
                )

    # 2. Flags written by nothing / read by nothing
    for flag in sorted(flag_ids):
        if flag not in flags_written:
            add_warning(
                "unwritten_flag",
                f"flags.{flag}",
                f"Flag {flag!r} is never modified by any event, item use, or NPC tool_policy.",
            )
        if flag not in flags_read:
            add_warning(
                "unread_flag",
                f"flags.{flag}",
                f"Flag {flag!r} is never checked by any event condition or item use.",
            )

    # 3. Facts nobody knows or can reveal
    for fact in cartridge.facts:
        if fact.id not in facts_known and fact.id not in facts_revealable:
            add_warning(
                "orphan_fact",
                f"facts.{fact.id}",
                f"Fact {fact.id!r} is not known by any NPC and not revealed by any item use.",
            )
        elif fact.id not in facts_revealable:
            add_warning(
                "unrevealable_fact",
                f"facts.{fact.id}",
                f"Fact {fact.id!r} cannot be formally revealed by any NPC or item use.",
            )

    # 4. Hidden items with no reveal_item, unplaced items with no spawn_item
    for item in cartridge.items:
        if item.hidden and item.id not in items_revealed:
            add_warning(
                "unrevealed_hidden_item",
                f"items.{item.id}",
                f"Hidden item {item.id!r} has no reveal_item action or item-use reveal.",
            )
        if item.owner_type == "unplaced" and item.id not in items_spawned:
            add_warning(
                "unspawned_item",
                f"items.{item.id}",
                f"Unplaced item {item.id!r} has no spawn_item event action.",
            )

    # 5. Events with unsatisfiable conditions (flag never changes from initial value or unrevealable fact)
    for event in cartridge.events:
        for idx, cond in enumerate(event.conditions):
            if isinstance(cond, FlagSetCondition) and cond.flag in flag_ids:
                initial = cartridge.flags[cond.flag]
                if cond.value != initial and cond.flag not in flags_written:
                    add_warning(
                        "unsatisfiable_event",
                        f"events.{event.id}.conditions[{idx}]",
                        f"Event {event.id!r} requires flag {cond.flag!r}=={cond.value}, which never changes from {initial}.",
                    )
            if isinstance(cond, FactRevealedCondition) and cond.value and cond.fact_id in fact_ids:
                if cond.fact_id not in facts_revealable:
                    add_warning(
                        "unsatisfiable_event",
                        f"events.{event.id}.conditions[{idx}]",
                        f"Event {event.id!r} requires fact {cond.fact_id!r} to be revealed, but nothing can reveal it.",
                    )

    # 6. No end_game event
    if not has_end_game:
        add_warning(
            "no_ending",
            "events",
            "Cartridge defines no end_game event action.",
        )

    return ValidationReport(
        valid=(len(errors) == 0),
        cartridge_id=cartridge.id,
        errors=errors,
        warnings=warnings,
    )
