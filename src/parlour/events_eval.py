"""Deterministic scripted event evaluation routed through the single ActionGate."""

from __future__ import annotations

from parlour.gate import (
    ActionGate,
    EndGame,
    MarkEventFired,
    MoveNpc,
    RevealItem,
    SetExitLock,
    SetFlag,
    SpawnItem,
)
from parlour.models.cartridge import (
    Cartridge,
    ClockIsCondition,
    EndGameAction,
    EventCondition,
    EventDef,
    FactRevealedCondition,
    FlagSetCondition,
    ItemInPlayerInvCondition,
    LockExitAction,
    MoveNpcAction,
    NarrateAction,
    NpcAtCondition,
    NpcTrustGeCondition,
    PlayerAtCondition,
    RevealItemAction,
    SetFlagAction,
    SpawnItemAction,
    TurnGeCondition,
    UnlockExitAction,
)
from parlour.models.events import GameEvent, NarrationEvent
from parlour.models.state import WorldState
from parlour.sanitize import sanitize_text


def check_condition(cartridge: Cartridge, state: WorldState, cond: EventCondition) -> bool:
    match cond:
        case ClockIsCondition(value=value):
            clock_str = cartridge.config.clock.format_time(state.minutes_elapsed)
            phase = cartridge.config.clock.current_phase(state.minutes_elapsed)
            return value == clock_str or (phase is not None and value == phase)
        case PlayerAtCondition(location_id=location_id):
            return state.player_location == location_id
        case FlagSetCondition(flag=flag, value=value):
            return state.flags.get(flag, False) is value
        case FactRevealedCondition(fact_id=fact_id, value=value):
            return (fact_id in state.revealed_facts) is value
        case NpcTrustGeCondition(npc_id=npc_id, value=value):
            npc_state = state.npcs.get(npc_id)
            return npc_state is not None and npc_state.trust >= value
        case NpcAtCondition(npc_id=npc_id, location_id=location_id):
            npc_state = state.npcs.get(npc_id)
            return npc_state is not None and npc_state.location_id == location_id
        case ItemInPlayerInvCondition(item_id=item_id, value=value):
            placement = state.item_locations.get(item_id)
            held = placement is not None and placement.owner_type == "player"
            return held is value
        case TurnGeCondition(value=value):
            return state.turn >= value
        case _:
            return False


def conditions_met(cartridge: Cartridge, state: WorldState, event: EventDef) -> bool:
    return all(check_condition(cartridge, state, c) for c in event.conditions)


def evaluate_events(
    gate: ActionGate,
    *,
    clock_advanced: bool,
) -> list[GameEvent]:
    """Evaluate scripted events with Chronicle's deterministic snapshot semantics.

    Rules:
    - Evaluate in deterministic event ID order.
    - `once=True` fires at most once.
    - `once=False` only evaluates when `clock_advanced=True`.
    - Snapshot eligible events before executing any actions; re-check each event's
      conditions right before firing so side effects wait for next turn and undone
      preconditions skip cleanly.
    - The first `end_game` terminates immediately; nothing after it executes.
    """
    cartridge = gate.cartridge
    state = gate.state
    if state.game_over:
        return []

    ordered = sorted(cartridge.events, key=lambda e: e.id)

    # Snapshot eligible events before running the pass.
    eligible: list[EventDef] = []
    for event in ordered:
        if event.once and event.id in state.fired_events:
            continue
        if not event.once and not clock_advanced:
            continue
        if conditions_met(cartridge, state, event):
            eligible.append(event)

    emitted: list[GameEvent] = []
    for event in eligible:
        if gate.state.game_over:
            break
        if event.once and event.id in gate.state.fired_events:
            continue
        # Re-check right before firing.
        if not conditions_met(cartridge, gate.state, event):
            continue

        if event.once:
            gate.apply(MarkEventFired(event_id=event.id))

        for action in event.actions:
            if gate.state.game_over:
                break
            match action:
                case NarrateAction(text=text):
                    emitted.append(NarrationEvent(text=sanitize_text(text), style="event"))
                case SetFlagAction(flag=flag, value=value):
                    res = gate.apply(SetFlag(flag=flag, value=value))
                    emitted.extend(res.events)
                case MoveNpcAction(npc_id=npc_id, location_id=location_id):
                    res = gate.apply(MoveNpc(npc_id=npc_id, location_id=location_id))
                    emitted.extend(res.events)
                case SpawnItemAction(
                    item_id=item_id, owner_type=owner_type, owner_id=owner_id
                ):
                    res = gate.apply(
                        SpawnItem(item_id=item_id, owner_type=owner_type, owner_id=owner_id)
                    )
                    emitted.extend(res.events)
                case RevealItemAction(item_id=item_id):
                    res = gate.apply(RevealItem(item_id=item_id))
                    emitted.extend(res.events)
                case UnlockExitAction(location_id=location_id, direction=direction):
                    res = gate.apply(
                        SetExitLock(location_id=location_id, direction=direction, locked=False)
                    )
                    emitted.extend(res.events)
                case LockExitAction(location_id=location_id, direction=direction):
                    res = gate.apply(
                        SetExitLock(location_id=location_id, direction=direction, locked=True)
                    )
                    emitted.extend(res.events)
                case EndGameAction(
                    ending_id=ending_id, title=title, text=text, outcome=outcome
                ):
                    res = gate.apply(
                        EndGame(
                            ending_id=ending_id,
                            title=title,
                            text=text,
                            outcome=outcome,
                        )
                    )
                    emitted.extend(res.events)
                    return emitted

    return emitted
