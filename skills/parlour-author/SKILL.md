---
name: parlour-author
description: Author, validate, and QA-playtest Parlour v1 mystery and social-deduction cartridges (cartridge.json) using the Parlour CLI.
---

# Authoring Parlour Cartridges

Parlour is a fantasy console for **bounded rooms, clues, secrets, persuasion, lying NPCs, and narrative puzzles** (*Obra Dinn* / *Her Story* / *Event[0]* in the CLI). Cartridges are **untrusted data-only JSON** (`cartridge.json`) — never code or scripts.

## 1. Design Rules for Great Mysteries

1. **Stay bounded and tight.** Aim for **4–6 rooms**, **2–4 NPCs**, **4–8 items**, and **2–4 endings** (~10–20 minutes of play).
2. **Design a clear mystery graph first:**
   - **Physical clues** (items, room `details`, `use <item> on <target>`) -> **Leverage** (`show`/`give` or `use` on an NPC, or dialogue confrontation) -> **Reveals** (`fact_revealed`, `flag_set`, `unlock_exit`, `reveal_item`) -> **Endings** (`end_game`).
3. **Never soft-lock on an 8B model.**
   - Local 8B models (like `qwen3:8b`) are great at character voice, mood, trust, and calling **1–2 tightly scoped tools** per turn, but unreliable at chaining 3 bookkeeping tools in one turn.
   - Let **deterministic player verbs** (`examine`, `take`, `use <item> on <target>`, `show`, `give`) carry the mechanical spine so the mystery is solvable even in offline stub mode, while LLM dialogue makes persuasion, lies, and social breakthroughs shine!
4. **Least-privilege NPC `tool_policy`:**
   - Only enable the exact tools each NPC needs in `allowed_tools` (usually `say` + 1–3 others).
   - Every scoped tool (`give_item`, `take_item`, `inspect_item`, `reveal_knowledge`, `set_flag`, `move_self`) is **fail-closed**: if its `allowed_*` list is empty, it is denied.
   - Every fact in `allowed_facts` MUST also appear in the NPC's `known_facts`.
   - Set realistic `trust_reveal_threshold` values (e.g., initial `trust: 35`, threshold `65`, `max_trust_delta: 20` so 2 good conversational turns unlock a secret).
   - **Never put a trust-gated secret inside `backstory`!** `backstory` is always in the system prompt from Turn 0, while `secret` is only injected once `trust >= trust_reveal_threshold`. Keep confessions and guarded hiding spots strictly in `secret`.
   - When an NPC has `set_flag` or `give_item`, name the exact condition in their `goals` so small models know when to trigger it.
5. **Single source of truth & clean IDs:**
   - All IDs must match `^[a-z0-9][a-z0-9_-]{0,63}$`.
   - Every flag used anywhere MUST be declared in top-level `flags` with its initial boolean value.
   - Every hidden item (`hidden: true`) MUST have a `reveal_item` event action or `item.use_targets[].reveal_items`.
   - Every unplaced item (`owner_type: "unplaced"`) MUST have a `spawn_item` event action.
   - Provide `stub_responses` (2–3 atmospheric fallback lines) on every NPC so offline/stub playtests feel coherent.

## 2. Authoring Workflow

1. **Inspect the authoritative schema:**
   ```bash
   parlour schema
   ```
2. **Write `<your-cartridge-dir>/cartridge.json`** following the schema (see `cartridges/the-velvet-ledger/cartridge.json` for a complete reference example).
3. **Validate strictly (schema + cross-refs + mystery linter):**
   ```bash
   parlour validate --json --strict <your-cartridge-dir>
   ```
   Fix all errors AND warnings (unreachable rooms, unwritten/unread flags, unrevealable facts, empty tool scopes, unrevealed hidden items).
4. **Deterministic stub walkthrough QA (`--headless --json`):**
   Pipe a full winning walkthrough via stdin and verify the `ending` event fires with the expected `ending_id` and `outcome`:
   ```bash
   printf "go west\ntake letter opener\nuse letter opener on coat rack\n...\nquit\n" \
     | parlour play --headless --json <your-cartridge-dir>
   ```
5. **Live local-LLM interrogation QA (when an Ollama / OpenAI-compatible model is available):**
   ```bash
   printf "talk hale\nI found a wax seal outside the study.\nbye\nquit\n" \
     | parlour play --headless --json --model qwen3:8b --disable-reasoning <your-cartridge-dir>
   ```
   Check that NPCs stay in character, don't leak secrets before `trust_reveal_threshold`, and use their scoped tools reliably.
6. **Install for the player:**
   ```bash
   parlour install <your-cartridge-dir>
   parlour run <cartridge-id>
   ```
