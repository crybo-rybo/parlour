# Parlour — Next Up (Playtest Findings)

Captured from live local-LLM playtesting of *The Velvet Ledger*:

1. **Inventory anti-hallucination rule (`src/parlour/llm/prompts.py`)**
   - Explicitly instruct NPCs to check `Your inventory` in `[Context]` and **never** claim to hold, offer, or hand over an item they aren't carrying (or when `give_item` isn't in `allowed_tools`).
   - Example caught live: Arthur Brennan (empty inventory, no `give_item`) sycophantically pretended to hand over the brass study key (`brass_study_key` belongs to Thomas Hale).
2. **Surface LLM fallback reasons (`src/parlour/llm/session.py` / `src/parlour/cli.py`)**
   - When inference fails (e.g., HTTP 404 for an unpulled model like `qwen3:8b`, or connection refused) and degrades to `(stub)`, emit a subtle system warning explaining *why* instead of silently stubbing.
   - Optionally check model availability / endpoint health at startup when `--model` or `PARLOUR_MODEL` is set.
3. **Cartridge & authoring polish (`cartridges/the-velvet-ledger/cartridge.json`, `skills/parlour-author/SKILL.md`)**
   - Mention in Arthur Brennan's backstory that Steward Thomas Hale holds the spare Vault Study key so he redirects players accurately.
   - Add an authoring tip to `parlour-author` about explicitly noting who *doesn't* hold key items (and who does) to prevent sycophantic item hallucination.
   - Update `README.md` example model names if desired (e.g., `gemma4:12b --disable-reasoning`, `qwen3.5:9b`).
