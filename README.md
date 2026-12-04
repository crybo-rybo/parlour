# Parlour

A fantasy console for **LLM-driven social-deduction, mystery, and character-driven text adventures** in the terminal.

Creators — and AI coding agents guided by [`skills/parlour-author/SKILL.md`](skills/parlour-author/SKILL.md) — author portable, data-only JSON **cartridges**. Parlour provides the deterministic world engine, single action gate, local/cloud OpenAI-compatible LLM NPC sessions, atomic saves, mystery linter, headless NDJSON mode, and Rich terminal UI.

## Quickstart

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
# Install dependencies
uv sync

# Validate the included starter mystery
uv run parlour validate --strict cartridges/the-velvet-ledger

# Play offline (deterministic stub mode)
uv run parlour play cartridges/the-velvet-ledger

# Play with a local Ollama model (or any OpenAI-compatible endpoint)
PARLOUR_MODEL=qwen3:8b PARLOUR_DISABLE_REASONING=1 \
  uv run parlour play cartridges/the-velvet-ledger

# Or pass flags directly
uv run parlour play cartridges/the-velvet-ledger \
  --model qwen3:8b \
  --base-url http://localhost:11434/v1 \
  --disable-reasoning
```

## CLI Commands

| Command | Description |
|---|---|
| `parlour play <path\|id>` | Play interactively (Rich CLI) or with `--headless --json` for scripts/agents |
| `parlour run <id\|path>` | Alias for `play` targeting installed cartridges |
| `parlour validate [--json] [--strict] <path>` | Validate schema, cross-references, and mystery solvability lints |
| `parlour schema` | Export the authoritative JSON Schema for Parlour v1 cartridges |
| `parlour install <path>` | Validate and install a cartridge into `~/.parlour/cartridges/` |
| `parlour list` | List installed cartridges |

## Environment Variables

- `PARLOUR_MODEL` — Model name (e.g. `qwen3:8b`, `gpt-4o-mini`). If unset, Parlour runs in offline stub mode.
- `PARLOUR_BASE_URL` — OpenAI-compatible API base URL (defaults to `http://localhost:11434/v1`).
- `PARLOUR_API_KEY` — API key (defaults to `ollama`).
- `PARLOUR_DISABLE_REASONING` — Set to `1` to send `reasoning_effort: "none"` for thinking models.
- `PARLOUR_TIMEOUT` — HTTP request timeout in seconds (default `60`).

## Development

```bash
uv run pytest
uv run ruff check src tests
```
