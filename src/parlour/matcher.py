"""Scoped natural noun matching with deterministic priority and tie-detection."""

from __future__ import annotations

import re
from dataclasses import dataclass

_ARTICLES = {"a", "an", "the"}
_TOKEN_RE = re.compile(r"[a-z0-9_]+")


@dataclass(frozen=True)
class Candidate:
    id: str
    name: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class MatchResult:
    match: Candidate | None = None
    ambiguous: tuple[Candidate, ...] = ()

    @property
    def is_ambiguous(self) -> bool:
        return len(self.ambiguous) > 1

    def disambiguation_prompt(self) -> str:
        names = [c.name for c in self.ambiguous]
        if len(names) == 2:
            return f"Which do you mean: {names[0]} or {names[1]}?"
        return f"Which do you mean: {', '.join(names[:-1])}, or {names[-1]}?"


def _normalize_phrase(text: str) -> str:
    tokens = [t for t in _TOKEN_RE.findall(text.lower()) if t not in _ARTICLES]
    return " ".join(tokens)


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _ARTICLES]


def _score_candidate(
    query_raw: str, query_norm: str, query_tokens: list[str], cand: Candidate
) -> int | None:
    """Return lower rank number for better match (0 best), or None if no match.

    Priority:
    0: exact name (case-insensitive, ignoring articles)
    1: exact id (or exact alias)
    2: all query tokens match whole words of name (or alias)
    3: all query tokens match prefixes/substrings of words in name/id/alias
    """
    if not query_norm:
        return None

    name_norm = _normalize_phrase(cand.name)
    if query_norm == name_norm or query_raw.strip().lower() == cand.name.strip().lower():
        return 0

    id_lower = cand.id.lower()
    alias_norms = [_normalize_phrase(a) for a in cand.aliases]
    if query_raw.strip().lower() == id_lower or query_norm == _normalize_phrase(id_lower):
        return 1
    if query_norm in alias_norms:
        return 1

    if not query_tokens:
        return None

    name_words = _tokens(cand.name)
    alias_words = [w for a in cand.aliases for w in _tokens(a)]
    all_whole_words = set(name_words) | set(alias_words) | set(_tokens(cand.id))

    if all(qt in all_whole_words for qt in query_tokens):
        return 2

    # Partial word match (substring of any word in name/aliases/id)
    search_pool = name_words + alias_words + _tokens(cand.id)
    if search_pool and all(any(qt in word for word in search_pool) for qt in query_tokens):
        return 3

    return None


def match_entity(query: str, candidates: list[Candidate]) -> MatchResult:
    """Match a player noun query against reachable candidates only."""
    q_norm = _normalize_phrase(query)
    q_tokens = _tokens(query)
    if not q_norm:
        return MatchResult()

    best_rank: int | None = None
    best_matches: list[Candidate] = []

    for cand in candidates:
        rank = _score_candidate(query, q_norm, q_tokens, cand)
        if rank is None:
            continue
        if best_rank is None or rank < best_rank:
            best_rank = rank
            best_matches = [cand]
        elif rank == best_rank:
            best_matches.append(cand)

    if len(best_matches) == 1:
        return MatchResult(match=best_matches[0])
    if len(best_matches) > 1:
        return MatchResult(ambiguous=tuple(best_matches))
    return MatchResult()
