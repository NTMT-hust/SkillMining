"""Deterministic bilingual skill matching with auditable character spans."""

from __future__ import annotations

import csv
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SkillEntry:
    canonical: str
    aliases: tuple[str, ...]
    category: str = ""


@dataclass(frozen=True)
class SkillMention:
    canonical: str
    alias: str
    category: str
    start: int
    end: int


class SkillMatcher:
    """Match dictionary aliases, preferring the longest non-overlapping matches.

    The returned offsets refer to the original input string. Matching is
    case-insensitive and treats whitespace between alias words as flexible.
    Word boundaries include ``+``, ``#`` and ``.`` so aliases such as ``C``
    do not spuriously match ``C++`` or ``C#``.
    """

    def __init__(self, entries: list[SkillEntry]) -> None:
        self._patterns: list[tuple[str, str, str, re.Pattern[str]]] = []
        seen: dict[str, str] = {}
        for entry in entries:
            if not entry.canonical.strip():
                raise ValueError("A skill entry needs a canonical label.")
            for alias in entry.aliases:
                alias = alias.strip()
                if not alias:
                    continue
                key = " ".join(alias.casefold().split())
                previous = seen.get(key)
                if previous and previous != entry.canonical:
                    raise ValueError(
                        f"Alias {alias!r} maps to both {previous!r} and "
                        f"{entry.canonical!r}. Resolve it in the dictionary first."
                    )
                seen[key] = entry.canonical
                words = alias.split()
                expression = r"(?<![\w+#.])" + r"\s+".join(
                    re.escape(word) for word in words
                ) + r"(?![\w+#.])"
                self._patterns.append((
                    entry.canonical, alias, entry.category, re.compile(expression, re.IGNORECASE)
                ))

    def find(self, text: str) -> list[SkillMention]:
        """Return deterministic, non-overlapping matches ordered by text position."""
        candidates: list[SkillMention] = []
        for canonical, alias, category, pattern in self._patterns:
            candidates.extend(
                SkillMention(canonical, alias, category, match.start(), match.end())
                for match in pattern.finditer(text)
            )

        candidates.sort(key=lambda hit: (hit.start, -(hit.end - hit.start), hit.canonical))
        selected: list[SkillMention] = []
        end = -1
        for candidate in candidates:
            if candidate.start < end:
                continue
            selected.append(candidate)
            end = candidate.end
        return selected

    def skills(self, text: str) -> set[str]:
        """Return canonical skills mentioned at least once in the text."""
        return {mention.canonical for mention in self.find(text)}


def normalize_alias_key(surface: str) -> str:
    """Normalize whitespace, PhoBERT underscores, and case for alias lookup."""
    cleaned = surface.replace("_", " ").strip()
    cleaned = re.sub(r"^[,;:()\[\]{}\"'`]+|[,;:()\[\]{}\"'`]+$", "", cleaned)
    return " ".join(cleaned.casefold().split())


class SkillNormalizer:
    """Map extracted surface spans (from M1 or M2) to canonical dictionary skills."""

    def __init__(self, entries: Sequence[SkillEntry]) -> None:
        self._by_alias: dict[str, tuple[str, str, str]] = {}
        for entry in entries:
            canonical = entry.canonical.strip()
            if not canonical:
                raise ValueError("A skill entry needs a canonical label.")
            for raw_alias in (canonical, *entry.aliases):
                alias = raw_alias.strip()
                if not alias:
                    continue
                key = normalize_alias_key(alias)
                if not key:
                    continue
                existing = self._by_alias.get(key)
                if existing and existing[0] != canonical:
                    raise ValueError(
                        f"Alias {alias!r} maps to both {existing[0]!r} and "
                        f"{canonical!r}. Resolve it in the dictionary first."
                    )
                self._by_alias.setdefault(key, (canonical, entry.category, alias))

    def resolve(self, surface: str) -> tuple[str, str, str] | None:
        """Return (canonical, category, matched_alias) or None when unmapped."""
        key = normalize_alias_key(surface)
        return self._by_alias.get(key) if key else None

    def contains(self, surface: str) -> bool:
        return self.resolve(surface) is not None


def read_dictionary(path: Path) -> list[SkillEntry]:
    """Read a versioned skill dictionary CSV with canonical, aliases, and category."""
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        required = {"canonical", "aliases"}
        if not rows.fieldnames or not required.issubset(rows.fieldnames):
            raise ValueError(
                "Dictionary CSV needs columns: canonical, aliases; category is optional."
            )
        return [
            SkillEntry(
                canonical=(row.get("canonical") or "").strip(),
                aliases=tuple(
                    alias.strip()
                    for alias in (row.get("aliases") or "").split("|")
                    if alias.strip()
                ),
                category=(row.get("category") or "").strip(),
            )
            for row in rows
        ]

