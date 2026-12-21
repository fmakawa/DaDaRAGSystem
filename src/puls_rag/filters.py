"""Read the place and the dates out of a question, so retrieval can filter on them.

WHY: vector similarity treats "à Versailles" and "ce week-end" as loose topic hints. It happily returns
a similar event in another town or another year. Those two constraints are facts in the metadata, so
they are applied as filters and similarity only ranks what is left.

WHY rules and not an LLM call: deterministic, free, offline and testable. The cost is coverage: only
the French and English phrasings below are understood. Anything else falls back to "upcoming events,
anywhere in the region".
"""
from __future__ import annotations

import re
import unicodedata
from calendar import monthrange
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

_MONTHS = {
    name: number
    for names in (
        "janvier fevrier mars avril mai juin juillet aout septembre octobre novembre decembre",
        "january february march april may june july august september october november december",
    )
    for number, name in enumerate(names.split(), 1)
}
# Phrases that contain "Paris" but mean the whole region.
_WHOLE_REGION = re.compile(
    r"\b(region parisienne|region (of|around) paris|around paris|autour de paris|"
    r"paris region|pres de paris|near paris|ile de france)\b"
)
# A place only counts after one of these, so a town called "Us" does not match "tell us".
_PREPOSITION = r"(?:a|au|aux|in|at|sur|dans|de|d|en)"


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


@dataclass(frozen=True)
class Filters:
    start: date | None = None
    end: date | None = None
    cities: frozenset[str] = frozenset()
    departments: frozenset[str] = frozenset()

    def matches(self, meta: dict[str, Any]) -> bool:
        if self.cities or self.departments:
            if meta.get("city") not in self.cities and meta.get("department") not in self.departments:
                return False
        lo = self.start.isoformat() if self.start else "0000-00-00"
        hi = self.end.isoformat() if self.end else "9999-99-99"
        if meta.get("days"):
            return any(lo <= day <= hi for day in meta["days"])
        first = meta.get("date") or ""
        last = meta.get("date_end") or first
        if not first:
            return True  # an undated record is not ruled out
        return first <= hi and last >= lo


def _month(year: int, month: int) -> tuple[date, date]:
    return date(year, month, 1), date(year, month, monthrange(year, month)[1])


def _dates(q: str, today: date) -> tuple[date | None, date | None]:
    day = timedelta(days=1)
    monday = today - timedelta(days=today.weekday())
    if re.search(r"\b(aujourd hui|ce soir|today|tonight)\b", q):
        return today, today
    if re.search(r"\b(demain|tomorrow)\b", q):
        return today + day, today + day
    if re.search(r"\b(week ?end)\b", q):
        saturday = monday + 5 * day
        if re.search(r"\b(prochain|next)\b", q) and today >= saturday:
            saturday += 7 * day
        return max(today, saturday), saturday + day
    if re.search(r"\b(semaine prochaine|next week)\b", q):
        return monday + 7 * day, monday + 13 * day
    if re.search(r"\b(cette semaine|this week)\b", q):
        return today, monday + 6 * day
    if re.search(r"\b(mois prochain|next month)\b", q):
        following = _month(today.year, today.month)[1] + day
        return _month(following.year, following.month)
    if re.search(r"\b(ce mois|this month)\b", q):
        return today, _month(today.year, today.month)[1]
    found = re.search(rf"\b(?:en|in|for|de|d|au mois de) ({'|'.join(_MONTHS)})(?: (20\d\d))?\b", q)
    if found:
        month = _MONTHS[found[1]]
        # Without a year, a month means its next occurrence (this month included).
        year = int(found[2]) if found[2] else today.year + (month < today.month)
        return _month(year, month)
    if re.search(r"\b(dernier|derniere|passe|passee|passes|passees|last|past)\b", q):
        return None, today - day
    return today, None  # default: only what has not finished yet


def _places(q: str, names: Iterable[str]) -> frozenset[str]:
    return frozenset(
        name
        for name in names
        if _norm(name) and re.search(rf"\b{_PREPOSITION} {re.escape(_norm(name))}\b", q)
    )


def parse_filters(
    question: str, today: date, cities: Iterable[str], departments: Iterable[str]
) -> Filters:
    q = _norm(question)
    start, end = _dates(q, today)
    place_q = _WHOLE_REGION.sub(" ", q)
    found_cities = _places(place_q, cities)
    # "Paris" is both a city and a department; matching it as a city is enough.
    found_departments = _places(place_q, [d for d in departments if d != "Paris"])
    return Filters(start, end, found_cities, found_departments)
