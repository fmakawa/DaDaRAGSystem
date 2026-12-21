"""Turn raw OpenAgenda records into clean LangChain Documents.

WHY a dedicated step (and not cleaning inside the embedder): retrieval quality is decided here, not in
the model. Three things matter for a QA-over-events corpus:

  1. A stable, human-readable text per event, with the facts a question will ask about (what, when,
     where) in the FIRST sentence — early tokens dominate a chunk embedding.
  2. Metadata kept OUT of the embedded text but carried ON the Document, so we can cite the event
     (title, city, date, url) in the answer without the model having to echo it back from the text.
  3. HTML stripped. OpenAgenda long descriptions are HTML; embedding raw tags wastes the context and
     pollutes similarity.
"""
from __future__ import annotations

import json
import re
from datetime import date, timedelta
from html import unescape
from typing import Any

from langchain_core.documents import Document

_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")


def _text(raw_html: str | None) -> str:
    if not raw_html:
        return ""
    return _WS.sub(" ", unescape(_TAG.sub(" ", raw_html))).strip()


def _best_description(row: dict[str, Any]) -> str:
    # long description if present (richer), else the short one.
    return _text(row.get("longdescription_fr")) or _text(row.get("description_fr"))


def _days(timings: str | None) -> list[str]:
    """Every day the event actually takes place (YYYY-MM-DD), from OpenAgenda's `timings` JSON.

    A weekly event running for two years has a start and end date that cover every weekend between;
    only the timings say which days it is really on.
    """
    days: set[str] = set()
    try:
        for slot in json.loads(timings or "[]"):
            first = date.fromisoformat(slot["begin"][:10])
            last = date.fromisoformat(slot.get("end", slot["begin"])[:10])
            for i in range(min((last - first).days, 731) + 1):
                days.add((first + timedelta(days=i)).isoformat())
    except (ValueError, KeyError, TypeError):
        return []  # malformed: the date filter falls back to the start/end range
    return sorted(days)


def to_document(row: dict[str, Any]) -> Document | None:
    title = _text(row.get("title_fr"))
    if not title:
        return None  # an event with no title is noise; drop it rather than embed an empty string

    city = _text(row.get("location_city"))
    venue = _text(row.get("location_name"))
    when = (row.get("firstdate_begin") or "")[:10]  # YYYY-MM-DD
    until = (row.get("lastdate_end") or "")[:10] or when
    desc = _best_description(row)
    keywords = row.get("keywords_fr") or []
    kw = ", ".join(k for k in keywords if isinstance(k, str))

    # Lead sentence front-loads the queryable facts; description follows for depth.
    if when and until != when:
        dates = f" (du {when} au {until})"
    else:
        dates = f" (le {when})" if when else ""
    head = f"{title} — {venue}, {city}{dates}."
    body = f"{head}\n{desc}"
    if kw:
        body += f"\nMots-clés : {kw}."

    return Document(
        page_content=body.strip(),
        metadata={
            "uid": row.get("uid", ""),
            "title": title,
            "city": city,
            "venue": venue,
            "date": when,
            "date_end": until,
            "days": _days(row.get("timings")),
            "department": _text(row.get("location_department")),
            "url": row.get("canonicalurl", ""),
        },
    )


def clean(rows: list[dict[str, Any]]) -> list[Document]:
    docs = [d for d in (to_document(r) for r in rows) if d is not None]
    # Drop near-empty bodies (title-only events with no description add nothing to retrieval).
    return [d for d in docs if len(d.page_content) >= 40]
