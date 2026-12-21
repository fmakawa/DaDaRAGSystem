"""Fetch public events from OpenAgenda via the OpenDataSoft Explore API v2.1.

WHY this source: the course brief points at OpenAgenda. OpenDataSoft hosts a public mirror dataset,
`evenements-publics-openagenda`, with no API key and a documented query language (ODSQL).

WHY the exports endpoint: the records endpoint stops at offset 10,000, the export does not.

WHICH events: a region (and its departments), in a window around today.
  1. Everything ongoing or starting within EVENT_HORIZON_DAYS comes first, soonest first.
  2. What is left of MAX_EVENTS is filled with past events, spread evenly over the lookback months,
     so one busy month cannot take the whole budget.
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import httpx

BASE = "https://public.opendatasoft.com/api/explore/v2.1"
DATASET = "evenements-publics-openagenda"
PAST_SLICES = 12

# Only the fields the pipeline uses. Keep this list and clean.py's reader in sync.
FIELDS = [
    "uid", "title_fr", "description_fr", "longdescription_fr", "keywords_fr",
    "firstdate_begin", "lastdate_end", "timings", "location_name", "location_address",
    "location_city", "location_department", "location_region", "canonicalurl",
]


def _quote(value: str) -> str:
    return '"' + value.replace('"', "") + '"'


def _area(region: str, departments: list[str]) -> str:
    clauses = [f"location_region={_quote(region)}"]
    if departments:
        clauses.append(f"location_department in ({','.join(map(_quote, departments))})")
    return "(" + " or ".join(clauses) + ")"


def _export(client: httpx.Client, where: str, order_by: str, limit: int) -> list[dict[str, Any]]:
    params = {"select": ",".join(FIELDS), "where": where, "order_by": order_by, "limit": limit}
    r = client.get(f"{BASE}/catalog/datasets/{DATASET}/exports/json", params=params, timeout=300.0)
    r.raise_for_status()
    return r.json()


def fetch_events(
    region: str,
    departments: list[str],
    lookback_days: int,
    horizon_days: int,
    max_events: int,
    today: date | None = None,
) -> list[dict[str, Any]]:
    today = today or date.today()
    area = _area(region, departments)
    with httpx.Client(headers={"User-Agent": "puls-rag-poc/0.1 (study project)"}) as client:
        rows = _export(
            client,
            f"{area} and lastdate_end >= date'{today.isoformat()}' "
            f"and firstdate_begin <= date'{(today + timedelta(days=horizon_days)).isoformat()}'",
            "firstdate_begin",
            max_events,
        )
        remaining = max_events - len(rows)
        slices = min(PAST_SLICES, lookback_days)
        if remaining > 0 and slices > 0:
            start = today - timedelta(days=lookback_days)
            edges = [start + timedelta(days=lookback_days * i // slices) for i in range(slices + 1)]
            for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
                quota = (remaining * (i + 1)) // slices - (remaining * i) // slices
                if quota:
                    rows += _export(
                        client,
                        f"{area} and lastdate_end >= date'{lo.isoformat()}' "
                        f"and lastdate_end < date'{hi.isoformat()}'",
                        "lastdate_end desc",
                        quota,
                    )
    seen: set[str] = set()
    deduped = []
    for row in rows:
        uid = row.get("uid")
        if uid and uid in seen:
            continue
        if uid:
            seen.add(uid)
        deduped.append(row)
    return deduped[:max_events]


def save_raw(rows: list[dict[str, Any]], raw_path: Path) -> Path:
    raw_path.mkdir(parents=True, exist_ok=True)
    out = raw_path / "events.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def load_raw(raw_path: Path) -> list[dict[str, Any]]:
    src = raw_path / "events.json"
    if not src.exists():
        raise FileNotFoundError(f"No raw events at {src}. Run `python scripts/fetch_events.py` first.")
    return json.loads(src.read_text(encoding="utf-8"))
