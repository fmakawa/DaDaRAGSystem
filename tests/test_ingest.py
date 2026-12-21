from datetime import date

import pytest

from puls_rag import ingest
from puls_rag.config import Settings

TODAY = date(2026, 12, 21)


def _fake_export(monkeypatch, upcoming, past_per_call=2):
    calls = []

    def export(client, where, order_by, limit):
        calls.append((where, order_by, limit))
        if "firstdate_begin <=" in where:  # the upcoming query
            return upcoming[:limit]
        n = len(calls)
        return [{"uid": f"past-{n}-{i}"} for i in range(min(limit, past_per_call))]

    monkeypatch.setattr(ingest, "_export", export)
    return calls


def test_area_matches_region_or_any_department():
    area = ingest._area("Île-de-France", ["Paris", "Val-d'Oise"])
    assert area == '(location_region="Île-de-France" or location_department in ("Paris","Val-d\'Oise"))'


def test_upcoming_come_first_and_past_fills_the_rest(monkeypatch):
    upcoming = [{"uid": f"up-{i}"} for i in range(5)]
    calls = _fake_export(monkeypatch, upcoming)
    rows = ingest.fetch_events("Île-de-France", ["Paris"], 365, 365, 20, today=TODAY)
    assert [r["uid"] for r in rows[:5]] == [f"up-{i}" for i in range(5)]
    assert len(rows) > 5
    first_where = calls[0][0]
    assert "lastdate_end >= date'2026-12-21'" in first_where
    assert "firstdate_begin <= date'2027-12-21'" in first_where
    # the past is split into 12 slices whose quotas add up to what was left (20 - 5)
    assert len(calls) == 13 and sum(c[2] for c in calls[1:]) == 15


def test_past_slices_cover_the_lookback_without_gaps(monkeypatch):
    calls = _fake_export(monkeypatch, [])
    ingest.fetch_events("Île-de-France", [], 365, 365, 120, today=TODAY)
    bounds = [w.split("lastdate_end >= date'")[1].split("'")[0] for w, *_ in calls[1:]]
    ends = [w.split("lastdate_end < date'")[1].split("'")[0] for w, *_ in calls[1:]]
    assert bounds[0] == "2025-12-21" and ends[-1] == "2026-12-21"
    assert bounds[1:] == ends[:-1]  # each slice starts where the previous one ended


def test_duplicates_are_dropped_and_the_cap_holds(monkeypatch):
    upcoming = [{"uid": "a"}, {"uid": "a"}, {"uid": "b"}]
    _fake_export(monkeypatch, upcoming, past_per_call=0)
    rows = ingest.fetch_events("Île-de-France", [], 365, 365, 3, today=TODAY)
    assert [r["uid"] for r in rows] == ["a", "b"]


def test_no_past_query_when_upcoming_fills_the_cap(monkeypatch):
    calls = _fake_export(monkeypatch, [{"uid": str(i)} for i in range(10)])
    rows = ingest.fetch_events("Île-de-France", [], 365, 365, 10, today=TODAY)
    assert len(rows) == 10 and len(calls) == 1


def test_defaults_target_the_paris_region_and_english():
    s = Settings(_env_file=None)
    assert s.event_region == "Île-de-France"
    assert "Paris" in s.departments and len(s.departments) == 8
    assert s.answer_language == "English"
    with pytest.raises(ValueError):
        Settings(chunk_size=100, chunk_overlap=100, _env_file=None)
