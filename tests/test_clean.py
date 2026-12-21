from puls_rag.clean import clean, to_document


def test_strips_html_and_builds_lead_sentence(raw_events):
    doc = to_document(raw_events[0])
    assert doc is not None
    assert "<b>" not in doc.page_content and "<p>" not in doc.page_content
    # facts front-loaded in the first line
    first_line = doc.page_content.splitlines()[0]
    assert "Concert de jazz" in first_line
    assert "Le Transbordeur" in first_line and "Lyon" in first_line
    assert "2026-06-01" in first_line


def test_metadata_carries_citation_fields(raw_events):
    doc = to_document(raw_events[0])
    assert doc.metadata["uid"] == "e1"
    assert doc.metadata["city"] == "Lyon"
    assert doc.metadata["url"] == "https://openagenda.com/e1"
    assert doc.metadata["date"] == "2026-06-01"


def test_titleless_events_are_dropped(raw_events):
    docs = clean(raw_events)
    uids = {d.metadata["uid"] for d in docs}
    assert uids == {"e1", "e2"}  # e3 had no title


def test_falls_back_to_short_description_when_no_long(raw_events):
    doc = to_document(raw_events[1])
    assert "photographie contemporaine" in doc.page_content


def test_occurrence_days_and_end_date_are_kept(raw_events):
    row = {**raw_events[0], "lastdate_end": "2026-06-03T22:00:00+02:00", "location_department": "Rhône",
           "timings": '[{"begin": "2026-06-01T20:00:00+02:00", "end": "2026-06-03T01:00:00+02:00"}]'}
    doc = to_document(row)
    assert doc.metadata["days"] == ["2026-06-01", "2026-06-02", "2026-06-03"]
    assert doc.metadata["date_end"] == "2026-06-03"
    assert doc.metadata["department"] == "Rhône"
    assert "du 2026-06-01 au 2026-06-03" in doc.page_content.splitlines()[0]


def test_malformed_timings_do_not_break_cleaning(raw_events):
    doc = to_document({**raw_events[0], "timings": "not json"})
    assert doc is not None and doc.metadata["days"] == []
