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
