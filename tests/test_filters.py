from datetime import date

from puls_rag.clean import to_document
from puls_rag.filters import Filters, parse_filters

TODAY = date(2026, 12, 21)  # a Monday
CITIES = {"Paris", "Versailles", "Us", "Saint-Denis"}
DEPARTMENTS = {"Paris", "Yvelines", "Seine-Saint-Denis"}


def _parse(question):
    return parse_filters(question, TODAY, CITIES, DEPARTMENTS)


def test_city_is_read_from_the_question():
    assert _parse("Quels concerts à Versailles ?").cities == {"Versailles"}
    assert _parse("Expos à Saint Denis").cities == {"Saint-Denis"}


def test_around_paris_means_the_whole_region():
    for question in ("concerts around Paris", "expos en région parisienne", "jazz près de Paris"):
        assert not _parse(question).cities, question


def test_short_town_name_needs_a_preposition():
    assert not _parse("tell us about concerts").cities


def test_date_phrases():
    weekend = _parse("what's on this weekend?")
    assert (weekend.start, weekend.end) == (date(2026, 12, 26), date(2026, 12, 27))
    month = _parse("concerts ce mois-ci")
    assert (month.start, month.end) == (TODAY, date(2026, 12, 31))
    march = _parse("festivals en mars")
    assert (march.start, march.end) == (date(2027, 3, 1), date(2027, 3, 31))


def test_default_is_upcoming_only():
    wanted = _parse("des concerts de jazz")
    assert (wanted.start, wanted.end) == (TODAY, None)


def test_occurrence_days_beat_the_overall_date_range():
    row = {
        "uid": "w", "title_fr": "Atelier mensuel", "location_city": "Paris",
        "description_fr": "Un atelier proposé une fois par mois.",
        "firstdate_begin": "2026-01-10T10:00:00+01:00", "lastdate_end": "2027-06-10T12:00:00+02:00",
        "timings": '[{"begin": "2027-01-09T10:00:00+01:00", "end": "2027-01-09T12:00:00+01:00"}]',
    }
    meta = to_document(row).metadata
    assert not Filters(date(2026, 12, 26), date(2026, 12, 27)).matches(meta)
    assert Filters(date(2027, 1, 9), date(2027, 1, 10)).matches(meta)
