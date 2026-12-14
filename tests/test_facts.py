"""The invented-details check flags report details the resident never gave."""
from eval.facts import unsupported_details


def test_supported_details_pass():
    report = "Pothole on 5th Ave at 3pm, about 2 feet wide."
    sources = ["huge pothole on 5th ave since 3pm, 2 feet wide"]
    assert unsupported_details(report, sources) == []


def test_invented_street_flagged():
    assert unsupported_details("Located on Ocean Pkwy.", ["big pothole near my house"]) == [
        "Ocean Pkwy"
    ]


def test_number_words_are_strict():
    # Deliberately strict: "12" is flagged when the resident wrote "twelve".
    assert unsupported_details("12 cars parked illegally", ["twelve cars parked"]) == ["12"]


def test_not_provided_and_dates_from_sources_ok():
    report = "Where: not provided. When: 2026-12-14. ZIP 11229."
    sources = ["noise at night", "2026-12-14", "11229"]
    assert unsupported_details(report, sources) == []


def test_invented_time_and_date_flagged():
    flagged = unsupported_details("Started on December 3 at 10:30 pm.", ["loud music"])
    assert "December 3" in flagged and "10:30 pm" in flagged
