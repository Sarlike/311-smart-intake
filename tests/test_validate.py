"""Input checks and emergency detection."""
import pytest

from intake.validate import InputError, check_description, check_zip, is_emergency


@pytest.mark.parametrize("n,ok", [(9, False), (10, True), (1000, True), (1001, False)])
def test_description_length_bounds(n, ok):
    text = "x" * n
    if ok:
        assert check_description(text) == text
    else:
        with pytest.raises(InputError):
            check_description(text)


def test_description_is_stripped_before_counting():
    with pytest.raises(InputError):
        check_description("   short    ")
    assert check_description("  a pothole here  ") == "a pothole here"


def test_zip_plus_four_and_unknown():
    assert check_zip("11229-1234", {"11229"}) == "11229"
    assert check_zip(" 11229 ", {"11229"}) == "11229"
    with pytest.raises(InputError):
        check_zip("90210", {"11229"})
    with pytest.raises(InputError):
        check_zip("abc", {"11229"})


@pytest.mark.parametrize(
    "text",
    [
        "I smell gas in the hallway",
        "there's a man bleeding on the corner",
        "power line down sparking on my street",
        "the building next door is on fire",
        "someone got shot outside",
        "a kid is unconscious in the park",
    ],
)
def test_emergencies(text):
    assert is_emergency(text)


@pytest.mark.parametrize(
    "text",
    [
        "the fire hydrant is open and spraying",
        "fireworks noise all night",
        "gas station has trash everywhere",
        "huge pothole on Ocean Ave",
        "my neighbor's dog barks all day",
    ],
)
def test_not_emergencies(text):
    assert not is_emergency(text)
