"""The Streamlit app, driven headlessly with no AI keys (fallback mode)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent.parent / "app" / "streamlit_app.py")


@pytest.fixture
def at():
    app = AppTest.from_file(APP, default_timeout=60)
    app.run()
    return app


def submit(at, text, zip_code="11229"):
    at.text_area(key="description").input(text)
    at.text_input(key="zip").input(zip_code)
    at.button(key="submit").click()
    at.run()


def test_app_starts(at):
    assert not at.exception
    assert "311 Smart Intake" in at.title[0].value


def test_fallback_flow_shows_options_then_estimate(at):
    submit(at, "big pothole outside my house")
    assert not at.exception
    assert any("AI drafting is unavailable" in w.value for w in at.warning)
    choice = at.radio(key="fallback_choice")
    assert len(choice.options) == 3
    at.button(key="use_choice").click()
    at.run()
    assert not at.exception
    assert any("Likely resolved in" in m.value for m in at.markdown)
    assert at.text_area(key="report_text").value


def test_invalid_zip_shows_error(at):
    submit(at, "big pothole outside my house", zip_code="90210")
    assert any("valid New York City ZIP" in e.value for e in at.error)


def test_gas_leak_shows_911(at):
    submit(at, "I smell gas in the hallway")
    assert any("Call 911" in e.value for e in at.error)


def test_session_limit(at):
    for i in range(10):
        submit(at, f"graffiti on the wall number {i}")
    submit(at, "graffiti on the wall again")
    assert any("limit" in e.value.lower() for e in at.error)
