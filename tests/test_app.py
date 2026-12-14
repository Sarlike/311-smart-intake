"""The Streamlit app, driven headlessly with no AI keys (fallback mode)."""
import json
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import intake.llm as llm_module
from intake.llm import FallbackChain, LLMUnavailable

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


# ---- with a scripted AI (no network) ----


class ScriptedAI:
    """Picks the first shortlisted option and echoes the description in the report.
    `plan` items: "pick", "ask" (needs a follow-up) or "down" (unavailable)."""

    name = "scripted"

    def __init__(self, plan):
        self.plan, self.calls = list(plan), 0

    def complete_json(self, system, user):
        self.calls += 1
        step = self.plan.pop(0) if self.plan else "pick"
        if step == "down":
            raise LLMUnavailable("scripted: down")
        data = json.loads(user)
        ids = [o["id"] for o in data["options"]]
        ask = step == "ask"
        return {"option_id": ids[0], "no_fit_reason": None, "runner_up_ids": ids[1:3],
                "confident": not ask, "follow_up_question": "Which one?" if ask else None,
                "follow_up_choices": ["A", "B"] if ask else None,
                "report": {"title": "REPORT FOR " + data["description"], "what": "x",
                           "where": "x", "when": "x", "details": "x"}}


@pytest.fixture
def ai_app(monkeypatch):
    def make(plan):
        fake = ScriptedAI(plan)
        monkeypatch.setenv("INTAKE_DISABLE_LLM", "0")
        monkeypatch.setattr(llm_module, "default_chain", lambda: FallbackChain([fake]))
        st.cache_resource.clear()
        app = AppTest.from_file(APP, default_timeout=60)
        app.run()
        return app, fake

    yield make
    st.cache_resource.clear()


def test_second_submission_shows_its_own_report(ai_app):
    at, _ = ai_app([])
    submit(at, "big pothole outside my house")
    assert "big pothole" in at.text_area(key=[w.key for w in at.text_area][-1]).value
    submit(at, "graffiti all over the wall")
    reports = [w.value for w in at.text_area if w.key != "description"]
    assert len(reports) == 1 and "graffiti" in reports[0] and "pothole" not in reports[0]


def test_outage_result_is_not_cached(ai_app):
    at, _ = ai_app(["down"])
    submit(at, "big pothole outside my house")
    assert any("unavailable" in w.value for w in at.warning)
    submit(at, "big pothole outside my house")
    assert not any("unavailable" in w.value for w in at.warning)
    assert any("REPORT FOR" in w.value for w in at.text_area)


def test_followup_then_identical_resubmit_makes_no_new_call(ai_app):
    at, fake = ai_app(["ask"])
    submit(at, "water coming out of the street")
    at.button(key="followup_go").click()
    at.run()
    calls = fake.calls
    submit(at, "water coming out of the street")
    assert fake.calls == calls
    assert not any("One quick question" in m.value for m in at.markdown)
    assert any("REPORT FOR" in w.value for w in at.text_area)


def test_report_date_uses_new_york_time():
    from datetime import UTC, datetime

    from intake.submission import now_nyc

    assert now_nyc(datetime(2026, 12, 15, 1, 30, tzinfo=UTC)) == datetime(2026, 12, 14, 20, 30)
