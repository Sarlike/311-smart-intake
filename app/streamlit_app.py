"""311 Smart Intake: describe a NYC problem, get the 311 category, agency, a fix-time
estimate and a drafted report."""
import hashlib
import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from intake.catalog import Option, load_catalog, load_zips
from intake.config import DETECTOR_PATH, RDD_CONF, SESSION_LIMIT
from intake.llm import default_chain
from intake.photo import check_photo
from intake.report import template_report
from intake.resolution import ResolutionModel, area_comparison, format_range
from intake.shortlist import make_shortlister
from intake.submission import Submission, now_nyc
from intake.triage import TriageResult, answer_followup, triage
from intake.validate import InputError, check_description, check_zip
from rdd.detect import Detector

REPO_URL = "https://github.com/Sarlike/311-smart-intake"

st.set_page_config(page_title="311 Smart Intake", page_icon="🗽", layout="centered")


@st.cache_resource
def resources():
    catalog = load_catalog()
    return {
        "catalog": catalog,
        "shortlister": make_shortlister(catalog),
        "detector": Detector(DETECTOR_PATH, conf=RDD_CONF),
        "resolution": ResolutionModel.load(),
        "zips": load_zips(),
    }


@st.cache_resource
def llm_chain():
    if os.environ.get("INTAKE_DISABLE_LLM") == "1":
        return None
    return default_chain()


R = resources()
LLM = llm_chain()
state = st.session_state
state.setdefault("submissions", 0)
state.setdefault("result", None)
state.setdefault("cache", {})

st.title("311 Smart Intake")
st.write(
    "Describe a problem in New York City. This demo suggests the 311 category and agency, "
    "estimates how long it usually takes to fix, and drafts a report you can copy. "
    "It does **not** file anything with 311."
)
st.caption(
    "⚠ Don't include names, phone numbers or other personal details. "
    "Your description is sent to an AI service to draft the report; photos stay on this server."
)
if LLM is None:
    st.info("AI drafting is not configured here, so the app runs in its basic mode.")

with st.form("intake"):
    text = st.text_area("Describe the problem", key="description", max_chars=1000,
                        placeholder="e.g. Huge pothole in front of my building, cars swerve")
    col1, col2 = st.columns([1, 2])
    zip_code = col1.text_input("ZIP code", key="zip", max_chars=10)
    address = col2.text_input("Address or cross streets (optional)", key="address")
    photo = st.file_uploader("Photo (optional, used only to check for road damage)",
                             type=["jpg", "jpeg", "png", "webp"], key="photo")
    submitted = st.form_submit_button("Submit", key="submit", type="primary")


def show_option(option: Option, sub: Submission) -> None:
    agency = option.agency_name
    if option.agency_share < 0.95:
        agency += f" ({option.agency_share:.0%} of these requests)"
    st.subheader(option.label)
    st.markdown(f"**Agency:** {agency}")
    est = R["resolution"].predict(option, sub.zip, sub.borough, sub.created)
    typical = ""
    if est.typical_h is not None:
        typical = f" (typical for this problem: {format_range(est.typical_h, est.typical_h)})"
    st.markdown(f"**Likely resolved in {est.label}**{typical}")
    st.caption("Range = middle half of similar past requests; 1 in 4 took longer.")
    if line := area_comparison(sub.zip, R["zips"]):
        st.markdown(line)


def show_report(report) -> None:
    st.markdown("#### Draft 311 report")
    text = report.to_text()
    if state.get("report_source") != text:  # a new report replaces the old (edited) one
        state.report_source = text
        state.report_text = text
    st.text_area("Edit and copy this into 311 (online, app or phone)", height=220,
                 key="report_text")


def show_result(result: TriageResult) -> None:
    sub: Submission = state.sub
    if sub.photo and sub.photo.error:
        st.caption(f"{sub.photo.error}; continuing without it.")
    if result.status == "emergency":
        st.error("🚨 This sounds like an emergency. **Call 911 now.** 311 is for non-emergencies.")
        return
    if result.status == "no_fit" and result.no_fit_reason == "not_311":
        st.info("This doesn't look like a city-service problem, so 311 isn't the right place.")
        return
    if result.status == "needs_followup":
        st.markdown(f"**One quick question:** {result.question}")
        answer = st.radio("Your answer", [*result.choices, "Not sure"], key="followup_choice")
        other = st.text_input("Or type your answer", key="followup_text")
        if st.button("Continue", key="followup_go"):
            reply = other.strip() or (None if answer == "Not sure" else answer)
            state.result = answer_followup(result, reply, R["catalog"], LLM)
            state.cache[state.cache_key] = state.result  # a resubmit reuses the final answer
            st.rerun()
        return
    if result.status == "fallback":
        st.warning("AI drafting is unavailable right now — pick the closest match.")
        labels = {o.label: o for o in result.alternatives}
        chosen = st.radio("Closest match", list(labels), key="fallback_choice")
        if st.button("Use this", key="use_choice"):
            state.chosen = labels[chosen].id
        if state.get("chosen") in R["catalog"]:
            option = R["catalog"][state.chosen]
            show_option(option, sub)
            show_report(template_report(sub, option))
        return
    if result.status == "no_fit":  # not_in_catalog
        st.info("This is probably a rarer 311 category this app doesn't cover. Closest matches:")
        st.markdown("\n".join(f"- {o.label} ({o.agency_name})" for o in result.alternatives))
        if result.report:
            show_report(result.report)
        return
    if sub.photo and sub.photo.boxed is not None:
        st.image(sub.photo.boxed, caption=sub.photo.llm_line)
    show_option(result.option, sub)
    if result.alternatives:
        st.caption("Also possible: " + " · ".join(o.label for o in result.alternatives))
    show_report(result.report)
    if result.provider:
        st.caption(f"Drafted by {result.provider}. Check it before you submit.")


if submitted:
    if state.submissions >= SESSION_LIMIT:
        st.error(f"You've reached the demo limit of {SESSION_LIMIT} submissions per visit. "
                 "Refresh later to try again.")
    else:
        try:
            clean = check_description(text)
            zip5 = check_zip(zip_code, set(R["zips"].index))
        except InputError as exc:
            st.error(str(exc))
        else:
            photo_bytes = photo.getvalue() if photo else b""
            key = hashlib.sha256(
                f"{clean}\x1f{zip5}\x1f{address.strip()}".encode() + photo_bytes
            ).hexdigest()
            borough = str(R["zips"].loc[zip5, "borough"])
            photo_check = check_photo(photo_bytes, R["catalog"], R["detector"]) if photo else None
            state.sub = Submission(clean, zip5, borough, address.strip() or None,
                                   now_nyc(), photo_check)
            state.chosen = None
            state.cache_key = key
            if key in state.cache:  # identical resubmissions don't spend AI quota
                state.result = state.cache[key]
            else:
                state.submissions += 1
                state.result = triage(state.sub, R["catalog"], R["shortlister"], LLM)
                if not (state.result.status == "fallback" and LLM is not None):
                    state.cache[key] = state.result  # an outage is worth retrying

if state.result is not None:
    show_result(state.result)

with st.expander("How this works"):
    st.markdown(
        f"""
1. A small local language model ranks ~580 official 311 categories against your words.
2. One AI call picks the best of the top 15 (or asks you one question) and drafts the report.
3. A gradient-boosted model trained on 7.4M past NYC 311 requests estimates the fix time.
4. Photos are checked by a road-damage detector (YOLO11, ONNX) and never sent to the AI.

Accuracy, limitations and code: [{REPO_URL}]({REPO_URL})
"""
    )
