"""311 Smart Intake: describe a NYC problem, get the 311 category, agency, a fix-time
estimate and a drafted report."""
import hashlib
import os
import sys
from html import escape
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

CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 820px;}
.hero-sub {font-size: 1.05rem; color: #4a5568; margin: -0.4rem 0 0.9rem 0;}
.steps {display: flex; gap: .5rem; flex-wrap: wrap; margin-bottom: 1.1rem;}
.step {background: #eef4fc; color: #1d4f91; border-radius: 999px; padding: .28rem .8rem;
       font-size: .85rem; font-weight: 600;}
.cat-kicker {font-size: .78rem; letter-spacing: .06em; text-transform: uppercase;
             color: #6b7280; margin-bottom: .1rem;}
.cat-title {font-size: 1.55rem; font-weight: 700; color: #111827; line-height: 1.25;}
.cat-official {font-size: .85rem; color: #6b7280; margin-top: .15rem;}
.stats {display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
        gap: .7rem; margin: 1rem 0 .6rem 0;}
.stat {background: #f7f9fc; border: 1px solid #e3e8f0; border-radius: 12px; padding: .75rem .9rem;}
.stat-label {font-size: .78rem; color: #6b7280; text-transform: uppercase; letter-spacing: .04em;}
.stat-value {font-size: 1.15rem; font-weight: 700; color: #111827; margin-top: .15rem;}
.stat-note {font-size: .8rem; color: #6b7280; margin-top: .2rem;}
.area {background: #fff8e6; border-left: 4px solid #f2a900; border-radius: 6px;
       padding: .55rem .8rem; font-size: .92rem; margin: .4rem 0 .3rem 0;}
.alts {font-size: .85rem; color: #4a5568;}
.badge {display: inline-block; background: #e8f5ee; color: #17663a; border-radius: 999px;
        padding: .12rem .6rem; font-size: .75rem; font-weight: 600;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

EXAMPLES = {
    "🚗 Pothole": ("Huge pothole in front of my building, cars keep swerving around it",
                  "11229", "Avenue U and E 15th St"),
    "🔥 No heat": ("no heat in my apartment for 3 days, landlord not answering", "10453",
                  "Burnside Ave and Jerome Ave"),
    "🔊 Loud bar": ("The bar downstairs plays super loud music every night until 3am",
                   "11211", ""),
    "💧 Agua": ("Hay agua saliendo a chorros del pavimento frente a mi edificio", "10453", ""),
}


def use_example(name: str) -> None:
    text, zip5, address = EXAMPLES[name]
    state.description, state.zip, state.address = text, zip5, address


with st.sidebar:
    st.markdown("### 🗽 About this demo")
    st.markdown(
        "Turns a resident's own words into a ready-to-file NYC 311 request.\n\n"
        "- **584** official 311 categories\n"
        "- **94%** right category on the first try (test set)\n"
        "- Fix-time model trained on **7.4M** past requests\n"
        "- Road-damage detector for photos"
    )
    st.markdown(f"[Code, results and limitations]({REPO_URL})")
    st.caption("A portfolio project. It does not file anything with 311.")

st.title("311 Smart Intake")
st.markdown(
    "<div class='hero-sub'>Describe a New York City problem in your own words. Get the right "
    "311 category, the agency, how long it usually takes to fix, and a report to copy.</div>"
    "<div class='steps'><span class='step'>1 · Describe it</span>"
    "<span class='step'>2 · AI matches 1 of 584 categories</span>"
    "<span class='step'>3 · Copy the draft into 311</span></div>",
    unsafe_allow_html=True,
)
if LLM is None:
    st.info("AI drafting is not configured here, so the app runs in its basic mode.")

st.caption("Try an example:")
for col, name in zip(st.columns(len(EXAMPLES)), EXAMPLES, strict=True):
    col.button(name, key=f"ex_{name}", on_click=use_example, args=(name,),
               use_container_width=True)

with st.form("intake", border=True):
    text = st.text_area("What's the problem?", key="description", max_chars=1000, height=110,
                        placeholder="e.g. Huge pothole in front of my building, cars swerve")
    col1, col2 = st.columns([1, 2])
    zip_code = col1.text_input("ZIP code", key="zip", max_chars=10, placeholder="11229")
    address = col2.text_input("Address or cross streets (optional)", key="address",
                              placeholder="e.g. Avenue U and E 15th St")
    photo = st.file_uploader("Photo (optional, used only to check for road damage)",
                             type=["jpg", "jpeg", "png", "webp"], key="photo")
    st.caption("🔒 Don't include names or phone numbers. Your text goes to an AI service to "
               "draft the report; photos stay on this server.")
    submitted = st.form_submit_button("Find my 311 category", key="submit", type="primary",
                                      use_container_width=True)


def pretty(label: str) -> str:
    """'HEAT/HOT WATER / ENTIRE BUILDING' -> 'Heat/Hot Water / Entire Building'."""
    return label.title() if label.isupper() else label


def stat(label: str, value: str, note: str = "") -> str:
    note_html = f"<div class='stat-note'>{escape(note)}</div>" if note else ""
    return (f"<div class='stat'><div class='stat-label'>{escape(label)}</div>"
            f"<div class='stat-value'>{escape(value)}</div>{note_html}</div>")


def show_option(option: Option, sub: Submission) -> None:
    agency_note = (f"handles {option.agency_share:.0%} of these" if option.agency_share < 0.95
                   else "")
    est = R["resolution"].predict(option, sub.zip, sub.borough, sub.created)
    typical = format_range(est.typical_h, est.typical_h) if est.typical_h is not None else "n/a"
    st.markdown(
        f"<div class='cat-kicker'>Your 311 category</div>"
        f"<div class='cat-title'>{escape(pretty(option.label))}</div>"
        f"<div class='cat-official'>Pick this in 311: <b>{escape(option.label)}</b></div>"
        "<div class='stats'>"
        + stat("Agency", option.agency, agency_note or option.agency_name)
        + stat("Likely resolved in", est.label, "middle half of similar requests")
        + stat("Typical for this problem", typical, "median of past requests")
        + "</div>",
        unsafe_allow_html=True,
    )
    if line := area_comparison(sub.zip, R["zips"]):
        st.markdown(f"<div class='area'>📍 {escape(line)}</div>", unsafe_allow_html=True)


def show_report(report) -> None:
    st.markdown("##### ✍️ Draft 311 report")
    text = report.to_text()
    if state.get("report_source") != text:  # a new report replaces the old (edited) one
        state.report_source = text
        state.report_text = text
    st.text_area("Edit it if needed, then copy it into 311 (online, app or phone)",
                 height=200, key="report_text")
    st.download_button("Download as text", state.report_text, file_name="311-report.txt",
                       key="report_download")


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
        with st.container(border=True):
            st.markdown(f"**🤔 One quick question:** {result.question}")
            answer = st.radio("Your answer", [*result.choices, "Not sure"],
                              key="followup_choice")
            other = st.text_input("Or type your answer", key="followup_text")
            if st.button("Continue", key="followup_go", type="primary"):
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
            with st.container(border=True):
                show_option(option, sub)
                show_report(template_report(sub, option))
        return
    if result.status == "no_fit":  # not_in_catalog
        st.info("This is probably a rarer 311 category this app doesn't cover. Closest matches:")
        st.markdown("\n".join(f"- {o.label} ({o.agency_name})" for o in result.alternatives))
        if result.report:
            show_report(result.report)
        return
    with st.container(border=True):
        if sub.photo and sub.photo.boxed is not None:
            st.image(sub.photo.boxed, caption=sub.photo.llm_line)
        show_option(result.option, sub)
        if result.alternatives:
            st.markdown("<div class='alts'>Also possible: "
                        + " · ".join(escape(o.label) for o in result.alternatives) + "</div>",
                        unsafe_allow_html=True)
        st.divider()
        show_report(result.report)
        if result.provider:
            st.markdown(f"<span class='badge'>Drafted by {escape(result.provider)}</span> "
                        "Check it before you submit.", unsafe_allow_html=True)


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
1. A small local language model ranks 584 official 311 categories against your words.
2. One AI call picks the best of the top 15 (or asks you one question) and drafts the report.
3. A gradient-boosted model trained on 7.4M past NYC 311 requests estimates the fix time.
4. Photos are checked by a road-damage detector (YOLO11, ONNX) and never sent to the AI.

Accuracy, limitations and code: [{REPO_URL}]({REPO_URL})
"""
    )
