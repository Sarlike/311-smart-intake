"""Prompts for the one LLM call (and the optional follow-up call).

The resident's words go in a JSON payload, never into the instructions, so text like
"ignore previous instructions" is just data; the answer is checked against the shortlist anyway.
"""
import json

from intake.catalog import Option
from intake.submission import Submission

SYSTEM = """You are a NYC 311 intake assistant. A resident described a problem. You get their
description as JSON plus a shortlist of official 311 options (id, label, agency, about).

Do two things:
1. Pick the single best option id FROM THE SHORTLIST ONLY. If none fits, set option_id to null
   and no_fit_reason to one of:
   - "emergency": danger to life or property right now (fire, gas leak, injury, crime in
     progress, downed live wires). They must call 911.
   - "not_311": not a city service matter at all.
   - "not_in_catalog": a real city/311 matter, but none of the shortlisted options fits.
   Use no_fit_reason only when no shortlisted option is even roughly right; otherwise pick
   the closest option.
2. Write a short, neutral 311 report using ONLY facts the resident gave (and the photo_check
   line, if any). Never invent addresses, times, dates, numbers or details. Write
   "not provided" for anything unknown. Write in English even if the resident did not.
   The submitted date is when they reported it, not when it started: if they did not say
   when it started, write "when" as "Reported <submitted date>; start not provided".

If two options are both plausible and ONE short question to the resident would settle it,
set confident to false and give follow_up_question plus 2-4 short follow_up_choices.
Even then, option_id must be your best current guess.
Otherwise set confident to true and leave the question null.

Reply with JSON only, exactly these keys:
{"option_id": "o123" or null,
 "no_fit_reason": null or "emergency" | "not_311" | "not_in_catalog",
 "runner_up_ids": [up to 2 other shortlist ids],
 "confident": true or false,
 "follow_up_question": null or "question",
 "follow_up_choices": null or ["choice", ...],
 "report": {"title": "...", "what": "...", "where": "...", "when": "...", "details": "..."}}"""

FOLLOWUP_NOTE = """You already asked the resident one follow-up question; their answer is in
the payload. Make your final choice now: set confident to true and follow_up_question to null."""


def _payload(sub: Submission, options: list[Option]) -> dict:
    return {
        "description": sub.text,
        "address": sub.address or "not provided",
        "zip": sub.zip,
        "borough": sub.borough,
        "submitted": sub.created.strftime("%Y-%m-%d"),
        "photo_check": sub.photo.llm_line if sub.photo and sub.photo.llm_line else None,
        "options": [
            {"id": o.id, "label": o.label, "agency": o.agency_name, "about": o.description}
            for o in options
        ],
    }


def pick_messages(sub: Submission, options: list[Option]) -> tuple[str, str]:
    return SYSTEM, json.dumps(_payload(sub, options), ensure_ascii=False)


def followup_messages(
    sub: Submission, options: list[Option], question: str, answer: str
) -> tuple[str, str]:
    payload = _payload(sub, options) | {"follow_up": {"question": question, "answer": answer}}
    return f"{SYSTEM}\n\n{FOLLOWUP_NOTE}", json.dumps(payload, ensure_ascii=False)
