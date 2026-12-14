"""Triage one submission: shortlist, one LLM call, optional follow-up, or fallback."""
from dataclasses import dataclass, field
from typing import Literal

from intake.catalog import Option
from intake.config import SHORTLIST_K
from intake.llm import FallbackChain, LLMUnavailable
from intake.prompts import followup_messages, pick_messages
from intake.report import Report, template_report
from intake.shortlist import Shortlister, with_forced
from intake.submission import Submission
from intake.validate import is_emergency

__all__ = ["InvalidLLMOutput", "Pick", "Submission", "TriageResult", "answer_followup",
           "parse_pick", "triage"]

NO_FIT_REASONS = {"emergency", "not_311", "not_in_catalog"}
REPORT_KEYS = ("title", "what", "where", "when", "details")
Status = Literal["done", "needs_followup", "emergency", "no_fit", "fallback"]


class InvalidLLMOutput(ValueError):
    pass


@dataclass
class Pick:
    option_id: str | None
    no_fit_reason: str | None
    runner_up_ids: list[str]
    confident: bool
    question: str | None
    choices: list[str]
    report: Report


@dataclass
class TriageResult:
    status: Status
    option: Option | None = None
    alternatives: list[Option] = field(default_factory=list)
    report: Report | None = None
    question: str | None = None
    choices: list[str] = field(default_factory=list)
    no_fit_reason: str | None = None
    provider: str | None = None
    state: dict = field(default_factory=dict)


def _text(value) -> str:
    return " ".join(str(value).split()) if value not in (None, "") else "not provided"


def parse_pick(raw: dict, allowed_ids: set[str]) -> Pick:
    """Validate the LLM's JSON against the shortlist; raise InvalidLLMOutput if unusable."""
    if not isinstance(raw, dict):
        raise InvalidLLMOutput("not an object")
    option_id = raw.get("option_id")
    if not isinstance(option_id, (str, int, type(None))):
        raise InvalidLLMOutput("option_id has the wrong type")
    option_id = str(option_id) if option_id not in (None, "", "null") else None
    reason = raw.get("no_fit_reason") or None
    if not isinstance(reason, (str, type(None))):
        raise InvalidLLMOutput("no_fit_reason has the wrong type")
    runner_raw = raw.get("runner_up_ids") or []
    choices_raw = raw.get("follow_up_choices") or []
    if not isinstance(runner_raw, list) or not isinstance(choices_raw, list):
        raise InvalidLLMOutput("runner_up_ids and follow_up_choices must be lists")
    guesses = [str(i) for i in runner_raw if str(i) in allowed_ids]
    if option_id is None and reason is None and raw.get("follow_up_question") and guesses:
        option_id = guesses[0]  # asked a question without a best guess: use its first candidate
    if option_id is not None and option_id not in allowed_ids:
        raise InvalidLLMOutput("option not in shortlist")
    if option_id is None and reason not in NO_FIT_REASONS:
        raise InvalidLLMOutput("no option and no valid reason")
    if option_id is not None:
        reason = None
    report_raw = raw.get("report")
    if not isinstance(report_raw, dict) and reason != "not_311" and reason != "emergency":
        raise InvalidLLMOutput("missing report")
    report = Report(**{k: _text((report_raw or {}).get(k)) for k in REPORT_KEYS})
    runner_ups = [i for i in guesses if i != option_id][:2]
    question = raw.get("follow_up_question") or None
    question = str(question) if question else None
    choices = [str(c) for c in choices_raw if str(c).strip()][:4]
    confident = bool(raw.get("confident", True))
    if not confident and (not question or len(choices) < 2 or option_id is None):
        confident = True
    return Pick(option_id, reason, runner_ups, confident,
                question if not confident else None, choices if not confident else [], report)


def _call(llm: FallbackChain, messages: tuple[str, str], allowed: set[str]) -> Pick | None:
    """One call plus one retry on invalid output; None when the LLM is unavailable/invalid."""
    system, user = messages
    for _ in range(2):
        try:
            return parse_pick(llm.complete_json(system, user), allowed)
        except LLMUnavailable:
            return None
        except InvalidLLMOutput as exc:
            system = (f"{messages[0]}\n\nYour previous answer was invalid ({exc}). Follow the "
                      "rules exactly: option_id must be a shortlist id, or null with a "
                      "no_fit_reason.")
    return None


def _fallback(sub: Submission, shortlist: list[Option]) -> TriageResult:
    return TriageResult(status="fallback", alternatives=shortlist[:3],
                        report=template_report(sub, None))


def _finish(pick: Pick, sub: Submission, shortlist: list[Option],
            catalog: dict[str, Option], provider: str | None) -> TriageResult:
    if pick.no_fit_reason == "emergency":
        return TriageResult(status="emergency", provider=provider)
    if pick.no_fit_reason == "not_311":
        return TriageResult(status="no_fit", no_fit_reason="not_311", provider=provider)
    if pick.no_fit_reason == "not_in_catalog":
        return TriageResult(status="no_fit", no_fit_reason="not_in_catalog",
                            alternatives=shortlist[:3], report=pick.report, provider=provider)
    return TriageResult(
        status="done",
        option=catalog[pick.option_id],
        alternatives=[catalog[i] for i in pick.runner_up_ids],
        report=pick.report,
        provider=provider,
    )


def triage(sub: Submission, catalog: dict[str, Option], shortlister: Shortlister,
           llm: FallbackChain | None) -> TriageResult:
    if is_emergency(sub.text):
        return TriageResult(status="emergency")
    forced = sub.photo.forced_option_id if sub.photo else None
    ranked = with_forced(shortlister.rank(sub.text, SHORTLIST_K), forced, SHORTLIST_K)
    shortlist = [catalog[i] for i, _ in ranked]
    if llm is None:
        return _fallback(sub, shortlist)
    pick = _call(llm, pick_messages(sub, shortlist), {o.id for o in shortlist})
    if pick is None:
        return _fallback(sub, shortlist)
    if not pick.confident:
        return TriageResult(
            status="needs_followup", question=pick.question, choices=pick.choices,
            provider=llm.last_used,
            state={"submission": sub, "shortlist": shortlist, "pick": pick},
        )
    return _finish(pick, sub, shortlist, catalog, llm.last_used)


def answer_followup(result: TriageResult, answer: str | None, catalog: dict[str, Option],
                    llm: FallbackChain | None) -> TriageResult:
    """Second (and last) call with the resident's answer; skip or failure keeps the first pick."""
    sub, shortlist, first = (result.state[k] for k in ("submission", "shortlist", "pick"))
    final = first
    if answer and llm is not None:
        messages = followup_messages(sub, shortlist, result.question or "", answer)
        try:
            final = parse_pick(llm.complete_json(*messages), {o.id for o in shortlist})
        except (LLMUnavailable, InvalidLLMOutput):
            final = first
    return _finish(final, sub, shortlist, catalog, result.provider)
