"""Check a resident's input, and spot emergencies that belong with 911, not 311."""
import re

from intake.config import DESC_MAX, DESC_MIN


class InputError(ValueError):
    """Input the resident needs to fix; the message is shown to them."""


def check_description(text: str) -> str:
    text = (text or "").strip()
    if len(text) < DESC_MIN:
        raise InputError(f"Please describe the problem in at least {DESC_MIN} characters.")
    if len(text) > DESC_MAX:
        raise InputError(f"Please keep the description under {DESC_MAX} characters.")
    return text


def check_zip(zip_code: str, known: set[str]) -> str:
    match = re.fullmatch(r"(\d{5})(-\d{4})?", (zip_code or "").strip())
    if not match or match.group(1) not in known:
        raise InputError("Please enter a valid New York City ZIP code, like 11229.")
    return match.group(1)


_PERSON = r"(someone|somebody|a person|person|a man|man|a woman|woman|a child|child|a kid|kid|people)"
EMERGENCY_PATTERNS = [
    r"\bgas leak", r"\bsmell(s|ing)? (of )?gas\b", r"\bgas smell",
    r"\bon fire\b", r"\b(house|building|apartment|car) fire\b", r"\bflames\b",
    r"\bsmoke (is )?(coming|pouring)",
    rf"\b{_PERSON} (is |are |got |was )?(hurt|injured|bleeding|unconscious|not breathing)",
    r"\bbleeding\b", r"\bnot breathing\b", r"\bunconscious\b",
    r"\b(shooting|shot|stabbed|stabbing)\b",
    r"\b(power|electric(al)?) lines? (is |are )?down\b", r"\bdowned (power )?lines?\b",
    r"\blive wires?\b", r"\bsparking\b",
    r"\b(car )?(crash|accident)\b.*\b(hurt|injur)", r"\b(hurt|injur)\w*\b.*\b(crash|accident)\b",
]
_EMERGENCY_RE = re.compile("|".join(f"(?:{p})" for p in EMERGENCY_PATTERNS), re.IGNORECASE)


def is_emergency(text: str) -> bool:
    """True when the description sounds like a 911 emergency (checked before any AI call)."""
    return bool(_EMERGENCY_RE.search(text or ""))
