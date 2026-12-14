"""Rule-based check for details in a drafted report that the resident never gave.

It looks for times, dates, street names and numbers in the report and flags those that
appear in none of the sources (the resident's text, address, ZIP, submission date, photo
line). It is deliberately strict: "12" is flagged if the resident wrote "twelve".
"""
import re

_MONTH = (r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
          r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)")
_SUFFIX = (r"(?:St|Street|Ave|Avenue|Blvd|Boulevard|Rd|Road|Pl|Place|Pkwy|Parkway|Ln|Lane|"
           r"Dr|Drive|Hwy|Highway|Expy|Expressway|Ter|Terrace|Ct|Court)")
PATTERNS = [
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(rf"\b{_MONTH}\.? \d{{1,2}}(?:st|nd|rd|th)?\b"),
    re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)? (?:of )?{_MONTH}\b"),
    re.compile(r"\b\d{1,2}(?::\d{2})?\s?(?:am|pm|a\.m\.|p\.m\.)", re.IGNORECASE),
    re.compile(r"\b\d{1,2}:\d{2}\b"),
    re.compile(rf"\b(?:\d+(?:st|nd|rd|th)|[A-Z][a-z]+)(?: [A-Z][a-z]+)* {_SUFFIX}\b"),
    re.compile(r"\b\d+(?:\.\d+)?\b"),
]
_ABBREV = {
    "street": "st", "avenue": "ave", "boulevard": "blvd", "road": "rd", "place": "pl",
    "parkway": "pkwy", "lane": "ln", "drive": "dr", "highway": "hwy", "expressway": "expy",
    "terrace": "ter", "court": "ct",
}


def _norm(text: str) -> str:
    text = re.sub(r"\b([ap])\.m\b\.?", r"\1m", text.lower())
    text = re.sub(r"[^a-z0-9:\- ]", " ", text)
    text = re.sub(r"(\d)\s+(am|pm)\b", r"\1\2", text)
    text = re.sub(r"\b(\d{1,2}):00(am|pm)\b", r"\1\2", text)
    words = [_ABBREV.get(w, w) for w in text.split()]
    return " ".join(words)


def candidates(report: str) -> list[str]:
    taken: list[tuple[int, int]] = []
    found: list[tuple[int, str]] = []
    for pattern in PATTERNS:
        for m in pattern.finditer(report):
            if any(m.start() < end and start < m.end() for start, end in taken):
                continue
            taken.append(m.span())
            found.append((m.start(), m.group(0).rstrip(".")))
    return [text for _, text in sorted(found)]


def unsupported_details(report_text: str, sources: list[str]) -> list[str]:
    haystack = " " + _norm(" ".join(sources)) + " "
    out: list[str] = []
    for detail in candidates(report_text):
        if detail == "311":
            continue
        needle = _norm(detail)
        if not re.search(rf"(?<![\w]){re.escape(needle)}(?![\w])", haystack) and detail not in out:
            out.append(detail)
    return out
