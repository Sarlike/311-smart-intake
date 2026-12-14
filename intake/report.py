"""The structured 311 report, and a plain template used when no AI is available."""
from dataclasses import dataclass

from intake.catalog import Option
from intake.submission import Submission

NOT_PROVIDED = "not provided"


@dataclass
class Report:
    title: str
    what: str
    where: str
    when: str
    details: str

    def to_text(self) -> str:
        return (
            f"{self.title}\n\n"
            f"What: {self.what}\nWhere: {self.where}\nWhen: {self.when}\n\n"
            f"Details: {self.details}"
        )


def template_report(sub: Submission, option: Option | None) -> Report:
    """A report built only from the resident's own words and the submission date."""
    where = sub.location if sub.address else f"{sub.location}; exact address {NOT_PROVIDED}"
    reported = f"{sub.created.day} {sub.created:%B %Y}"
    return Report(
        title=f"{option.label} at {sub.location}" if option else f"311 report at {sub.location}",
        what=option.label if option else NOT_PROVIDED,
        where=where,
        when=f"Reported on {reported}; when it started: {NOT_PROVIDED}",
        details=sub.text,
    )
