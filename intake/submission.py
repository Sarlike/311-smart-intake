"""What the resident submitted."""
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

from intake.photo import PhotoCheck

NYC = ZoneInfo("America/New_York")


def now_nyc(now: datetime | None = None) -> datetime:
    """Current New York local time, naive (the server may run in UTC)."""
    return (now or datetime.now(NYC)).astimezone(NYC).replace(tzinfo=None)


@dataclass
class Submission:
    text: str
    zip: str
    borough: str
    address: str | None
    created: datetime
    photo: PhotoCheck | None = None

    @property
    def location(self) -> str:
        area = f"ZIP {self.zip} ({(self.borough or 'NYC').title()})"
        return f"{self.address}, {area}" if self.address else area
