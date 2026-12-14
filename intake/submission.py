"""What the resident submitted."""
from dataclasses import dataclass
from datetime import datetime

from intake.photo import PhotoCheck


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
