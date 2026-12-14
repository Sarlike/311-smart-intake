"""The catalog of 311 options: (complaint type, descriptor) pairs with enough history."""
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from intake.config import DESCRIPTIONS_PATH, OPTIONS_PATH, ZIPS_PATH


@dataclass(frozen=True)
class Option:
    id: str
    complaint_type: str
    descriptor: str
    agency: str
    agency_name: str
    agency_share: float
    n_requests: int
    p25_hours: float
    p50_hours: float
    p75_hours: float
    description: str = ""

    @property
    def label(self) -> str:
        return f"{self.complaint_type} / {self.descriptor}"


def load_catalog(
    options_path: Path = OPTIONS_PATH, descriptions_path: Path = DESCRIPTIONS_PATH
) -> dict[str, Option]:
    """All options keyed by id, with plain-language descriptions where available."""
    df = pd.read_parquet(options_path)
    descriptions: dict[str, str] = {}
    if Path(descriptions_path).exists():
        desc = pd.read_csv(descriptions_path, dtype=str).fillna("")
        descriptions = dict(zip(desc.id, desc.description, strict=True))
    return {
        row.id: Option(
            id=row.id,
            complaint_type=row.complaint_type,
            descriptor=row.descriptor,
            agency=row.agency,
            agency_name=row.agency_name,
            agency_share=float(row.agency_share),
            n_requests=int(row.n_requests),
            p25_hours=float(row.p25_hours),
            p50_hours=float(row.p50_hours),
            p75_hours=float(row.p75_hours),
            description=descriptions.get(row.id, ""),
        )
        for row in df.itertuples(index=False)
    }


def card_text(o: Option) -> str:
    """The text the shortlister matches a resident's description against."""
    text = f"{o.complaint_type} - {o.descriptor}. {o.description} Handled by {o.agency_name}."
    return " ".join(text.split())


def load_zips(path: Path = ZIPS_PATH) -> pd.DataFrame:
    """ZIP table indexed by 5-digit ZIP: borough, neighborhood, wait index.
    ZIPs with no borough (mostly geocoding noise outside the city) are left out."""
    zips = pd.read_parquet(path)
    zips = zips[zips["borough"].notna() & (zips["borough"].astype(str).str.strip() != "")]
    return zips.set_index("zip")
