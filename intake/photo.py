"""Check an uploaded photo for road damage. The photo never leaves the server."""
from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image, UnidentifiedImageError

from intake.catalog import Option
from intake.config import RDD_CONF
from rdd.detect import Detection, Detector, draw, load_image

MAX_BYTES = 20 * 2**20
POTHOLE = ("Street Condition", "Pothole")
CRACKS = ("Street Condition", "Rough, Pitted or Cracked Roads")
CRACK_CLASSES = ("D00", "D10", "D20")

Finding = Literal["pothole", "cracks"]


@dataclass
class PhotoCheck:
    finding: Finding | None = None
    conf: float = 0.0
    forced_option_id: str | None = None
    boxed: np.ndarray | None = None
    llm_line: str | None = None
    error: str | None = None


def _option_id(catalog: dict[str, Option], pair: tuple[str, str]) -> str | None:
    return next((o.id for o in catalog.values() if (o.complaint_type, o.descriptor) == pair), None)


def map_finding(
    dets: list[Detection], catalog: dict[str, Option], conf: float = RDD_CONF
) -> tuple[Finding | None, float, str | None]:
    """Potholes win over cracks; returns (finding, best confidence, option id)."""
    potholes = [d.conf for d in dets if d.cls == "D40" and d.conf >= conf]
    if potholes:
        return "pothole", max(potholes), _option_id(catalog, POTHOLE)
    cracks = [d.conf for d in dets if d.cls in CRACK_CLASSES and d.conf >= conf]
    if cracks:
        return "cracks", max(cracks), _option_id(catalog, CRACKS)
    return None, 0.0, None


def check_photo(data: bytes, catalog: dict[str, Option], detector: Detector) -> PhotoCheck:
    if len(data) > MAX_BYTES:
        return PhotoCheck(error="That photo is too large (max 20 MB)")
    try:
        image = load_image(data)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
        return PhotoCheck(error="Couldn't read that photo")
    dets = detector.detect(image)
    finding, conf, option_id = map_finding(dets, catalog)
    if finding is None:
        return PhotoCheck()
    kept = [d for d in dets if d.conf >= RDD_CONF and d.cls in ("D40", *CRACK_CLASSES)]
    label = "pothole" if finding == "pothole" else "road cracks"
    return PhotoCheck(
        finding=finding,
        conf=conf,
        forced_option_id=option_id,
        boxed=draw(image, kept),
        llm_line=f"Photo check: {label} detected (confidence {conf:.2f}).",
    )
