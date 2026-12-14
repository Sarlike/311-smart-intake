"""Photo check with the vendored road damage detector."""
from pathlib import Path

import pytest

from intake.catalog import load_catalog
from intake.config import DETECTOR_PATH, RDD_CONF
from intake.photo import PhotoCheck, check_photo, map_finding
from rdd.detect import Detection, Detector

FIXTURE = Path(__file__).parent / "fixtures" / "road.jpg"


@pytest.fixture(scope="module")
def catalog():
    return load_catalog()


@pytest.fixture(scope="module")
def detector():
    return Detector(DETECTOR_PATH, conf=RDD_CONF)


def _id(catalog, ctype, desc):
    return next(o.id for o in catalog.values() if (o.complaint_type, o.descriptor) == (ctype, desc))


def test_road_fixture_gives_result(catalog, detector):
    result = check_photo(FIXTURE.read_bytes(), catalog, detector)
    assert isinstance(result, PhotoCheck) and result.error is None


def test_pothole_maps_to_pothole_option(catalog):
    finding, conf, option_id = map_finding([Detection("D40", 0.31, (0, 0, 1, 1))], catalog)
    assert finding == "pothole" and conf == pytest.approx(0.31)
    assert option_id == _id(catalog, "Street Condition", "Pothole")


def test_cracks_map_to_rough_roads(catalog):
    finding, _, option_id = map_finding([Detection("D00", 0.2, (0, 0, 1, 1))], catalog)
    assert finding == "cracks"
    assert option_id == _id(catalog, "Street Condition", "Rough, Pitted or Cracked Roads")


def test_below_threshold_is_no_finding(catalog):
    assert map_finding([Detection("D40", 0.06, (0, 0, 1, 1))], catalog) == (None, 0.0, None)


@pytest.mark.parametrize(
    "data",
    [b"\x00\x01garbage bytes", b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic", b""],
)
def test_unreadable_photo_does_not_raise(catalog, detector, data):
    result = check_photo(data, catalog, detector)
    assert result.error == "Couldn't read that photo"
    assert result.finding is None and result.llm_line is None and result.forced_option_id is None


def test_oversized_photo_rejected_before_decoding(catalog, detector):
    result = check_photo(b"\xff" * (20 * 2**20 + 1), catalog, detector)
    assert result.error == "That photo is too large (max 20 MB)"


def test_llm_line_only_when_found(catalog, detector, monkeypatch):
    monkeypatch.setattr(detector, "detect", lambda image: [Detection("D40", 0.31, (1, 1, 5, 5))])
    result = check_photo(FIXTURE.read_bytes(), catalog, detector)
    assert result.llm_line == "Photo check: pothole detected (confidence 0.31)."
    assert result.boxed is not None
    monkeypatch.setattr(detector, "detect", lambda image: [])
    assert check_photo(FIXTURE.read_bytes(), catalog, detector).llm_line is None


def test_huge_pixel_count_is_unreadable_not_a_crash(catalog, detector, monkeypatch):
    from PIL import Image

    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    check = check_photo(FIXTURE.read_bytes(), catalog, detector)
    assert check.error == "Couldn't read that photo"
