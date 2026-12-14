"""The vendored road damage detector runs, and config reads secrets safely."""
from pathlib import Path

from intake.config import DETECTOR_PATH, RDD_CONF, get_secret
from rdd.detect import Detector, ImageResult, load_image, summarize

FIXTURE = Path(__file__).parent / "fixtures" / "road.jpg"


def test_detector_runs_on_sample():
    detector = Detector(DETECTOR_PATH, conf=RDD_CONF)
    dets = detector.detect(load_image(FIXTURE))
    assert isinstance(dets, list)
    assert isinstance(summarize(dets, RDD_CONF), ImageResult)


def test_secret_missing_returns_none(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("intake.config.load_dotenv", lambda *a, **k: None)
    assert get_secret("GEMINI_API_KEY") is None
