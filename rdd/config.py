"""Constants for the vendored road damage detector.

Copied from github.com/Sarlike/road-damage-detector (rdd/config.py at commit c661a93),
trimmed to what detect.py needs. The model file is models/s_full.onnx from that repo.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"

CLASSES: tuple[str, ...] = ("D00", "D10", "D20", "D40")
DAMAGE_CLASSES = ("D20", "D40")
POTHOLE_CLASSES = ("D40",)
IMG_SIZE = 640
THRESHOLD_FILE = DATA / "model" / "threshold.json"
