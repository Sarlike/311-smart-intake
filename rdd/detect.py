"""Road-damage detection on CPU with the exported ONNX model.

Used by the Streamlit app, the NYC pipeline and the later 311 Smart Intake project.
It needs only numpy, Pillow and onnxruntime (no torch).
"""
import io
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageOps

from rdd.config import CLASSES, DAMAGE_CLASSES, IMG_SIZE, POTHOLE_CLASSES, THRESHOLD_FILE

NMS_IOU = 0.45
MIN_CONF = 0.05  # keep weak detections too; callers apply their own threshold
COLORS = {"D00": (255, 200, 0), "D10": (255, 140, 0), "D20": (230, 60, 60), "D40": (180, 0, 255)}


@dataclass(frozen=True)
class Detection:
    cls: str
    conf: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in original-image pixels


@dataclass(frozen=True)
class ImageResult:
    has_damage: bool
    has_pothole: bool
    counts: dict[str, int]
    max_conf: float


MAX_SIDE = 2048  # detection runs at 640 px; a 48 MP phone photo at full size costs ~600 MB


def load_image(file: bytes | Path) -> np.ndarray:
    """Read a photo as an RGB array, applying the phone's EXIF rotation and capping its size.

    Raises PIL.UnidentifiedImageError if the bytes are not an image Pillow can read.
    """
    data = file.read_bytes() if isinstance(file, Path) else file
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    return np.asarray(image.convert("RGB"))


def letterbox_params(width: int, height: int, size: int = IMG_SIZE) -> tuple[float, float, float]:
    """Scale and padding that fit an image into a size x size square, keeping its shape."""
    scale = min(size / width, size / height)
    pad_x = (size - round(width * scale)) / 2
    pad_y = (size - round(height * scale)) / 2
    return scale, pad_x, pad_y


def to_original(boxes: np.ndarray, scale: float, pad_x: float, pad_y: float, width: int, height: int) -> np.ndarray:
    """Map xyxy boxes from the padded square back to the original image."""
    out = (boxes - [pad_x, pad_y, pad_x, pad_y]) / scale
    out[:, [0, 2]] = out[:, [0, 2]].clip(0, width)
    out[:, [1, 3]] = out[:, [1, 3]].clip(0, height)
    return out


def _area(boxes: np.ndarray) -> np.ndarray:
    return (boxes[..., 2] - boxes[..., 0]) * (boxes[..., 3] - boxes[..., 1])


def nms(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, iou: float = NMS_IOU) -> np.ndarray:
    """Indices of boxes to keep, removing overlaps within the same class."""
    keep = []
    for cls in np.unique(classes):
        idx = np.where(classes == cls)[0]
        idx = idx[np.argsort(-scores[idx])]
        while idx.size:
            best, rest = idx[0], idx[1:]
            keep.append(best)
            x1 = np.maximum(boxes[best, 0], boxes[rest, 0])
            y1 = np.maximum(boxes[best, 1], boxes[rest, 1])
            x2 = np.minimum(boxes[best, 2], boxes[rest, 2])
            y2 = np.minimum(boxes[best, 3], boxes[rest, 3])
            inter = (x2 - x1).clip(0) * (y2 - y1).clip(0)
            overlap = inter / (_area(boxes[best]) + _area(boxes[rest]) - inter + 1e-9)
            idx = rest[overlap < iou]
    return np.array(sorted(keep), dtype=int)


def summarize(dets: list[Detection], conf: float) -> ImageResult:
    """Photo-level answer: is there damage / a pothole above the threshold?"""
    kept = [d for d in dets if d.conf >= conf]
    return ImageResult(
        has_damage=any(d.cls in DAMAGE_CLASSES for d in kept),
        has_pothole=any(d.cls in POTHOLE_CLASSES for d in kept),
        counts=dict(Counter(d.cls for d in kept)),
        max_conf=max((d.conf for d in kept), default=0.0),
    )


class Detector:
    def __init__(self, model_path: Path, conf: float | None = None):
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        if conf is None:
            conf = json.loads(THRESHOLD_FILE.read_text(encoding="utf-8"))["conf"]
        self.conf = conf

    def detect(self, image: np.ndarray | Image.Image) -> list[Detection]:
        """All detections with confidence >= 0.05, boxes in original-image pixels."""
        if isinstance(image, Image.Image):
            image = np.asarray(image.convert("RGB"))
        height, width = image.shape[:2]
        scale, pad_x, pad_y = letterbox_params(width, height)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        resized = Image.fromarray(image).resize(size, Image.BILINEAR)
        canvas = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (114, 114, 114))
        canvas.paste(resized, (int(pad_x), int(pad_y)))
        blob = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0

        # YOLO11 output: (1, 4 + classes, anchors) with cx, cy, w, h then class scores.
        pred = self.session.run(None, {self.input_name: blob})[0][0].T
        class_scores = pred[:, 4:]
        classes = class_scores.argmax(1)
        scores = class_scores.max(1)
        mask = scores >= MIN_CONF
        if not mask.any():
            return []
        cx, cy, w, h = pred[mask, :4].T
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
        scores, classes = scores[mask], classes[mask]
        keep = nms(boxes, scores, classes)
        boxes = to_original(boxes[keep], scale, int(pad_x), int(pad_y), width, height)
        return [
            Detection(CLASSES[c], float(s), tuple(float(v) for v in b))
            for b, s, c in zip(boxes, scores[keep], classes[keep])
        ]


def draw(image: np.ndarray, dets: list[Detection]) -> np.ndarray:
    """Copy of the image with a labelled box per detection."""
    canvas = Image.fromarray(image)
    pen = ImageDraw.Draw(canvas)
    line = max(2, round(min(canvas.size) / 300))
    for d in dets:
        color = COLORS[d.cls]
        pen.rectangle(d.box, outline=color, width=line)
        pen.text((d.box[0] + 3, d.box[1] + 3), f"{d.cls} {d.conf:.2f}", fill=color)
    return np.asarray(canvas)
