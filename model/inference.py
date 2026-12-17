"""Load a trained model safely and turn images into inspection results."""

import hashlib
import json
import threading
from dataclasses import dataclass
from pathlib import Path

import keras
import numpy as np
from PIL import Image

from model.gradcam import GradCam, render
from model.preprocessing import domain_warnings, to_model_input

REQUIRED_METADATA = {"model_version", "class_names", "image_size", "threshold", "model_sha256"}


class ModelLoadError(RuntimeError):
    """The model files are missing, damaged or do not belong together."""


@dataclass(frozen=True)
class Prediction:
    predicted_class: str
    p_defective: float
    quality_status: str
    warnings: list[str]


class Inspector:
    """A loaded model together with the threshold it was validated with."""

    def __init__(self, model_dir: Path):
        model_path = model_dir / "quality_model.keras"
        metadata_path = model_dir / "metadata.json"
        for path in (model_path, metadata_path):
            if not path.is_file():
                raise ModelLoadError(f"{path.name} was not found")
        try:
            self.metadata = json.loads(metadata_path.read_text())
        except ValueError as exc:
            raise ModelLoadError("metadata.json is not valid JSON") from exc
        missing = REQUIRED_METADATA - self.metadata.keys()
        if missing:
            raise ModelLoadError(f"metadata.json lacks {sorted(missing)}")
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if digest != self.metadata["model_sha256"]:
            raise ModelLoadError("the model file does not match metadata.json")
        try:
            self.model = keras.models.load_model(model_path, compile=False)
        except Exception as exc:
            raise ModelLoadError("Keras could not read the model file") from exc
        self.size = int(self.metadata["image_size"])
        self.threshold = float(self.metadata["threshold"])
        if self.model.input_shape != (None, self.size, self.size, 3):
            raise ModelLoadError("the model input size does not match metadata.json")
        self._gradcam = GradCam(self.model)
        self._lock = threading.Lock()
        self.predict([Image.new("RGB", (self.size, self.size))])  # warm up

    def _judge(self, image: Image.Image, score: float) -> Prediction:
        good, defective = self.metadata["class_names"]
        is_defective = score >= self.threshold
        warnings = domain_warnings(image)
        status = "REVIEW" if warnings else "FAIL" if is_defective else "PASS"
        return Prediction(defective if is_defective else good, score, status, warnings)

    def predict(self, images: list[Image.Image]) -> list[Prediction]:
        batch = np.stack([to_model_input(image, self.size) for image in images])
        with self._lock:
            scores = np.asarray(self.model(batch.astype("float32"), training=False))[:, 0]
        return [self._judge(i, float(s)) for i, s in zip(images, scores, strict=True)]

    def explain(self, image: Image.Image) -> tuple[Prediction, np.ndarray, dict]:
        pixels = to_model_input(image, self.size)
        with self._lock:
            heatmap, score = self._gradcam(pixels)
        return self._judge(image, score), heatmap, render(image, heatmap)
