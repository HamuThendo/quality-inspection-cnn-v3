"""The state behind the API: the loaded model, or the reason there is none."""

import logging

from PIL import Image

from api.config import Settings
from model.inference import Inspector, ModelLoadError, Prediction

logger = logging.getLogger("quality_api")


class ModelUnavailableError(RuntimeError):
    pass


class InspectionService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.inspector: Inspector | None = None
        self.load_error: str | None = None

    def load(self) -> None:
        if self.settings.mode == "demo":
            logger.warning("demo mode: no model is loaded and no inspection decisions are made")
            return
        try:
            self.inspector = Inspector(self.settings.model_dir)
            logger.info("model loaded: %s", self.version)
        except ModelLoadError as exc:
            self.load_error = str(exc)
            logger.error("model not loaded: %s", exc)

    @property
    def version(self) -> str:
        return self.inspector.metadata["model_version"] if self.inspector else "none"

    def require_model(self) -> Inspector:
        if self.inspector is None:
            raise ModelUnavailableError("No trained model is loaded, so nothing can be inspected.")
        return self.inspector

    def inspect(self, images: list[Image.Image]) -> list[dict]:
        if self.settings.mode == "demo":
            return [self.demo_result() for _ in images]
        return [self.describe(p) for p in self.require_model().predict(images)]

    def describe(self, prediction: Prediction) -> dict:
        inspector = self.require_model()
        good, defective = inspector.metadata["class_names"]
        bad = round(prediction.p_defective * 100, 2)
        scores = {good: round(100 - bad, 2), defective: bad}
        return {
            "mode": "model",
            "quality_status": prediction.quality_status,
            "predicted_class": prediction.predicted_class,
            "confidence": scores[prediction.predicted_class],
            "probabilities": scores,
            "threshold": round(inspector.threshold * 100, 2),
            "warnings": prediction.warnings,
        }

    @staticmethod
    def demo_result() -> dict:
        """No numbers at all: an invented score could be mistaken for an inspection."""
        return {
            "mode": "demo",
            "quality_status": "DEMO",
            "predicted_class": None,
            "confidence": None,
            "probabilities": None,
            "threshold": None,
            "warnings": ["Demo mode: no model ran. This is not an inspection result."],
        }
