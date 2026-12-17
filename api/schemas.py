"""Response models. They also generate the OpenAPI documentation at /docs."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Status = Literal["PASS", "FAIL", "REVIEW", "DEMO"]
Mode = Literal["model", "demo"]


class Base(BaseModel):
    model_config = ConfigDict(protected_namespaces=())


class ErrorDetail(Base):
    code: str
    message: str
    request_id: str


class ErrorResponse(Base):
    error: ErrorDetail


class Result(Base):
    mode: Mode
    quality_status: Status = Field(
        description="REVIEW: a person must decide. DEMO: no model ran, so this is not a decision."
    )
    predicted_class: str | None
    confidence: float | None = Field(ge=0, le=100, description="Score of the predicted class, %")
    probabilities: dict[str, float] | None = Field(
        description="Model scores in %. They are not calibrated probabilities."
    )
    threshold: float | None = Field(description="FAIL when the defective score reaches this, %")
    warnings: list[str] = []


class PredictionResponse(Result):
    request_id: str
    model_version: str
    inference_time_ms: float
    timestamp: str


class ActivationStats(Base):
    mean: float
    strong_area_percent: float


class GradCamResponse(PredictionResponse):
    note: str
    activation: ActivationStats | None
    images: dict[str, str] = Field(description="Base64 PNG: original, heatmap, overlay, comparison")


class BatchItem(Result):
    filename: str
    quality_status: Literal["PASS", "FAIL", "REVIEW", "DEMO", "ERROR"]
    error: str | None = None


class BatchResponse(Base):
    request_id: str
    model_version: str
    summary: dict[str, int]
    results: list[BatchItem]


class HealthResponse(Base):
    status: Literal["healthy", "demo", "degraded"]
    mode: Mode
    model_loaded: bool
    api_version: str
    detail: str | None = None


class ModelInfoResponse(Base):
    mode: Mode
    model_version: str
    architecture: str
    class_names: list[str]
    image_size: int
    threshold: float
    dataset: str | None
    test_metrics: dict | None
