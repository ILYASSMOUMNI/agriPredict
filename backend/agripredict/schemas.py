from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

ModelMode = Literal["trained", "demo", "unavailable"]


class ModelStatus(BaseModel):
    mode: ModelMode
    name: str | None = None
    version: str | None = None


class Diagnosis(BaseModel):
    id: str
    created_at: datetime
    filename: str
    plot: str | None
    class_id: str
    label: str
    confidence: float | None = None
    uncertain: bool = False
    model: ModelStatus


ReviewStatus = Literal["pending", "monitor", "resolved"]


class Review(BaseModel):
    status: ReviewStatus = "pending"
    note: str = Field(default="", max_length=2000)


class ReviewUpdate(Review):
    plot: str | None = Field(default=None, max_length=100)


class AnalysisDetail(BaseModel):
    diagnosis: Diagnosis
    review: Review
    has_photo: bool


class PlotDraft(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    location: str = Field(default="", max_length=160)
    description: str = Field(default="", max_length=600)


class Plot(PlotDraft):
    id: str


class PlotDetail(BaseModel):
    plot: Plot
    analyses: list[AnalysisDetail]


class EvaluationScores(BaseModel):
    class_ids: list[str]
    metrics: dict[str, float]
    test_confusion_matrix: list[list[int]]


class Evaluation(EvaluationScores):
    model_version: str


class ModelBenchmark(BaseModel):
    name: str
    validation_f1_macro: float
    test_f1_macro: float
    test_images: int
    test_errors: int


class CameraStatus(BaseModel):
    id: str
    plot: str | None
    last_capture: datetime
    label: str
    uncertain: bool
    model: ModelStatus


class CameraAlert(BaseModel):
    id: str
    camera_id: str
    created_at: datetime
    plot: str | None
    label: str
    model: ModelStatus
    read_at: datetime | None = None


class CameraCapture(BaseModel):
    camera: CameraStatus
    alert: CameraAlert | None = None


class ModelManifest(BaseModel):
    schema_version: Literal[1]
    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    class_ids: list[str]
    confidence_threshold: float = Field(ge=0, le=1)
    onnx_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")

