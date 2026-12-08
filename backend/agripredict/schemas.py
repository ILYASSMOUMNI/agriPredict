from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

ModelMode = Literal["trained", "demo", "unavailable"]
OUT_OF_SCOPE_LABEL = "Photo hors périmètre"
INCONCLUSIVE_LABEL = "Analyse non concluante"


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

    @model_validator(mode="after")
    def hide_unreliable_class(self):
        if self.uncertain:
            self.label = OUT_OF_SCOPE_LABEL if self.class_id == "unsupported" else INCONCLUSIVE_LABEL
            self.class_id = "unsupported" if self.class_id == "unsupported" else "uncertain"
            self.confidence = None
        return self


ReviewStatus = Literal["pending", "monitor", "resolved"]


class Review(BaseModel):
    status: ReviewStatus = "pending"
    note: str = Field(default="", max_length=2000)


class ReviewUpdate(Review):
    plot: str | None = Field(default=None, max_length=100)


class AgronomicAdvice(BaseModel):
    class_id: str
    urgency: Literal["low", "medium", "high"]
    urgency_label: str
    summary: str
    symptoms_to_confirm: list[str]
    immediate_actions: list[str]
    biological_treatments: list[str]
    prevention: list[str]
    source: Literal["reference", "llm"] = "reference"
    llm_model: str | None = None
    context_used: list[str] = Field(default_factory=list)


class PlanRequest(BaseModel):
    farmer_context: str = Field(default="", max_length=600)
    city: str | None = Field(default=None, max_length=120)


class ExpertFeedback(BaseModel):
    is_correct: bool
    true_class_id: str
    true_label: str
    comment: str = ""
    reviewed_at: datetime


class FeedbackUpdate(BaseModel):
    is_correct: bool
    true_class_id: str | None = None
    comment: str = Field(default="", max_length=500)


class FeedbackStats(BaseModel):
    total_reviewed: int
    confirmed_correct: int
    corrected_count: int
    field_accuracy: float | None = None
    ready_for_retraining: int


class DiseaseRiskScore(BaseModel):
    class_id: str
    label: str
    score: int
    level: Literal["low", "moderate", "high"]


class WeatherRiskReport(BaseModel):
    location: str
    latitude: float
    longitude: float
    fetched_at: datetime
    avg_temp_c: float
    max_humidity_pct: float
    rain_48h_mm: float
    recent_plot_diseases: int = 0
    overall_level: Literal["low", "moderate", "high"]
    diseases: list[DiseaseRiskScore]
    recommendation: str


class AnalysisDetail(BaseModel):
    diagnosis: Diagnosis
    review: Review
    has_photo: bool
    guidance: AgronomicAdvice | None = None
    feedback: ExpertFeedback | None = None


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

    @model_validator(mode="after")
    def hide_unreliable_class(self):
        if self.uncertain and self.label != OUT_OF_SCOPE_LABEL:
            self.label = INCONCLUSIVE_LABEL
        return self


class CameraAlert(BaseModel):
    id: str
    camera_id: str | None
    created_at: datetime
    plot: str | None
    label: str
    model: ModelStatus
    read_at: datetime | None = None
    source: Literal["camera", "manual"] = "camera"
    priority: Literal["standard", "high"] = "standard"
    diagnosis_id: str | None = None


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

