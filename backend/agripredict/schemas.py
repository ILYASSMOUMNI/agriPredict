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


class ModelManifest(BaseModel):
    schema_version: Literal[1]
    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    class_ids: list[str]
    confidence_threshold: float = Field(ge=0, le=1)
    onnx_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")

