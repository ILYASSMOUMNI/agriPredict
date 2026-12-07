from datetime import UTC, datetime, timedelta
from math import log2
from pathlib import Path
from typing import Literal
from uuid import uuid4

from PIL import Image, ImageStat
from pydantic import BaseModel, Field
from sqlalchemy import Column, Float, Index, String, Table, Text, select

from .schemas import Diagnosis
from .storage import History

MIN_SAMPLES = 12
WINDOW = 100
BINS = 8
THRESHOLD = 0.15


class Reference(BaseModel):
    source: str
    revision: str
    brightness: list[float] = Field(min_length=MIN_SAMPLES)


class DriftReading(BaseModel):
    status: Literal["unavailable", "pending", "normal", "alert"]
    threshold: float = THRESHOLD
    minimum_samples: int = MIN_SAMPLES
    distance: float | None = None
    reference_count: int = 0
    sample_count: int = 0
    reference_bins: list[int] = Field(default_factory=list)
    sample_bins: list[int] = Field(default_factory=list)


class DriftSimulation(BaseModel):
    id: str
    created_at: datetime
    scenario: Literal["control", "dark"]
    reading: DriftReading


def measure_light(photo: Image.Image) -> float:
    sample = photo.resize((128, 128), Image.Resampling.BILINEAR).convert("L")
    return ImageStat.Stat(sample).mean[0] / 255.0


def histogram(observations: list[float]) -> list[int]:
    counts = [0] * BINS
    for value in observations:
        counts[min(BINS - 1, max(0, int(value * BINS)))] += 1
    return counts


def compare(reference: list[float], samples: list[float]) -> DriftReading:
    reference_bins, sample_bins = histogram(reference), histogram(samples)
    reading = DriftReading(
        status="pending", reference_count=len(reference), sample_count=len(samples),
        reference_bins=reference_bins, sample_bins=sample_bins,
    )
    if len(samples) < MIN_SAMPLES:
        return reading
    # Jensen–Shannon distance, using base-two logarithms so the range is 0–1.
    divergence = 0.0
    for left, right in zip(reference_bins, sample_bins, strict=True):
        p, q = left / len(reference), right / len(samples)
        midpoint = (p + q) / 2
        if p:
            divergence += p * log2(p / midpoint) / 2
        if q:
            divergence += q * log2(q / midpoint) / 2
    reading.distance = max(0.0, divergence) ** 0.5
    reading.status = "alert" if reading.distance >= THRESHOLD else "normal"
    return reading


class Monitor:
    def __init__(self, history: History, reference_path: Path):
        self.engine = history.engine
        self.reference_path = reference_path
        self.samples = Table(
            "monitor_samples", history.metadata,
            Column("id", String(36), primary_key=True),
            Column("model_version", String(160), nullable=False),
            Column("created_at", String(40), nullable=False),
            Column("brightness", Float, nullable=False),
        )
        Index("ix_monitor_samples_version_date", self.samples.c.model_version, self.samples.c.created_at)
        self.simulations = Table(
            "drift_simulations", history.metadata,
            Column("id", String(36), primary_key=True),
            Column("created_at", String(40), nullable=False, index=True),
            Column("payload", Text, nullable=False),
        )

    def get_reference(self) -> Reference | None:
        try:
            reference = Reference.model_validate_json(self.reference_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not all(0 <= value <= 1 for value in reference.brightness):
            return None
        return reference

    def add_capture(self, connection, diagnosis: Diagnosis, light: float):
        if diagnosis.model.mode != "trained" or not diagnosis.model.version:
            return
        connection.execute(self.samples.insert().values(
            id=diagnosis.id, model_version=diagnosis.model.version,
            created_at=diagnosis.created_at.isoformat(), brightness=light,
        ))

    def live(self, version: str | None) -> DriftReading:
        reference = self.get_reference()
        if reference is None:
            return DriftReading(status="unavailable")
        table = self.samples
        cutoff = (datetime.now(UTC) - timedelta(days=7)).isoformat()
        query = select(table.c.brightness).where(
            table.c.model_version == version, table.c.created_at >= cutoff,
        ).order_by(table.c.created_at.desc()).limit(WINDOW)
        with self.engine.connect() as connection:
            samples = list(connection.scalars(query)) if version else []
        return compare(reference.brightness, samples)

    def simulate(self, scenario: Literal["control", "dark"]) -> DriftSimulation | None:
        reference = self.get_reference()
        if reference is None:
            return None
        samples = reference.brightness if scenario == "control" else [value * 0.25 for value in reference.brightness]
        simulation = DriftSimulation(
            id=str(uuid4()), created_at=datetime.now(UTC), scenario=scenario,
            reading=compare(reference.brightness, samples),
        )
        with self.engine.begin() as connection:
            connection.execute(self.simulations.insert().values(
                id=simulation.id, created_at=simulation.created_at.isoformat(), payload=simulation.model_dump_json(),
            ))
        return simulation

    def recent_simulations(self) -> list[DriftSimulation]:
        query = select(self.simulations.c.payload).order_by(self.simulations.c.created_at.desc()).limit(10)
        with self.engine.connect() as connection:
            return [DriftSimulation.model_validate_json(row) for row in connection.scalars(query)]
