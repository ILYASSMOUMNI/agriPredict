"""Boucle Human-in-the-Loop : validation/correction expert et export pour réentraînement."""

import csv
from datetime import UTC, datetime
from io import BytesIO, StringIO
from zipfile import ZIP_DEFLATED, ZipFile

from sqlalchemy import Boolean, Column, String, Table, Text, select
from sqlalchemy.dialects.postgresql import insert as postgres_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from .contract import CLASSES
from .followup import FollowUp
from .schemas import ExpertFeedback, FeedbackStats, FeedbackUpdate
from .storage import History


class FeedbackLoop:
    def __init__(self, history: History):
        self.history = history
        self.engine = history.engine
        self.table = Table(
            "analysis_feedback",
            history.metadata,
            Column("id", String(36), primary_key=True),
            Column("reviewed_at", String(40), nullable=False, index=True),
            Column("predicted_class", String(32), nullable=False),
            Column("true_class", String(32), nullable=False),
            Column("is_correct", Boolean, nullable=False),
            Column("model_version", String(160), nullable=True),
            Column("comment", Text, nullable=False),
        )

    @staticmethod
    def _to_schema(row) -> ExpertFeedback:
        return ExpertFeedback(
            is_correct=bool(row.is_correct),
            true_class_id=row.true_class,
            true_label=CLASSES.get(row.true_class, row.true_class),
            comment=row.comment or "",
            reviewed_at=datetime.fromisoformat(row.reviewed_at),
        )

    def get(self, analysis_id: str) -> ExpertFeedback | None:
        with self.engine.connect() as connection:
            row = connection.execute(
                select(self.table).where(self.table.c.id == analysis_id)
            ).one_or_none()
        return self._to_schema(row) if row else None

    def submit(self, followup: FollowUp, analysis_id: str, payload: FeedbackUpdate) -> ExpertFeedback | None:
        detail = followup.analysis(analysis_id)
        if detail is None:
            return None
        predicted = detail.diagnosis.class_id
        true_class = predicted if payload.is_correct else (payload.true_class_id or "")
        if true_class not in CLASSES:
            raise ValueError("Classe réelle invalide pour la correction expert.")
        is_correct = true_class == predicted
        now = datetime.now(UTC)
        values = {
            "reviewed_at": now.isoformat(),
            "predicted_class": predicted,
            "true_class": true_class,
            "is_correct": is_correct,
            "model_version": detail.diagnosis.model.version,
            "comment": payload.comment.strip(),
        }
        upsert = sqlite_insert if self.engine.dialect.name == "sqlite" else postgres_insert
        with self.engine.begin() as connection:
            connection.execute(
                upsert(self.table)
                .values(id=analysis_id, **values)
                .on_conflict_do_update(index_elements=["id"], set_=values)
            )
            row = connection.execute(select(self.table).where(self.table.c.id == analysis_id)).one()
        return self._to_schema(row)

    def stats(self, followup: FollowUp) -> FeedbackStats:
        with self.engine.connect() as connection:
            rows = list(connection.execute(select(self.table)))
            photos_present = set(
                connection.scalars(
                    select(followup.details.c.id).where(followup.details.c.photo.is_not(None))
                )
            )
        total = len(rows)
        confirmed = sum(1 for r in rows if r.is_correct)
        corrected = total - confirmed
        ready = sum(1 for r in rows if r.id in photos_present)
        accuracy = round(confirmed / total, 4) if total else None
        return FeedbackStats(
            total_reviewed=total,
            confirmed_correct=confirmed,
            corrected_count=corrected,
            field_accuracy=accuracy,
            ready_for_retraining=ready,
        )

    def export_retraining_zip(self, followup: FollowUp) -> bytes:
        with self.engine.connect() as connection:
            rows = list(
                connection.execute(select(self.table).order_by(self.table.c.reviewed_at.desc()))
            )

        csv_buf = StringIO()
        writer = csv.writer(csv_buf)
        writer.writerow(
            [
                "analysis_id",
                "image_path",
                "true_class_id",
                "predicted_class_id",
                "is_correct",
                "model_version",
                "reviewed_at",
                "comment",
            ]
        )

        zip_buf = BytesIO()
        with ZipFile(zip_buf, "w", compression=ZIP_DEFLATED) as archive:
            for row in rows:
                photo_bytes = followup.media(row.id, crop=False)
                rel_path = ""
                if photo_bytes:
                    rel_path = f"images/{row.true_class}/{row.id}.jpg"
                    archive.writestr(rel_path, photo_bytes)
                writer.writerow(
                    [
                        row.id,
                        rel_path,
                        row.true_class,
                        row.predicted_class,
                        "true" if row.is_correct else "false",
                        row.model_version or "",
                        row.reviewed_at,
                        row.comment or "",
                    ]
                )
            archive.writestr("retraining_labels.csv", csv_buf.getvalue().encode("utf-8"))
        return zip_buf.getvalue()
