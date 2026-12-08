from io import BytesIO
from uuid import uuid4

from PIL import Image
from sqlalchemy import JSON, Column, LargeBinary, String, Table, Text, cast, func, select, update
from sqlalchemy.dialects.postgresql import insert as postgres_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import IntegrityError

from .contract import model_crop
from .drift import Monitor, measure_light
from .schemas import AnalysisDetail, Diagnosis, Plot, PlotDetail, PlotDraft, Review, ReviewUpdate
from .storage import History
from .surveillance import Surveillance


class PlotExists(ValueError):
    pass


class FollowUp:
    def __init__(self, history: History, monitor: Monitor | None = None, surveillance: Surveillance | None = None):
        self.history = history
        self.monitor = monitor
        self.surveillance = surveillance
        self.engine = history.engine
        self.details = Table(
            "analysis_followup",
            history.metadata,
            Column("id", String(36), primary_key=True),
            Column("status", String(12), nullable=False),
            Column("note", Text, nullable=False),
            Column("photo", LargeBinary, nullable=True),
            Column("model_crop", LargeBinary, nullable=True),
        )
        self.plots = Table(
            "plots",
            history.metadata,
            Column("id", String(36), primary_key=True),
            Column("name_key", Text, unique=True, nullable=False),
            Column("name", String(100), nullable=False),
            Column("location", String(160), nullable=False),
            Column("description", Text, nullable=False),
        )
        table = self.history.table
        self.detail_query = select(
            table.c.payload,
            self.details.c.status,
            self.details.c.note,
            self.details.c.photo.is_not(None).label("has_photo"),
        ).select_from(table.outerjoin(self.details, table.c.id == self.details.c.id))

    def save_capture(self, diagnosis: Diagnosis, photo: Image.Image):
        brightness = measure_light(photo) if self.monitor and diagnosis.model.mode == "trained" else None
        crop = BytesIO()
        model_crop(photo).save(crop, "PNG")
        photo.thumbnail((768, 768))
        preview = BytesIO()
        photo.save(preview, "JPEG", quality=88)
        with self.engine.begin() as connection:
            self.history.insert(connection, diagnosis)
            connection.execute(self.details.insert().values(
                id=diagnosis.id, status="pending", note="",
                photo=preview.getvalue(), model_crop=crop.getvalue(),
            ))
            if self.monitor and brightness is not None:
                self.monitor.add_capture(connection, diagnosis, brightness)
            if self.surveillance:
                self.surveillance.add_manual_alert(connection, diagnosis)

    @staticmethod
    def _detail(row) -> AnalysisDetail:
        return AnalysisDetail(
            diagnosis=Diagnosis.model_validate_json(row.payload),
            review=Review(status=row.status or "pending", note=row.note or ""),
            has_photo=row.has_photo,
        )

    def analysis(self, analysis_id: str) -> AnalysisDetail | None:
        with self.engine.connect() as connection:
            row = connection.execute(
                self.detail_query.where(self.history.table.c.id == analysis_id)
            ).one_or_none()
        return self._detail(row) if row else None

    def update_review(self, analysis_id: str, review: ReviewUpdate) -> AnalysisDetail | None:
        table = self.history.table
        upsert = sqlite_insert if self.engine.dialect.name == "sqlite" else postgres_insert
        with self.engine.begin() as connection:
            # Take the write lock before reading the record on SQLite.
            if self.engine.dialect.name == "sqlite":
                connection.execute(update(table).where(table.c.id == analysis_id).values(payload=table.c.payload))
            payload = connection.scalar(
                select(table.c.payload).where(table.c.id == analysis_id).with_for_update()
            )
            if payload is None:
                return None
            diagnosis = Diagnosis.model_validate_json(payload)
            diagnosis.plot = review.plot.strip() or None if review.plot else None
            connection.execute(update(table).where(table.c.id == analysis_id).values(payload=diagnosis.model_dump_json()))
            values = {"status": review.status, "note": review.note.strip()}
            connection.execute(upsert(self.details).values(id=analysis_id, **values)
                               .on_conflict_do_update(index_elements=["id"], set_=values))
            row = connection.execute(self.detail_query.where(table.c.id == analysis_id)).one()
            return self._detail(row)

    def media(self, analysis_id: str, *, crop: bool = False) -> bytes | None:
        image = self.details.c.model_crop if crop else self.details.c.photo
        with self.engine.connect() as connection:
            return connection.scalar(select(image).where(self.details.c.id == analysis_id))

    def list_plots(self) -> list[Plot]:
        with self.engine.connect() as connection:
            rows = connection.execute(select(self.plots).order_by(self.plots.c.name_key)).mappings()
            return [Plot.model_validate(row) for row in rows]

    def create_plot(self, draft: PlotDraft) -> Plot:
        name = draft.name.strip()
        if not name:
            raise ValueError("Donnez un nom à la parcelle.")
        plot = Plot(id=str(uuid4()), name=name, location=draft.location.strip(), description=draft.description.strip())
        try:
            with self.engine.begin() as connection:
                connection.execute(self.plots.insert().values(**plot.model_dump(), name_key=name.casefold()))
        except IntegrityError as error:
            raise PlotExists("Cette parcelle existe déjà.") from error
        return plot

    def plot_detail(self, plot_id: str) -> PlotDetail | None:
        with self.engine.connect() as connection:
            row = connection.execute(select(self.plots).where(self.plots.c.id == plot_id)).mappings().one_or_none()
            if row is None:
                return None
            plot = Plot.model_validate(row)
            table = self.history.table
            if self.engine.dialect.name == "sqlite":
                plot_field = func.json_extract(table.c.payload, "$.plot")
            else:
                plot_field = cast(table.c.payload, JSON)["plot"].as_string()
            query = self.detail_query.where(func.lower(plot_field) == func.lower(plot.name)).order_by(
                table.c.created_at.desc(), table.c.id.desc()
            ).limit(100)
            return PlotDetail(plot=plot, analyses=[self._detail(item) for item in connection.execute(query)])
