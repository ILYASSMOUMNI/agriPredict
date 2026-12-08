from datetime import UTC, datetime, timedelta
from uuid import uuid4

from pydantic import BaseModel, Field
from sqlalchemy import Column, String, Table, Text, insert, select, update
from sqlalchemy.dialects.postgresql import insert as postgres_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from .drift import Monitor
from .guidance import advice_for
from .schemas import CameraAlert, CameraCapture, CameraStatus, Diagnosis
from .storage import History

REQUIRED_CAPTURES = 3
MAX_CAPTURE_GAP = timedelta(minutes=5)
ALERT_COOLDOWN = timedelta(minutes=30)


def alert_priority(diagnosis: Diagnosis) -> str:
    if diagnosis.model.mode == "trained" and not diagnosis.uncertain:
        if advice_for(diagnosis.class_id).urgency == "high":
            return "high"
    return "standard"


class CameraState(BaseModel):
    camera: CameraStatus | None = None
    streak_class: str | None = None
    streak_count: int = 0
    recent_alerts: dict[str, datetime] = Field(default_factory=dict)

    def record(self, camera_id: str, captured_at: datetime, diagnosis: Diagnosis) -> CameraCapture:
        prior = self.camera
        if prior is not None and captured_at <= prior.last_capture:
            return CameraCapture(camera=prior)

        if prior is not None:
            if (
                captured_at - prior.last_capture > MAX_CAPTURE_GAP
                or diagnosis.model != prior.model
                or diagnosis.plot != prior.plot
            ):
                self.streak_class, self.streak_count = None, 0
            if diagnosis.plot != prior.plot:
                self.recent_alerts.clear()

        self.camera = CameraStatus(
            id=camera_id,
            plot=diagnosis.plot,
            last_capture=captured_at,
            label=diagnosis.label,
            uncertain=diagnosis.uncertain,
            model=diagnosis.model,
        )
        if diagnosis.uncertain or diagnosis.class_id == "healthy":
            self.streak_class, self.streak_count = None, 0
            return CameraCapture(camera=self.camera)

        if diagnosis.class_id != self.streak_class:
            self.streak_class, self.streak_count = diagnosis.class_id, 0
        self.streak_count = min(self.streak_count + 1, REQUIRED_CAPTURES)
        key = f"{diagnosis.model.mode}:{diagnosis.class_id}"
        last_alert = self.recent_alerts.get(key)
        if self.streak_count < REQUIRED_CAPTURES or (
            last_alert is not None and captured_at - last_alert < ALERT_COOLDOWN
        ):
            return CameraCapture(camera=self.camera)

        self.recent_alerts[key] = captured_at
        self.streak_count = 0
        return CameraCapture(
            camera=self.camera,
            alert=CameraAlert(
                id=str(uuid4()),
                camera_id=camera_id,
                created_at=captured_at,
                plot=diagnosis.plot,
                label=diagnosis.label,
                model=diagnosis.model,
                priority=alert_priority(diagnosis),
            ),
        )


class Surveillance:
    def __init__(self, history: History, monitor: Monitor | None = None):
        self.engine = history.engine
        self.monitor = monitor
        self.cameras = Table(
            "cameras",
            history.metadata,
            Column("id", String(64), primary_key=True),
            Column("payload", Text, nullable=False),
        )
        self.alerts = Table(
            "camera_alerts",
            history.metadata,
            Column("id", String(36), primary_key=True),
            Column("created_at", String(40), nullable=False, index=True),
            Column("read_at", String(40), nullable=True),
            Column("payload", Text, nullable=False),
        )

    def record(
        self, camera_id: str, captured_at: datetime, diagnosis: Diagnosis, brightness: float | None = None
    ) -> CameraCapture:
        upsert = sqlite_insert if self.engine.dialect.name == "sqlite" else postgres_insert
        with self.engine.begin() as connection:
            connection.execute(upsert(self.cameras).values(
                id=camera_id, payload=CameraState().model_dump_json()
            ).on_conflict_do_nothing(index_elements=["id"]))
            query = select(self.cameras.c.payload).where(self.cameras.c.id == camera_id).with_for_update()
            state = CameraState.model_validate_json(connection.execute(query).scalar_one())
            accepted = state.camera is None or captured_at > state.camera.last_capture
            result = state.record(camera_id, captured_at, diagnosis)
            connection.execute(
                update(self.cameras).where(self.cameras.c.id == camera_id).values(payload=state.model_dump_json())
            )
            if result.alert is not None:
                self._insert_alert(connection, result.alert)
            if accepted and self.monitor and brightness is not None:
                self.monitor.add_capture(connection, diagnosis, brightness)
            return result

    def add_manual_alert(self, connection, diagnosis: Diagnosis):
        if alert_priority(diagnosis) != "high":
            return
        alert = CameraAlert(
            id=diagnosis.id,
            camera_id=None,
            created_at=diagnosis.created_at,
            plot=diagnosis.plot,
            label=diagnosis.label,
            model=diagnosis.model,
            source="manual",
            priority="high",
            diagnosis_id=diagnosis.id,
        )
        self._insert_alert(connection, alert)

    def _insert_alert(self, connection, alert: CameraAlert):
        connection.execute(insert(self.alerts).values(
            id=alert.id,
            created_at=alert.created_at.isoformat(),
            payload=alert.model_dump_json(),
        ))

    def camera_statuses(self) -> list[CameraStatus]:
        with self.engine.connect() as connection:
            rows = connection.scalars(select(self.cameras.c.payload).order_by(self.cameras.c.id))
            states = [CameraState.model_validate_json(row) for row in rows]
        return [state.camera for state in states if state.camera is not None]

    def recent_alerts(self, limit: int) -> list[CameraAlert]:
        query = select(self.alerts.c.payload, self.alerts.c.read_at).order_by(
            self.alerts.c.created_at.desc(), self.alerts.c.id.desc()
        ).limit(limit)
        with self.engine.connect() as connection:
            rows = connection.execute(query).all()
        return [self._alert(payload, read_at) for payload, read_at in rows]

    def mark_read(self, alert_id: str) -> CameraAlert | None:
        table = self.alerts
        with self.engine.begin() as connection:
            connection.execute(
                update(table).where(table.c.id == alert_id, table.c.read_at.is_(None))
                .values(read_at=datetime.now(UTC).isoformat())
            )
            row = connection.execute(select(table.c.payload, table.c.read_at).where(table.c.id == alert_id)).one_or_none()
        return self._alert(*row) if row is not None else None

    @staticmethod
    def _alert(payload: str, read_at: str | None) -> CameraAlert:
        alert = CameraAlert.model_validate_json(payload)
        return alert.model_copy(update={"read_at": datetime.fromisoformat(read_at) if read_at else None})
