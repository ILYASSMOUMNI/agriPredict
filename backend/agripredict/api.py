import logging
import os
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path as FilePath
from typing import Annotated, Literal
from uuid import UUID, uuid4

from fastapi import FastAPI, File, Form, HTTPException, Path, Query, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from .benchmark import load_benchmarks
from .classifier import MAX_BYTES, Classifier, DemoClassifier, OnnxClassifier, decode_image
from .contract import CLASSES
from .followup import FollowUp, PlotExists
from .reports import analysis_report
from .schemas import (
    AnalysisDetail, CameraAlert, CameraCapture, CameraStatus, Diagnosis, Evaluation,
    ModelBenchmark, ModelStatus, Plot, PlotDetail, PlotDraft, ReviewUpdate,
)
from .storage import History
from .surveillance import Surveillance

logger = logging.getLogger(__name__)


def create_app(
    *,
    database_url: str | None = None,
    model_directory: FilePath | None = None,
    mode: Literal["trained", "demo"] | None = None,
) -> FastAPI:
    history = History(database_url or os.getenv("AGRIPREDICT_DATABASE_URL", "sqlite:///data/agripredict.db"))
    followup = FollowUp(history)
    surveillance = Surveillance(history)
    path = model_directory or FilePath(os.getenv("AGRIPREDICT_MODEL_DIR", "artifacts/model"))
    configured_mode = mode or os.getenv("AGRIPREDICT_MODE", "trained")
    if configured_mode not in {"trained", "demo"}:
        raise ValueError("AGRIPREDICT_MODE doit valoir trained ou demo.")
    classifier: Classifier | None = None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        nonlocal classifier
        history.initialize()
        try:
            if configured_mode == "demo":
                classifier = DemoClassifier()
            elif path.exists():
                try:
                    classifier = OnnxClassifier(path)
                except Exception:
                    logger.exception("Impossible de charger l’artefact du modèle %s.", path)
            yield
        finally:
            classifier = None
            history.engine.dispose()

    app = FastAPI(title="AgriPredict", version="0.1.0", lifespan=lifespan)
    origins = os.getenv(
        "AGRIPREDICT_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8080,http://127.0.0.1:8080",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[origin.strip() for origin in origins.split(",") if origin.strip()],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/v1/model", response_model=ModelStatus)
    def model_status():
        return classifier.status if classifier else ModelStatus(mode="unavailable")

    @app.get("/api/v1/model/evaluation", response_model=Evaluation | None)
    def model_evaluation():
        evaluation = path / "evaluation.json"
        if not isinstance(classifier, OnnxClassifier) or not evaluation.is_file():
            return None
        try:
            result = Evaluation.model_validate_json(evaluation.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            logger.exception("Évaluation illisible.")
            return None
        if result.model_version != classifier.status.version or result.class_ids != classifier.manifest.class_ids:
            return None
        return result

    @app.get("/api/v1/model/comparison", response_model=list[ModelBenchmark])
    def model_comparison():
        return load_benchmarks(path.parent)

    @app.get("/api/v1/diagnoses", response_model=list[Diagnosis])
    def recent(limit: Annotated[int, Query(ge=1, le=100)] = 30):
        return history.recent(limit)

    def classify_upload(image: UploadFile, plot: str | None) -> tuple[Diagnosis, Image.Image]:
        data = image.file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "Le fichier dépasse 8 Mio.")
        try:
            photo = decode_image(data)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        if classifier is None:
            raise HTTPException(503, "Aucun modèle entraîné n’est chargé.")
        try:
            prediction = classifier.predict(photo)
        except Exception as error:
            logger.exception("Échec de l’inférence.")
            raise HTTPException(503, "Le modèle n’a pas pu analyser la photo.") from error
        filename = (image.filename or "photo").replace("\\", "/").split("/")[-1][:255]
        diagnosis = Diagnosis(
            id=str(uuid4()),
            created_at=datetime.now(UTC),
            filename=filename or "photo",
            plot=plot.strip() or None if plot else None,
            class_id=prediction.class_id,
            label=CLASSES[prediction.class_id],
            confidence=prediction.confidence,
            uncertain=prediction.uncertain,
            model=classifier.status,
        )
        return diagnosis, photo

    @app.post("/api/v1/diagnoses", response_model=Diagnosis, status_code=201)
    def diagnose(
        image: Annotated[UploadFile, File()],
        plot: Annotated[str | None, Form(max_length=100)] = None,
    ):
        diagnosis, photo = classify_upload(image, plot)
        followup.save_capture(diagnosis, photo)
        return diagnosis

    @app.get("/api/v1/plots", response_model=list[Plot])
    def plots():
        return followup.list_plots()

    @app.post("/api/v1/plots", response_model=Plot, status_code=201)
    def create_plot(draft: PlotDraft):
        try:
            return followup.create_plot(draft)
        except PlotExists as error:
            raise HTTPException(409, str(error)) from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/v1/plots/{plot_id}", response_model=PlotDetail)
    def read_plot(plot_id: UUID):
        plot = followup.plot_detail(str(plot_id))
        if plot is None:
            raise HTTPException(404, "Parcelle introuvable.")
        return plot

    def get_analysis(analysis_id: UUID) -> AnalysisDetail:
        detail = followup.analysis(str(analysis_id))
        if detail is None:
            raise HTTPException(404, "Analyse introuvable.")
        return detail

    @app.get("/api/v1/diagnoses/{analysis_id}", response_model=AnalysisDetail)
    def analysis(analysis_id: UUID):
        return get_analysis(analysis_id)

    @app.post("/api/v1/diagnoses/{analysis_id}/review", response_model=AnalysisDetail)
    def review_analysis(analysis_id: UUID, review: ReviewUpdate):
        detail = followup.update_review(str(analysis_id), review)
        if detail is None:
            raise HTTPException(404, "Analyse introuvable.")
        return detail

    @app.get("/api/v1/diagnoses/{analysis_id}/photo")
    def photo(analysis_id: UUID):
        preview = followup.media(str(analysis_id))
        if preview is None:
            raise HTTPException(404, "Photo indisponible pour cette analyse.")
        return Response(preview, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/api/v1/diagnoses/{analysis_id}/explanation")
    def explanation(analysis_id: UUID):
        result = get_analysis(analysis_id).diagnosis
        crop = followup.media(str(analysis_id), crop=True)
        if crop is None:
            raise HTTPException(404, "Photo indisponible pour cette analyse.")
        if not isinstance(classifier, OnnxClassifier) or classifier.status != result.model:
            raise HTTPException(409, "Activez la version entraînée qui a produit cette analyse.")
        return Response(
            classifier.explain(crop, result.class_id), media_type="image/png",
            headers={"Cache-Control": "private, max-age=3600"},
        )

    @app.get("/api/v1/diagnoses/{analysis_id}/report")
    def report(analysis_id: UUID):
        detail = get_analysis(analysis_id)
        pdf = analysis_report(detail, followup.media(str(analysis_id)))
        return Response(pdf, media_type="application/pdf", headers={
            "Content-Disposition": f'attachment; filename="agripredict-{str(analysis_id)[:8]}.pdf"'
        })

    @app.get("/api/v1/cameras", response_model=list[CameraStatus])
    def cameras():
        return surveillance.camera_statuses()

    @app.post("/api/v1/cameras/{camera_id}/frames", response_model=CameraCapture)
    def camera_frame(
        camera_id: Annotated[str, Path(pattern=r"^[a-zA-Z0-9_-]{1,64}$")],
        image: Annotated[UploadFile, File()],
        captured_at: Annotated[datetime, Form()],
        plot: Annotated[str | None, Form(max_length=100)] = None,
    ):
        if captured_at.utcoffset() is None:
            raise HTTPException(422, "La capture doit avoir un fuseau horaire.")
        captured_at = captured_at.astimezone(UTC)
        now = datetime.now(UTC)
        if not now - timedelta(minutes=10) <= captured_at <= now + timedelta(seconds=30):
            raise HTTPException(422, "L’horodatage de la capture est trop éloigné de celui du serveur.")
        diagnosis, _photo = classify_upload(image, plot)
        return surveillance.record(camera_id, captured_at, diagnosis)

    @app.get("/api/v1/alerts", response_model=list[CameraAlert])
    def alerts(limit: Annotated[int, Query(ge=1, le=100)] = 50):
        return surveillance.recent_alerts(limit)

    @app.post("/api/v1/alerts/{alert_id}/read", response_model=CameraAlert)
    def read_alert(alert_id: UUID):
        alert = surveillance.mark_read(str(alert_id))
        if alert is None:
            raise HTTPException(404, "Cette alerte est introuvable.")
        return alert

    return app

