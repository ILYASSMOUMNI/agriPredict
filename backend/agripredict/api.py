import logging
import os
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path as FilePath
from typing import Annotated, Literal
from uuid import UUID, uuid4

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Path, Query, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from .benchmark import load_benchmarks
from .classifier import MAX_BYTES, Classifier, DemoClassifier, OnnxClassifier, decode_image
from .contract import CLASSES
from .drift import DriftSimulation, Monitor, measure_light
from .feedback import FeedbackLoop
from .followup import FollowUp, PlotExists
from .guidance import advice_for
from .image_guard import UnsupportedImage
from .llm_advisor import AgronomicAdvisor, _gemini_api_key
from .release import ReleaseCheck, deployment_directory, read_deployment
from .reports import analysis_report
from .schemas import (
    AgronomicAdvice, AnalysisDetail, CameraAlert, CameraCapture, CameraStatus, Diagnosis, Evaluation,
    FeedbackStats, FeedbackUpdate, ModelBenchmark, ModelStatus, PlanRequest, Plot, PlotDetail, PlotDraft,
    ReviewUpdate, WeatherRiskReport,
)
from .storage import History
from .surveillance import Surveillance
from .weather import fetch_weather_risk
from .webhooks import WebhookNotifier

logger = logging.getLogger(__name__)


def _load_dotenv_if_present() -> None:
    env_file = FilePath(".env")
    if not env_file.is_file():
        return
    try:
        for line in env_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, value = stripped.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ and value:
                os.environ[key] = value
    except OSError:
        pass


def create_app(
    *,
    database_url: str | None = None,
    model_directory: FilePath | None = None,
    mode: Literal["trained", "demo"] | None = None,
) -> FastAPI:
    _load_dotenv_if_present()
    history = History(database_url or os.getenv("AGRIPREDICT_DATABASE_URL", "sqlite:///data/agripredict.db"))
    configured_directory = os.getenv("AGRIPREDICT_MODEL_DIR")
    override = model_directory or (FilePath(configured_directory) if configured_directory else None)
    artifact_root = override.parent if override is not None else FilePath(os.getenv("AGRIPREDICT_ARTIFACT_ROOT", "artifacts"))
    path = override or artifact_root / "model"
    operations = artifact_root / "operations"
    monitor = Monitor(history, operations / "reference.json")
    surveillance = Surveillance(history, monitor)
    followup = FollowUp(history, monitor, surveillance)
    feedback_loop = FeedbackLoop(history)
    advisor = AgronomicAdvisor(history)
    webhooks = WebhookNotifier()
    configured_mode = mode or os.getenv("AGRIPREDICT_MODE", "trained")
    if configured_mode not in {"trained", "demo"}:
        raise ValueError("AGRIPREDICT_MODE doit valoir trained ou demo.")
    classifier: Classifier | None = None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        nonlocal classifier, path
        history.initialize()
        try:
            if configured_mode == "demo":
                classifier = DemoClassifier()
            else:
                try:
                    deployment = read_deployment(artifact_root) if override is None else None
                    path = deployment_directory(artifact_root, deployment) if deployment else (override or artifact_root / "model")
                    if path.exists():
                        loaded = OnnxClassifier(path, require_guard=True)
                        if deployment and loaded.status.version != deployment.model_version:
                            raise ValueError("Le modèle chargé diffère de la version déployée.")
                        classifier = loaded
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
        return load_benchmarks(artifact_root)

    @app.get("/api/v1/operations")
    def operations_status():
        try:
            deployment = read_deployment(artifact_root)
        except (OSError, ValueError):
            deployment = None
        try:
            release_check = ReleaseCheck.model_validate_json(
                (operations / "release-check.json").read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            release_check = None
        model = model_status()
        check_is_current = (
            release_check is not None and isinstance(classifier, OnnxClassifier)
            and release_check.model_version == model.version
            and release_check.onnx_sha256 == classifier.manifest.onnx_sha256
        )
        return {
            "serving": model,
            "deployment": deployment,
            "release_check": release_check if check_is_current else None,
            "drift": monitor.live(model.version if model.mode == "trained" else None),
            "simulations": monitor.recent_simulations(),
            "feedback": feedback_loop.stats(followup),
            "llm_configured": _gemini_api_key() is not None,
        }

    @app.get("/api/v1/operations/feedback", response_model=FeedbackStats)
    def operations_feedback():
        return feedback_loop.stats(followup)

    @app.get("/api/v1/operations/feedback/export")
    def export_feedback_dataset():
        archive = feedback_loop.export_retraining_zip(followup)
        return Response(
            archive,
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="agripredict-retraining-feedback.zip"'},
        )

    @app.get("/api/v1/guidance/{class_id}", response_model=AgronomicAdvice)
    def agronomic_guidance(class_id: str, uncertain: bool = False):
        if class_id not in CLASSES:
            raise HTTPException(404, "Classe inconnue.")
        return advice_for(class_id, uncertain=uncertain)

    @app.get("/api/v1/weather-risk", response_model=WeatherRiskReport)
    def weather_risk(city: Annotated[str, Query(min_length=1, max_length=120)]):
        try:
            return fetch_weather_risk(city)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        except ConnectionError as error:
            raise HTTPException(503, str(error)) from error

    @app.post("/api/v1/operations/drift/{scenario}", response_model=DriftSimulation, status_code=201)
    def simulate_drift(scenario: Literal["control", "dark"], background_tasks: BackgroundTasks):
        simulation = monitor.simulate(scenario)
        if simulation is None:
            raise HTTPException(409, "Préparez la référence avec dvc repro.")
        if simulation.reading.status == "alert":
            background_tasks.add_task(webhooks.notify_drift_alert, simulation)
        return simulation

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
        except UnsupportedImage:
            class_id, label, confidence, uncertain = "unsupported", "Photo hors périmètre", None, True
        except Exception as error:
            logger.exception("Échec de l’inférence.")
            raise HTTPException(503, "Le modèle n’a pas pu analyser la photo.") from error
        else:
            class_id = prediction.class_id
            label = CLASSES[class_id]
            confidence = prediction.confidence
            uncertain = prediction.uncertain
        filename = (image.filename or "photo").replace("\\", "/").split("/")[-1][:255]
        diagnosis = Diagnosis(
            id=str(uuid4()),
            created_at=datetime.now(UTC),
            filename=filename or "photo",
            plot=plot.strip() or None if plot else None,
            class_id=class_id,
            label=label,
            confidence=confidence,
            uncertain=uncertain,
            model=classifier.status,
        )
        return diagnosis, photo

    @app.post("/api/v1/diagnoses", response_model=Diagnosis, status_code=201)
    def diagnose(
        background_tasks: BackgroundTasks,
        image: Annotated[UploadFile, File()],
        plot: Annotated[str | None, Form(max_length=100)] = None,
    ):
        diagnosis, photo = classify_upload(image, plot)
        if diagnosis.uncertain:
            if diagnosis.class_id == "unsupported":
                detail = "Photo hors périmètre. Cadrez une seule feuille de tomate en gros plan."
            else:
                detail = "Analyse non concluante. Réessayez avec une photo nette d’une feuille de tomate, prise de près et bien éclairée."
            raise HTTPException(422, detail)
        followup.save_capture(diagnosis, photo)
        background_tasks.add_task(webhooks.notify_diagnosis, diagnosis)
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

    @app.get("/api/v1/plots/{plot_id}/weather-risk", response_model=WeatherRiskReport)
    def plot_weather_risk(plot_id: UUID, city: Annotated[str | None, Query(max_length=120)] = None):
        plot = followup.plot_detail(str(plot_id))
        if plot is None:
            raise HTTPException(404, "Parcelle introuvable.")
        target_city = (city or plot.plot.location or "").strip()
        if not target_city:
            raise HTTPException(422, "Renseignez une ville (emplacement de la parcelle ou paramètre city).")
        recent_diseases = sum(
            1
            for item in plot.analyses[:15]
            if item.diagnosis.class_id != "healthy" and not item.diagnosis.uncertain
        )
        try:
            return fetch_weather_risk(target_city, recent_diseases=recent_diseases)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        except ConnectionError as error:
            raise HTTPException(503, str(error)) from error

    def get_analysis(analysis_id: UUID) -> AnalysisDetail:
        detail = followup.analysis(str(analysis_id))
        if detail is None:
            raise HTTPException(404, "Analyse introuvable.")
        saved_advice = advisor.get_saved(str(analysis_id)) if not detail.diagnosis.uncertain else None
        return detail.model_copy(
            update={
                "guidance": saved_advice or advice_for(detail.diagnosis.class_id, uncertain=detail.diagnosis.uncertain),
                "feedback": feedback_loop.get(str(analysis_id)),
            }
        )

    @app.post("/api/v1/diagnoses/{analysis_id}/plan", response_model=AnalysisDetail)
    def generate_llm_plan(analysis_id: UUID, request: PlanRequest | None = None):
        detail = get_analysis(analysis_id)
        if detail.diagnosis.uncertain:
            return detail
        req = request or PlanRequest()
        saved = advisor.get_saved(str(analysis_id))
        if saved is not None and not req.farmer_context.strip():
            return detail
        try:
            advisor.generate_personalized(
                followup,
                detail,
                farmer_context=req.farmer_context,
                city=req.city,
            )
        except (RuntimeError, ConnectionError, ValueError) as exc:
            logger.info("Bascule sur le protocole de référence pour %s : %s", analysis_id, exc)
        return get_analysis(analysis_id)

    @app.post("/api/v1/diagnoses/{analysis_id}/feedback", response_model=AnalysisDetail)
    def submit_feedback(analysis_id: UUID, payload: FeedbackUpdate):
        try:
            saved = feedback_loop.submit(followup, str(analysis_id), payload)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        if saved is None:
            raise HTTPException(404, "Analyse introuvable.")
        return get_analysis(analysis_id)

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
        if result.uncertain:
            raise HTTPException(409, "L’explication nécessite un résultat concluant.")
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
        background_tasks: BackgroundTasks,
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
        diagnosis, photo = classify_upload(image, plot)
        brightness = measure_light(photo) if diagnosis.model.mode == "trained" and diagnosis.class_id != "unsupported" else None
        capture = surveillance.record(camera_id, captured_at, diagnosis, brightness)
        if capture.alert is not None:
            background_tasks.add_task(webhooks.notify_camera_alert, capture.alert)
        return capture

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

