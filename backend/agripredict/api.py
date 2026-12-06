import logging
import os
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .classifier import MAX_BYTES, Classifier, DemoClassifier, OnnxClassifier, decode_image
from .contract import CLASSES
from .schemas import Diagnosis, ModelStatus
from .storage import History

logger = logging.getLogger(__name__)


def create_app(
    *,
    database_url: str | None = None,
    model_directory: Path | None = None,
    mode: Literal["trained", "demo"] | None = None,
) -> FastAPI:
    history = History(database_url or os.getenv("AGRIPREDICT_DATABASE_URL", "sqlite:///data/agripredict.db"))
    path = model_directory or Path(os.getenv("AGRIPREDICT_MODEL_DIR", "artifacts/model"))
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

    @app.get("/api/v1/diagnoses", response_model=list[Diagnosis])
    def recent(limit: Annotated[int, Query(ge=1, le=100)] = 30):
        return history.recent(limit)

    @app.post("/api/v1/diagnoses", response_model=Diagnosis, status_code=201)
    def diagnose(
        image: Annotated[UploadFile, File()],
        plot: Annotated[str | None, Form(max_length=100)] = None,
    ):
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
        history.add(diagnosis)
        return diagnosis

    return app

