"""Émission asynchrone et optionnelle d'événements vers Node-RED.

Activée uniquement lorsque `AGRIPREDICT_NODERED_WEBHOOK_URL` est défini.
N'exécute jamais d'inférence et ne bloque jamais les réponses FastAPI.
"""

from datetime import UTC, datetime
import json
import logging
import os
from typing import Any
from urllib import error as urlerror
from urllib import request as urlrequest

from .drift import DriftSimulation
from .schemas import CameraAlert, Diagnosis

logger = logging.getLogger(__name__)


class WebhookNotifier:
    def __init__(
        self,
        base_url: str | None = None,
        secret: str | None = None,
        timeout: float = 3.0,
    ):
        raw_url = base_url if base_url is not None else os.getenv("AGRIPREDICT_NODERED_WEBHOOK_URL", "")
        self.base_url = raw_url.strip().rstrip("/") or None
        raw_secret = secret if secret is not None else os.getenv("AGRIPREDICT_WEBHOOK_SECRET", "")
        self.secret = raw_secret.strip() or None
        self.timeout = timeout

    def _send(self, route: str, event_type: str, details: dict[str, Any]) -> bool | None:
        if not self.base_url:
            return None
        url = f"{self.base_url}/{route.lstrip('/')}"
        headers = {"Content-Type": "application/json", "User-Agent": "AgriPredict-API"}
        if self.secret:
            headers["X-Webhook-Secret"] = self.secret
        payload = {
            "event_type": event_type,
            "timestamp": datetime.now(UTC).isoformat(),
            "details": details,
        }
        req = urlrequest.Request(
            url, data=json.dumps(payload, default=str).encode("utf-8"), headers=headers, method="POST"
        )
        try:
            with urlrequest.urlopen(req, timeout=self.timeout) as resp:
                return 200 <= resp.status < 300
        except (urlerror.URLError, TimeoutError, OSError) as exc:
            logger.warning("Webhook Node-RED non transmis (%s) : %s", url, exc)
            return False

    def notify_diagnosis(self, diagnosis: Diagnosis) -> None:
        data = diagnosis.model_dump(mode="json")
        self._send("agripredict/events/diagnosis", "diagnosis.created", data)
        if diagnosis.uncertain:
            self._send("agripredict/events/uncertain", "diagnosis.uncertain", data)

    def notify_camera_alert(self, alert: CameraAlert) -> None:
        self._send("agripredict/events/camera-alert", "camera.alert", alert.model_dump(mode="json"))

    def notify_drift_alert(self, simulation: DriftSimulation) -> None:
        self._send("agripredict/events/drift-alert", "drift.alert", simulation.model_dump(mode="json"))
