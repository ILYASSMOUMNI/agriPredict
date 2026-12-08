from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
from pathlib import Path
import threading
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from fastapi.testclient import TestClient
from PIL import Image

from agripredict.api import create_app
from agripredict.schemas import CameraAlert, Diagnosis, ModelStatus
from agripredict.weather import compute_disease_risks
from agripredict.webhooks import WebhookNotifier

ROOT_DIR = Path(__file__).resolve().parents[2]


def test_webhook_notifier_sends_signed_events():
    received: list[tuple[str, str | None, dict]] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received.append((self.path, self.headers.get("X-Webhook-Secret"), body))
            self.send_response(202)
            self.end_headers()

        def log_message(self, format, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        notifier = WebhookNotifier(base_url=f"http://127.0.0.1:{port}", secret="s3cr3t")
        diagnosis = Diagnosis(
            id="d-1",
            created_at="2026-12-07T10:00:00Z",
            filename="leaf.jpg",
            plot="Serre 1",
            class_id="early_blight",
            label="Alternariose",
            confidence=0.42,
            uncertain=True,
            model=ModelStatus(mode="trained", name="ConvNeXt-Base", version="v1"),
        )
        notifier.notify_diagnosis(diagnosis)
        alert = CameraAlert(
            id="a-1",
            camera_id="cam-1",
            plot="Serre 1",
            created_at="2026-12-07T10:00:00Z",
            class_id="late_blight",
            label="Mildiou",
            confidence=0.91,
            model=ModelStatus(mode="trained", name="ConvNeXt-Base", version="v1"),
            read_at=None,
        )
        notifier.notify_camera_alert(alert)
    finally:
        server.shutdown()
        server.server_close()

    paths = [item[0] for item in received]
    assert "/agripredict/events/diagnosis" in paths
    assert "/agripredict/events/uncertain" in paths
    assert "/agripredict/events/camera-alert" in paths
    assert all(item[1] == "s3cr3t" for item in received)


def test_orange_and_nodered_workflows_are_valid():
    ows = ET.parse(ROOT_DIR / "orange" / "agripredict_exploration.ows").getroot()
    assert ows.tag == "scheme"
    assert len(ows.findall("./nodes/node")) >= 8

    flows = json.loads((ROOT_DIR / "automation" / "nodered" / "flows.json").read_text(encoding="utf-8"))
    urls = {node.get("url") for node in flows if node.get("type") == "http in"}
    assert "/agripredict/events/diagnosis" in urls
    assert "/agripredict/events/uncertain" in urls
    assert "/agripredict/events/camera-alert" in urls

    settings = (ROOT_DIR / "automation" / "nodered" / "settings.js").read_text(encoding="utf-8")
    assert "adminAuth" in settings


def test_guidance_human_in_the_loop_and_retraining_zip_export(tmp_path):
    stream = BytesIO()
    Image.new("RGB", (128, 128), "green").save(stream, "PNG")
    photo = ("feuille.png", stream.getvalue(), "image/png")

    app = create_app(database_url=f"sqlite:///{tmp_path / 'hitl.db'}", mode="demo")
    with TestClient(app) as client:
        # 1. Plan d'action agronomique
        guidance = client.get("/api/v1/guidance/late_blight").json()
        assert guidance["urgency"] == "high"
        assert len(guidance["immediate_actions"]) >= 2

        uncertain_guidance = client.get("/api/v1/guidance/late_blight?uncertain=true").json()
        assert uncertain_guidance["urgency_label"] == "Nouvelle photo requise"
        assert uncertain_guidance["class_id"] == "uncertain"
        assert uncertain_guidance["biological_treatments"] == []

        # 2. Analyse + fiche enrichie + PDF
        created = client.post("/api/v1/diagnoses", files={"image": photo}, data={"plot": "Serre 1"}).json()
        detail = client.get(f"/api/v1/diagnoses/{created['id']}").json()
        assert detail["guidance"]["class_id"] == "early_blight"
        assert detail["feedback"] is None

        # 3. Boucle Human-in-the-Loop : correction expert
        updated = client.post(
            f"/api/v1/diagnoses/{created['id']}/feedback",
            json={"is_correct": False, "true_class_id": "late_blight", "comment": "Duvet blanc visible"},
        )
        assert updated.status_code == 200
        fb = updated.json()["feedback"]
        assert fb["is_correct"] is False
        assert fb["true_class_id"] == "late_blight"

        stats = client.get("/api/v1/operations/feedback").json()
        assert stats["total_reviewed"] == 1
        assert stats["corrected_count"] == 1
        assert stats["ready_for_retraining"] == 1
        assert stats["field_accuracy"] == 0.0

        # 4. Export ZIP de réentraînement avec CSV + photo rangée dans images/late_blight/
        archive_resp = client.get("/api/v1/operations/feedback/export")
        assert archive_resp.status_code == 200
        with ZipFile(BytesIO(archive_resp.content)) as zf:
            names = zf.namelist()
            assert "retraining_labels.csv" in names
            assert f"images/late_blight/{created['id']}.jpg" in names

        # 5. Rapport PDF généré avec le plan d'action + feedback
        pdf = client.get(f"/api/v1/diagnoses/{created['id']}/report")
        assert pdf.status_code == 200
        assert pdf.content.startswith(b"%PDF")


def test_weather_disease_risk_scoring():
    level_high, diseases_high, rec_high = compute_disease_risks(
        avg_temp_c=19.0, max_humidity_pct=92.0, rain_48h_mm=5.2, recent_diseases=1
    )
    assert level_high == "high"
    assert diseases_high[0].score >= 70
    assert "48 h" in rec_high

    level_low, diseases_low, _ = compute_disease_risks(
        avg_temp_c=34.0, max_humidity_pct=35.0, rain_48h_mm=0.0, recent_diseases=0
    )
    assert level_low == "low"
    assert all(d.score < 45 for d in diseases_low)


def test_gemini_personalized_plan_and_persistence(tmp_path, monkeypatch):
    from agripredict import llm_advisor

    stream = BytesIO()
    Image.new("RGB", (128, 128), "green").save(stream, "PNG")
    photo = ("feuille.png", stream.getvalue(), "image/png")

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("AGRIPREDICT_GEMINI_API_KEY", raising=False)

    app = create_app(database_url=f"sqlite:///{tmp_path / 'llm.db'}", mode="demo")
    with TestClient(app) as client:
        created = client.post("/api/v1/diagnoses", files={"image": photo}, data={"plot": "Serre Bio"}).json()
        # Sans clé API : bascule silencieuse sur le protocole de référence (HTTP 200)
        fallback = client.post(f"/api/v1/diagnoses/{created['id']}/plan", json={"farmer_context": "Culture bio"})
        assert fallback.status_code == 200
        assert fallback.json()["guidance"]["source"] == "reference"

        # Avec clé API et réponse Gemini structurée
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")
        monkeypatch.setattr(
            llm_advisor,
            "call_gemini_json",
            lambda prompt, *, api_key, model, timeout=25.0: {
                "urgency": "medium",
                "urgency_label": "Modérée · Culture bio",
                "summary": "Plan personnalisé Gemini pour la Serre Bio (récolte proche).",
                "symptoms_to_confirm": ["Taches brunes concentriques"],
                "immediate_actions": ["Retirer les feuilles basses", "Aérer la serre dès 8h"],
                "biological_treatments": ["Bicarbonate de potassium compatible bio"],
                "prevention": ["Arrosage goutte-à-goutte uniquement le matin"],
            },
        )
        generated = client.post(
            f"/api/v1/diagnoses/{created['id']}/plan",
            json={"farmer_context": "Culture bio, récolte dans 5 jours"},
        )
        assert generated.status_code == 200
        guidance = generated.json()["guidance"]
        assert guidance["source"] == "llm"
        assert guidance["llm_model"] == "gemini-2.5-flash"
        assert "Contexte terrain agriculteur" in guidance["context_used"]

        # Vérifie la persistance lors d'une relecture ultérieure
        reloaded = client.get(f"/api/v1/diagnoses/{created['id']}").json()
        assert reloaded["guidance"]["source"] == "llm"
        assert "Serre Bio" in reloaded["guidance"]["summary"]
