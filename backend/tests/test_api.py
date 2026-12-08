import json
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from io import BytesIO

import onnx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from onnx import TensorProto, helper
from PIL import Image

from agripredict.api import create_app
from agripredict.classifier import MAX_BYTES
from agripredict.contract import CLASSES, IMAGE_SIZE
from agripredict.image_guard import ImageGuard


@pytest.fixture
def photo():
    stream = BytesIO()
    Image.new("RGB", (128, 128), "green").save(stream, "PNG")
    return ("feuille.png", stream.getvalue(), "image/png")


def test_demo_is_marked_and_persists_after_restart(tmp_path, photo):
    options = {"database_url": f"sqlite:///{tmp_path / 'history.db'}", "mode": "demo"}
    with TestClient(create_app(**options)) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/api/v1/model").json()["mode"] == "demo"
        response = client.post(
            "/api/v1/diagnoses", files={"image": photo}, data={"plot": " Serre 2 "}
        )
        assert response.status_code == 201
        diagnosis = response.json()
        assert diagnosis["plot"] == "Serre 2"
        assert diagnosis["model"]["mode"] == "demo"
        assert diagnosis["confidence"] is None
    with TestClient(create_app(**options)) as client:
        assert client.get("/api/v1/diagnoses").json() == [diagnosis]


def test_rejected_uploads_are_not_saved(tmp_path):
    with TestClient(create_app(database_url=f"sqlite:///{tmp_path / 'history.db'}", mode="demo")) as client:
        for content, status in [(b"not a photo", 422), (b"x" * (MAX_BYTES + 1), 413)]:
            result = client.post("/api/v1/diagnoses", files={"image": ("x.png", content, "image/png")})
            assert result.status_code == status
        assert client.get("/api/v1/diagnoses").json() == []


def test_trained_mode_reports_missing_artifact(tmp_path, photo):
    app = create_app(
        database_url=f"sqlite:///{tmp_path / 'history.db'}",
        model_directory=tmp_path / "missing",
        mode="trained",
    )
    with TestClient(app) as client:
        assert client.get("/api/v1/model").json()["mode"] == "unavailable"
        assert client.post("/api/v1/diagnoses", files={"image": photo}).status_code == 503
        assert client.get("/api/v1/diagnoses").json() == []


def guarded_model(tmp_path, logits):
    directory = tmp_path / "model"
    directory.mkdir()
    model = directory / "model.onnx"
    graph = helper.make_graph(
        [
            helper.make_node("GlobalAveragePool", ["image"], ["pooled"]),
            helper.make_node("Flatten", ["pooled"], ["features"]),
            helper.make_node("Gemm", ["features", "weights", "bias"], ["logits"]),
        ],
        "fixture",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, IMAGE_SIZE, IMAGE_SIZE])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 4])],
        initializer=[
            helper.make_tensor("weights", TensorProto.FLOAT, [3, 4], [0.0] * 12),
            helper.make_tensor("bias", TensorProto.FLOAT, [4], logits),
        ],
    )
    onnx.save(helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)]), model)
    fingerprint = sha256(model.read_bytes()).hexdigest()
    (directory / "manifest.json").write_text(
        json.dumps({
            "schema_version": 1,
            "name": "ONNX test",
            "version": "test-01",
            "class_ids": list(CLASSES),
            "confidence_threshold": 0.65,
            "onnx_sha256": fingerprint,
        }),
        encoding="utf-8",
    )
    guard = ImageGuard.from_references(
        onnx_sha256=fingerprint, weights=[-1, 1, -1], intercept=0, threshold=0.5, min_similarity=0.6,
        tomato=np.array([[-0.73, 0.14, -0.67]]), other=np.array([[0.58, 0.57, 0.58]]),
    )
    (directory / "input-guard.json").write_text(guard.model_dump_json(), encoding="utf-8")
    return directory


def test_low_confidence_abstains_and_camera_deduplicates(tmp_path, photo):
    directory = guarded_model(tmp_path, [0.0, 0.1, 0.0, 0.0])
    operations = tmp_path / "operations"
    operations.mkdir()
    (operations / "reference.json").write_text(json.dumps({
        "source": "fixture", "revision": "fixture", "brightness": [0.55] * 24,
    }), encoding="utf-8")
    app = create_app(database_url=f"sqlite:///{tmp_path / 'history.db'}", model_directory=directory)
    with TestClient(app) as client:
        response = client.post("/api/v1/diagnoses", files={"image": photo})
        assert response.status_code == 422
        assert "non concluante" in response.json()["detail"]
        assert client.get("/api/v1/diagnoses").json() == []
        timestamp = datetime.now(UTC).isoformat()
        for _ in range(2):
            capture = client.post(
                "/api/v1/cameras/test-camera/frames", files={"image": photo},
                data={"captured_at": timestamp},
            )
            assert capture.status_code == 200
            assert capture.json()["camera"]["uncertain"] is True
            assert capture.json()["alert"] is None
        drift = client.get("/api/v1/operations").json()["drift"]
        assert drift["sample_count"] == 1
        assert drift["status"] == "pending"


def test_out_of_scope_upload_and_urgent_trained_alert(tmp_path, photo):
    directory = guarded_model(tmp_path, [0.0, 0.0, 8.0, 0.0])
    app = create_app(database_url=f"sqlite:///{tmp_path / 'history.db'}", model_directory=directory)
    stream = BytesIO()
    Image.new("RGB", (128, 128), "white").save(stream, "PNG")
    document = ("document.png", stream.getvalue(), "image/png")
    with TestClient(app) as client:
        rejected = client.post("/api/v1/diagnoses", files={"image": document})
        assert rejected.status_code == 422
        assert "hors périmètre" in rejected.json()["detail"]
        assert client.get("/api/v1/diagnoses").json() == []
        assert client.get("/api/v1/alerts").json() == []

        accepted = client.post("/api/v1/diagnoses", files={"image": photo}, data={"plot": "Serre 2"})
        assert accepted.status_code == 201
        diagnosis = accepted.json()
        assert diagnosis["class_id"] == "late_blight"
        assert diagnosis["model"]["version"] == "test-01"
        [alert] = client.get("/api/v1/alerts").json()
        assert alert["source"] == "manual"
        assert alert["priority"] == "high"
        assert alert["diagnosis_id"] == diagnosis["id"]

        start = datetime.now(UTC) - timedelta(minutes=1)
        for seconds, image in enumerate([photo, photo, document, photo, photo, photo]):
            capture = client.post(
                "/api/v1/cameras/serre-2/frames", files={"image": image},
                data={"captured_at": (start + timedelta(seconds=seconds)).isoformat()},
            )
            assert capture.status_code == 200
            result = capture.json()
            if image is document:
                assert result["camera"]["label"] == "Photo hors périmètre"
            if seconds < 5:
                assert result["alert"] is None
            else:
                assert result["alert"]["source"] == "camera"
                assert result["alert"]["priority"] == "high"


def test_camera_alerts_after_three_observations_and_persist(tmp_path, photo):
    options = {"database_url": f"sqlite:///{tmp_path / 'camera.db'}", "mode": "demo"}
    now = datetime.now(UTC) - timedelta(seconds=10)

    def send(client, seconds):
        response = client.post(
            "/api/v1/cameras/serre-2/frames", files={"image": photo},
            data={"plot": "Serre 2", "captured_at": (now + timedelta(seconds=seconds)).isoformat()},
        )
        assert response.status_code == 200
        return response.json()

    with TestClient(create_app(**options)) as client:
        assert send(client, 0)["alert"] is None
        assert send(client, 0)["alert"] is None
        assert send(client, 1)["alert"] is None
        result = send(client, 2)
        alert = result["alert"]
        assert alert["model"]["mode"] == "demo"
        assert alert["read_at"] is None
        assert result["camera"]["id"] == "serre-2"
        assert client.get("/api/v1/diagnoses").json() == []
    with TestClient(create_app(**options)) as client:
        assert all(send(client, i)["alert"] is None for i in range(3, 8))
        assert client.get("/api/v1/cameras").json()[0]["plot"] == "Serre 2"
        assert client.get("/api/v1/alerts").json() == [alert]
        route = f"/api/v1/alerts/{alert['id']}/read"
        read = client.post(route).json()
        assert read["read_at"]
        assert client.post(route).json() == read
        assert client.get("/api/v1/alerts").json() == [read]


def test_plot_followup_retains_photo_and_generates_report(tmp_path, photo):
    options = {"database_url": f"sqlite:///{tmp_path / 'followup.db'}", "mode": "demo"}
    with TestClient(create_app(**options)) as client:
        created = client.post("/api/v1/plots", json={"name": "Serre A", "location": "Nord"})
        assert created.status_code == 201
        assert client.post("/api/v1/plots", json={"name": " serre A "}).status_code == 409
        plot = created.json()
        result = client.post("/api/v1/diagnoses", files={"image": photo}).json()
        link = f"/api/v1/diagnoses/{result['id']}"
        initial = client.get(link).json()
        assert initial["has_photo"] is True
        assert initial["review"]["status"] == "pending"
        reviewed = client.post(link + "/review", json={
            "plot": plot["name"], "status": "monitor", "note": "Revoir la feuille < demain & jeudi",
        })
        assert reviewed.status_code == 200
        assert client.get(link + "/explanation").status_code == 409
        assert client.get(link + "/photo").headers["content-type"] == "image/jpeg"
    with TestClient(create_app(**options)) as client:
        assert client.get(f"/api/v1/plots/{plot['id']}").json()["analyses"] == [reviewed.json()]
        report = client.get(link + "/report")
        assert report.status_code == 200
        assert report.headers["content-type"] == "application/pdf"
        assert report.content.startswith(b"%PDF")
