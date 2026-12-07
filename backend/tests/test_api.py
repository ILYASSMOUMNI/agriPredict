import json
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from io import BytesIO

import onnx
import pytest
from fastapi.testclient import TestClient
from onnx import TensorProto, helper
from PIL import Image

from agripredict.api import create_app
from agripredict.classifier import MAX_BYTES
from agripredict.contract import CLASSES, IMAGE_SIZE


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


def test_onnx_result_includes_version_and_uncertainty(tmp_path, photo):
    directory = tmp_path / "model"
    directory.mkdir()
    model = directory / "model.onnx"
    graph = helper.make_graph(
        [
            helper.make_node(
                "Constant",
                inputs=[],
                outputs=["logits"],
                value=helper.make_tensor("values", TensorProto.FLOAT, [1, 4], [0.0, 0.1, 0.0, 0.0]),
            )
        ],
        "fixture",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, IMAGE_SIZE, IMAGE_SIZE])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 4])],
    )
    onnx.save(helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)]), model)
    (directory / "manifest.json").write_text(
        json.dumps({
            "schema_version": 1,
            "name": "ONNX test",
            "version": "test-01",
            "class_ids": list(CLASSES),
            "confidence_threshold": 0.65,
            "onnx_sha256": sha256(model.read_bytes()).hexdigest(),
        }),
        encoding="utf-8",
    )
    operations = tmp_path / "operations"
    operations.mkdir()
    (operations / "reference.json").write_text(json.dumps({
        "source": "fixture", "revision": "fixture", "brightness": [0.55] * 24,
    }), encoding="utf-8")
    app = create_app(database_url=f"sqlite:///{tmp_path / 'history.db'}", model_directory=directory)
    with TestClient(app) as client:
        response = client.post("/api/v1/diagnoses", files={"image": photo})
        assert response.status_code == 201
        row = response.json()
        assert row["model"] == {"mode": "trained", "name": "ONNX test", "version": "test-01"}
        assert row["class_id"] == "early_blight"
        assert row["uncertain"] is True
        assert 0.25 < row["confidence"] < 0.65
        timestamp = datetime.now(UTC).isoformat()
        for _ in range(2):
            capture = client.post(
                "/api/v1/cameras/test-camera/frames", files={"image": photo},
                data={"captured_at": timestamp},
            )
            assert capture.status_code == 200
        drift = client.get("/api/v1/operations").json()["drift"]
        assert drift["sample_count"] == 2
        assert drift["status"] == "pending"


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
