import json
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
    app = create_app(database_url=f"sqlite:///{tmp_path / 'history.db'}", model_directory=directory)
    with TestClient(app) as client:
        response = client.post("/api/v1/diagnoses", files={"image": photo})
        assert response.status_code == 201
        row = response.json()
        assert row["model"] == {"mode": "trained", "name": "ONNX test", "version": "test-01"}
        assert row["class_id"] == "early_blight"
        assert row["uncertain"] is True
        assert 0.25 < row["confidence"] < 0.65
