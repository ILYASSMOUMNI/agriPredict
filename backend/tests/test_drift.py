import json

from fastapi.testclient import TestClient

from agripredict.api import create_app
from agripredict.drift import compare


def test_drift_distance_controls_minimum_and_disjoint_samples():
    reference = [0.55] * 12
    assert compare(reference, reference[:11]).status == "pending"
    control = compare(reference, reference)
    assert control.status == "normal"
    assert control.distance == 0
    shifted = compare(reference, [0.8] * 12)
    assert shifted.status == "alert"
    assert shifted.distance == 1


def test_demo_events_persist_outside_live_window(tmp_path):
    operations = tmp_path / "operations"
    operations.mkdir()
    (operations / "reference.json").write_text(json.dumps({
        "source": "fixture", "revision": "fixture", "brightness": [0.55] * 24,
    }), encoding="utf-8")
    arguments = {
        "database_url": f"sqlite:///{tmp_path / 'drift.db'}",
        "model_directory": tmp_path / "model",
        "mode": "demo",
    }
    with TestClient(create_app(**arguments)) as client:
        control = client.post("/api/v1/operations/drift/control")
        changed = client.post("/api/v1/operations/drift/dark")
        assert control.status_code == changed.status_code == 201
        assert control.json()["reading"]["status"] == "normal"
        assert changed.json()["reading"]["status"] == "alert"
    with TestClient(create_app(**arguments)) as client:
        status = client.get("/api/v1/operations").json()
        assert status["drift"]["sample_count"] == 0
        assert status["drift"]["status"] == "pending"
        assert [item["scenario"] for item in status["simulations"]] == ["dark", "control"]
