from datetime import UTC, datetime, timedelta

from agripredict.schemas import Diagnosis, ModelStatus
from agripredict.surveillance import CameraState


def test_healthy_uncertain_old_or_changed_model_observations_break_streak():
    state = CameraState()
    start = datetime.now(UTC)
    model = ModelStatus(mode="trained", name="Classifier", version="v1")
    result = Diagnosis(
        id="photo", created_at=start, filename="photo.jpg", plot="Serre 2", class_id="early_blight",
        label="Alternariose", confidence=.94, model=model,
    )

    def capture(seconds, diagnosis=result):
        return state.record("serre-2", start + timedelta(seconds=seconds), diagnosis)

    for seconds in (0, 1):
        assert capture(seconds).alert is None
    assert capture(2, result.model_copy(update={"class_id": "healthy"})).alert is None
    assert capture(3).alert is None
    assert capture(4, result.model_copy(update={"uncertain": True})).alert is None
    for seconds in (5, 6):
        assert capture(seconds).alert is None
    assert capture(400).alert is None
    assert capture(399).camera.last_capture == start + timedelta(seconds=400)
    updated_model = result.model_copy(update={"model": model.model_copy(update={"version": "v2"})})
    assert capture(401, updated_model).alert is None
    assert capture(402, updated_model).alert is None
    assert capture(403, updated_model).alert.model.version == "v2"
