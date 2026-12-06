from dataclasses import dataclass
from hashlib import file_digest
from io import BytesIO
from pathlib import Path
from typing import Protocol

from PIL import Image, ImageOps, UnidentifiedImageError

from .contract import CLASSES, IMAGE_SIZE, MEAN, STD, model_crop
from .schemas import ModelManifest, ModelStatus

MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 16_000_000


def decode_image(data: bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as image:
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("Image trop grande (16 mégapixels maximum).")
            if min(image.size) < 32:
                raise ValueError("L’image doit mesurer au moins 32 pixels de chaque côté.")
            if max(image.size) > 12 * min(image.size):
                raise ValueError("Le format de l’image est trop allongé.")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError("Image illisible. Utilisez un fichier JPEG, PNG ou WebP.") from error


@dataclass(frozen=True)
class Prediction:
    class_id: str
    confidence: float | None = None
    uncertain: bool = False


class Classifier(Protocol):
    status: ModelStatus

    def predict(self, image: Image.Image) -> Prediction: ...


class DemoClassifier:
    status = ModelStatus(mode="demo", name="Simulation", version="demo-v1")

    def predict(self, image: Image.Image) -> Prediction:
        return Prediction("early_blight")


class OnnxClassifier:
    def __init__(self, directory: Path):
        import numpy as np
        import onnxruntime as ort

        self.manifest = ModelManifest.model_validate_json(
            (directory / "manifest.json").read_text(encoding="utf-8")
        )
        if sorted(self.manifest.class_ids) != sorted(CLASSES):
            raise ValueError("Les classes de l’artefact sont incompatibles.")
        model = directory / "model.onnx"
        with model.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != self.manifest.onnx_sha256:
                raise ValueError("L’empreinte du modèle ONNX ne correspond pas au manifeste.")
        self.session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        if len(inputs) != 1 or inputs[0].shape[1:] != [3, IMAGE_SIZE, IMAGE_SIZE]:
            raise ValueError("Dimensions d’entrée ONNX incompatibles.")
        self.input_name = inputs[0].name
        self.np = np
        self.mean = np.array(MEAN, dtype=np.float32)
        self.std = np.array(STD, dtype=np.float32)
        self.status = ModelStatus(mode="trained", name=self.manifest.name, version=self.manifest.version)

    def predict(self, image: Image.Image) -> Prediction:
        np = self.np
        pixels = np.asarray(model_crop(image), dtype=np.float32) / 255.0
        batch = ((pixels - self.mean) / self.std).transpose(2, 0, 1)[None, ...]
        (logits,) = self.session.run(None, {self.input_name: np.ascontiguousarray(batch)})
        if logits.shape != (1, len(CLASSES)) or not np.isfinite(logits).all():
            raise RuntimeError("Sortie invalide du modèle.")
        scores = np.exp(logits[0] - logits.max())
        scores /= scores.sum()
        index = int(scores.argmax())
        confidence = float(scores[index])
        return Prediction(
            self.manifest.class_ids[index],
            confidence,
            confidence < self.manifest.confidence_threshold,
        )

