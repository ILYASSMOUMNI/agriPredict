import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from urllib.request import urlopen

from pydantic import BaseModel, Field

from .classifier import MAX_BYTES, OnnxClassifier, decode_image
from .contract import CLASSES
from .drift import measure_light
from .image_guard import UnsupportedImage

FIXTURE_MANIFEST = Path("training/release-fixtures.json")
FIXTURE_DIR = Path("artifacts/operations/fixtures")


class Deployment(BaseModel):
    registry_version: str
    model_version: str
    directory: str


class ExampleResult(BaseModel):
    image: str
    expected: str
    predicted: str
    confidence: float | None
    uncertain: bool


class ReleaseCheck(BaseModel):
    model_name: str
    model_version: str
    onnx_sha256: str
    passed: bool
    examples: list[ExampleResult] = Field(min_length=1)


def atomic_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(data, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_deployment(artifact_root: Path) -> Deployment | None:
    pointer = artifact_root / "deployment.json"
    if not pointer.exists():
        return None
    target = Deployment.model_validate_json(pointer.read_text(encoding="utf-8"))
    deployment_directory(artifact_root, target)
    return target


def deployment_directory(artifact_root: Path, deployment: Deployment) -> Path:
    root = artifact_root.resolve()
    directory = (root / deployment.directory).resolve()
    registry = (root / "registry").resolve()
    if not directory.is_relative_to(registry) or directory == registry:
        raise ValueError("Chemin de déploiement invalide.")
    return directory


def fixture_metadata():
    result = json.loads(FIXTURE_MANIFEST.read_text(encoding="utf-8"))
    if not re.fullmatch(r"[a-f0-9]{40}", result["revision"]):
        raise ValueError("La révision des images doit être un commit Git.")
    for item in result["images"]:
        if (
            not re.fullmatch(r"[a-z0-9_-]+\.jpg", item["name"])
            or not item["path"].startswith("raw/color/Tomato___")
            or ".." in item["path"].split("/")
            or item["class_id"] not in CLASSES
        ):
            raise ValueError("Entrée d’image de démonstration invalide.")
    return result


def fixture_bytes(directory: Path, item: dict) -> bytes:
    data = (directory / item["name"]).read_bytes()
    if sha256(data).hexdigest() != item["sha256"]:
        raise ValueError(f"L’empreinte de {item['name']} ne correspond pas.")
    return data


def prepare_fixtures(directory: Path):
    manifest = fixture_metadata()
    base = "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/"

    def download(item):
        url = base + manifest["revision"] + "/" + quote(item["path"], safe="/")
        with urlopen(url, timeout=20) as response:
            data = response.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES or sha256(data).hexdigest() != item["sha256"]:
            raise ValueError(f"Téléchargement invalide pour {item['name']}.")
        return item["name"], data

    with ThreadPoolExecutor(max_workers=8) as executor:
        files = list(executor.map(download, manifest["images"]))
    directory.mkdir(parents=True, exist_ok=True)
    for name, data in files:
        (directory / name).write_bytes(data)
    print(f"{len(files)} photos PlantVillage vérifiées.")


def check_model(model_directory: Path, fixtures: Path, *, require_guard: bool = False) -> ReleaseCheck:
    classifier = OnnxClassifier(model_directory, require_guard=require_guard)
    examples = []
    for item in fixture_metadata()["images"]:
        if item["role"] != "smoke":
            continue
        image = decode_image(fixture_bytes(fixtures, item))
        try:
            prediction = classifier.predict(image)
        except UnsupportedImage:
            examples.append(ExampleResult(
                image=item["name"], expected=item["class_id"], predicted="unsupported",
                confidence=None, uncertain=True,
            ))
            continue
        examples.append(ExampleResult(
            image=item["name"], expected=item["class_id"], predicted=prediction.class_id,
            confidence=round(prediction.confidence, 6) if prediction.confidence is not None else None,
            uncertain=prediction.uncertain,
        ))
    if {example.expected for example in examples} != set(CLASSES) or len(examples) != len(CLASSES):
        raise ValueError("Le contrôle doit couvrir exactement une photo par classe.")
    return ReleaseCheck(
        model_name=classifier.manifest.name,
        model_version=classifier.manifest.version,
        onnx_sha256=classifier.manifest.onnx_sha256,
        passed=all(item.predicted == item.expected and not item.uncertain for item in examples),
        examples=examples,
    )


def main():
    parser = argparse.ArgumentParser(description="Préparer et contrôler une version AgriPredict.")
    parser.add_argument("stage", choices=("prepare", "check", "reference"))
    parser.add_argument("--fixtures", type=Path, default=FIXTURE_DIR)
    parser.add_argument("--model", type=Path, default=Path("artifacts/model"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare_fixtures(args.fixtures)
        return
    if args.stage == "check":
        result = check_model(args.model, args.fixtures)
        atomic_json(args.output or Path("artifacts/operations/release-check.json"), result.model_dump())
        correct = sum(item.predicted == item.expected and not item.uncertain for item in result.examples)
        print(f"{result.model_name} · {correct}/{len(result.examples)} contrôles réussis.")
        if not result.passed:
            raise SystemExit(1)
        return
    manifest = fixture_metadata()
    reference = [
        measure_light(decode_image(fixture_bytes(args.fixtures, item)))
        for item in manifest["images"] if item["role"] == "reference"
    ]
    if len(reference) < 12:
        raise ValueError("La référence de démonstration doit contenir au moins 12 photos.")
    atomic_json(args.output or Path("artifacts/operations/reference.json"), {
        "source": manifest["repository"], "revision": manifest["revision"], "brightness": reference,
    })
    print(f"Référence de luminosité calculée sur {len(reference)} photos.")


if __name__ == "__main__":
    main()
