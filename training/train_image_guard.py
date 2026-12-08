"""Fit a tomato-leaf input filter using the current ConvNeXt embedding."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from agripredict.classifier import OnnxClassifier, decode_image
from agripredict.image_guard import ImageGuard


def collect(classifier, directory: Path):
    records = []
    for label, name in enumerate(("other", "tomato")):
        for path in sorted((directory / name).glob("*")):
            image = decode_image(path.read_bytes())
            records.append((label, path, classifier.embedding(image)))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("artifacts/model"))
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--min-similarity", type=float, default=0.60)
    parser.add_argument("--other-reference-glob", default="*", help="Filename pattern for negative similarity references")
    args = parser.parse_args()

    classifier = OnnxClassifier(args.model, expose_embedding=True)
    fit = collect(classifier, args.images / "fit")
    features = np.stack([item[2] for item in fit])
    labels = np.array([item[0] for item in fit])
    model = LogisticRegression(C=12, class_weight="balanced", max_iter=1000)
    model.fit(features, labels)
    other_references = np.array([label == 0 and path.match(args.other_reference_glob) for label, path, _ in fit])
    if not other_references.any():
        parser.error("No negative reference images match --other-reference-glob.")
    guard = ImageGuard.from_references(
        onnx_sha256=classifier.manifest.onnx_sha256,
        weights=model.coef_[0].round(8).tolist(),
        intercept=float(model.intercept_[0]),
        threshold=args.threshold,
        min_similarity=args.min_similarity,
        tomato=features[labels == 1],
        other=features[other_references],
    )
    references = guard.reference_matrix()
    print(f"Fit: {len(fit)} images", flush=True)

    for split in ("verify", "check"):
        examples = collect(classifier, args.images / split)
        if not examples:
            continue
        for label, name in enumerate(("other", "tomato")):
            rows = [(path, guard.accepts(vector, references)) for actual, path, vector in examples if actual == label]
            if not rows:
                continue
            correct = sum(accepted == bool(label) for _, accepted in rows)
            print(f"{split}/{name}: {correct}/{len(rows)}")
            for path, accepted in rows:
                if accepted != bool(label) or split == "check":
                    print(f"  {path.name}: accepted={accepted}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(guard.model_dump(), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
