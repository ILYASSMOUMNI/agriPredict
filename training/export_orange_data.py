"""Exporte les 28 vraies photos PlantVillage (DVC) + prédictions ConvNeXt pour Orange Data Mining.

Produit `orange/data/plantvillage_tomato_orange.csv` au format natif Orange 3 (3 lignes d'en-tête),
permettant d'explorer la distribution des 4 classes, les caractéristiques visuelles, la projection
PCA et la comparaison de classifieurs dans `orange/agripredict_exploration.ows`.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from agripredict.classifier import OnnxClassifier, decode_image
from agripredict.contract import CLASSES, model_crop


def export_for_orange(
    fixtures_dir: Path,
    manifest_path: Path,
    output_csv: Path,
    model_dir: Path | None = None,
) -> Path:
    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    classifier = OnnxClassifier(model_dir) if model_dir and (model_dir / "manifest.json").exists() else None

    header = [
        "image",
        "role",
        "class_id",
        "label",
        "mean_r",
        "mean_g",
        "mean_b",
        "std_r",
        "std_g",
        "std_b",
        "green_ratio",
        "red_green_diff",
        "brown_ratio",
        "brightness",
        "texture_grad",
    ]
    types = [
        "string",
        "discrete",
        "discrete",
        "string",
        "continuous",
        "continuous",
        "continuous",
        "continuous",
        "continuous",
        "continuous",
        "continuous",
        "continuous",
        "continuous",
        "continuous",
        "continuous",
    ]
    flags = ["meta", "meta", "class", "meta", "", "", "", "", "", "", "", "", "", "", ""]

    if classifier is not None:
        header.extend(["convnext_predicted", "convnext_confidence", "convnext_correct"])
        types.extend(["discrete", "continuous", "discrete"])
        flags.extend(["meta", "meta", "meta"])

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerow(types)
        writer.writerow(flags)

        for item in meta["images"]:
            img_path = fixtures_dir / item["name"]
            raw_bytes = img_path.read_bytes()
            photo = decode_image(raw_bytes)
            crop = model_crop(ImageOps.exif_transpose(photo).convert("RGB"))
            rgb = np.asarray(crop, dtype=np.float32) / 255.0
            means = rgb.mean(axis=(0, 1))
            stds = rgb.std(axis=(0, 1))
            r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
            green_ratio = float((g / (r + g + b + 1e-6)).mean())
            red_green_diff = float((r - g).mean())
            brown_ratio = float(((r > 0.30) & (r > g) & (b < 0.35)).mean())
            gray = 0.299 * r + 0.587 * g + 0.114 * b
            brightness = float(gray.mean())
            grad = float(0.5 * (np.abs(np.diff(gray, axis=1)).mean() + np.abs(np.diff(gray, axis=0)).mean()))

            row = [
                item["name"],
                item["role"],
                item["class_id"],
                CLASSES[item["class_id"]],
                f"{means[0]:.4f}",
                f"{means[1]:.4f}",
                f"{means[2]:.4f}",
                f"{stds[0]:.4f}",
                f"{stds[1]:.4f}",
                f"{stds[2]:.4f}",
                f"{green_ratio:.4f}",
                f"{red_green_diff:.4f}",
                f"{brown_ratio:.4f}",
                f"{brightness:.4f}",
                f"{grad:.4f}",
            ]
            if classifier is not None:
                pred = classifier.predict(photo)
                row.extend(
                    [
                        pred.class_id,
                        f"{pred.confidence:.4f}" if pred.confidence is not None else "",
                        "yes" if pred.class_id == item["class_id"] else "no",
                    ]
                )
            writer.writerow(row)

    return output_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Exporter les données PlantVillage pour Orange Data Mining.")
    parser.add_argument("--fixtures", type=Path, default=Path("artifacts/operations/fixtures"))
    parser.add_argument("--manifest", type=Path, default=Path("training/release-fixtures.json"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/model"))
    parser.add_argument("--output", type=Path, default=Path("orange/data/plantvillage_tomato_orange.csv"))
    args = parser.parse_args()
    out = export_for_orange(args.fixtures, args.manifest, args.output, model_dir=args.model)
    print(f"Export Orange généré sur les vraies photos PlantVillage : {out}")


if __name__ == "__main__":
    main()
