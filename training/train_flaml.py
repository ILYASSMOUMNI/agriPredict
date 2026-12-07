"""Expérimentation AutoML FLAML complémentaire pour AgriPredict.

Ne remplace ni ConvNeXt-Base ni DINOv3 ViT-L/16 : permet de comparer une approche
AutoML tabulaire (FLAML) dans la même expérience MLflow (`AgriPredict · Comparaison Colab`).

Deux modes d'exécution :
1. Mode complet (`--data data/plantvillage`) : extraction d'embeddings PyTorch (ConvNeXt ou
   DINOv3 gelé), sélection FLAML sur train/validation uniquement (jamais sur test), puis
   évaluation finale sur test.
2. Mode démonstration locale (`--fixtures artifacts/operations/fixtures`) : utilise les
   28 vraies photos PlantVillage épinglées par DVC (`training/release-fixtures.json`) :
   - 24 photos (`role=reference`, 6/classe) pour l'entraînement + validation croisée FLAML,
   - 4 photos (`role=smoke`, 1/classe) strictement réservées au test final.
"""

import argparse
import csv
import json
import os
from pathlib import Path
import time
from typing import Any

import mlflow
import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from agripredict.contract import CLASSES, IMAGE_SIZE, MEAN, STD, model_crop
from agripredict.registry import EXPERIMENT

CLASS_IDS = list(CLASSES)


def extract_visual_descriptors(image_path: Path) -> np.ndarray:
    """Extrait un vecteur tabulaire de descripteurs visuels (couleur, HSV, grille 2x2, gradients)."""
    with Image.open(image_path) as raw:
        crop = model_crop(ImageOps.exif_transpose(raw).convert("RGB"))
    rgb = np.asarray(crop, dtype=np.float32) / 255.0
    hsv = np.asarray(crop.convert("HSV"), dtype=np.float32) / 255.0

    features: list[float] = []
    # Statistiques globales RGB & HSV
    for arr in (rgb, hsv):
        features.extend(arr.mean(axis=(0, 1)).tolist())
        features.extend(arr.std(axis=(0, 1)).tolist())
        features.extend(np.percentile(arr, [25, 50, 75], axis=(0, 1)).flatten().tolist())

    # Ratios chromatiques agronomiques (vert, brun/nécrose, luminosité)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    total = r + g + b + 1e-6
    green_ratio = float((g / total).mean())
    red_green_diff = float((r - g).mean())
    brown_mask = float(((r > 0.30) & (r > g) & (b < 0.35)).mean())
    brightness = float((0.299 * r + 0.587 * g + 0.114 * b).mean())
    # Texture / netteté par gradients simples
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    gx = np.abs(np.diff(gray, axis=1)).mean()
    gy = np.abs(np.diff(gray, axis=0)).mean()
    features.extend([green_ratio, red_green_diff, brown_mask, brightness, float(gx), float(gy)])

    # Descripteurs par quadrants 2x2 (moyenne RGB par zone)
    half = IMAGE_SIZE // 2
    for row_slice in (slice(0, half), slice(half, IMAGE_SIZE)):
        for col_slice in (slice(0, half), slice(half, IMAGE_SIZE)):
            patch = rgb[row_slice, col_slice]
            features.extend(patch.mean(axis=(0, 1)).tolist())
            features.extend(patch.std(axis=(0, 1)).tolist())

    return np.asarray(features, dtype=np.float32)


def extract_deep_embeddings(
    data_dir: Path, rows: list[dict[str, str]], backbone: str = "convnext", batch_size: int = 16
) -> np.ndarray:
    """Extrait les embeddings profonds via ConvNeXt-Base ou DINOv3 gelé (mode dataset complet)."""
    import torch
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    class _Ds(Dataset):
        def __init__(self):
            self.tf = transforms.Compose(
                [transforms.Lambda(model_crop), transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
            )

        def __len__(self):
            return len(rows)

        def __getitem__(self, idx):
            with Image.open(data_dir / rows[idx]["image"]) as img:
                return self.tf(ImageOps.exif_transpose(img).convert("RGB"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if backbone == "dinov3":
        from transformers import AutoModel

        encoder = AutoModel.from_pretrained("facebook/dinov3-vitl16-pretrain-lvd1689m").to(device).eval()
        fn = lambda x: encoder(pixel_values=x).last_hidden_state[:, 0].float()
    else:
        from torchvision.models import ConvNeXt_Base_Weights, convnext_base

        base = convnext_base(weights=ConvNeXt_Base_Weights.DEFAULT).to(device).eval()
        fn = lambda x: torch.flatten(base.avgpool(base.features(x)), 1).float()

    loader = DataLoader(_Ds(), batch_size=batch_size, shuffle=False)
    chunks = []
    with torch.inference_mode():
        for batch in loader:
            chunks.append(fn(batch.to(device)).cpu().numpy())
    return np.vstack(chunks)


def run_flaml_experiment(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    time_budget: int = 20,
    estimators: list[str] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Entraîne FLAML AutoML sans jamais exposer le jeu de test à la sélection."""
    from flaml import AutoML

    estimator_list = estimators or ["rf", "extra_tree", "lrl1", "lgbm"]
    # Sur petits jeux (< 40 lignes), LightGBM nécessite min_data_in_leaf très bas ; on garde les arbres/linéaires robustes
    if len(y_train) < 40:
        estimator_list = [e for e in estimator_list if e != "lgbm"] or ["rf", "extra_tree", "lrl1"]

    automl = AutoML()
    fit_kwargs: dict[str, Any] = {
        "X_train": X_train,
        "y_train": y_train,
        "task": "classification",
        "metric": "macro_f1",
        "time_budget": time_budget,
        "estimator_list": estimator_list,
        "seed": seed,
        "verbose": 0,
    }
    if X_val is not None and y_val is not None:
        fit_kwargs["X_val"] = X_val
        fit_kwargs["y_val"] = y_val
    else:
        fit_kwargs["eval_method"] = "cv"
        fit_kwargs["n_splits"] = min(3, int(np.bincount(y_train).min()))

    start = time.perf_counter()
    automl.fit(**fit_kwargs)
    train_seconds = round(time.perf_counter() - start, 3)

    best_val_f1 = (
        float(f1_score(y_val, automl.predict(X_val), average="macro", zero_division=0))
        if X_val is not None and y_val is not None
        else round(float(1.0 - automl.best_loss), 4)
    )

    infer_start = time.perf_counter()
    test_pred = automl.predict(X_test)
    infer_ms = round(((time.perf_counter() - infer_start) / max(1, len(y_test))) * 1000.0, 4)

    labels = list(range(len(CLASS_IDS)))
    report = classification_report(
        y_test, test_pred, labels=labels, target_names=CLASS_IDS, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_test, test_pred, labels=labels).tolist()
    metrics = {
        "best_validation_f1_macro": float(best_val_f1),
        "test_accuracy": float(accuracy_score(y_test, test_pred)),
        "test_precision_macro": float(precision_score(y_test, test_pred, average="macro", zero_division=0)),
        "test_recall_macro": float(recall_score(y_test, test_pred, average="macro", zero_division=0)),
        "test_f1_macro": float(report["macro avg"]["f1-score"]),
        "train_duration_seconds": float(train_seconds),
        "avg_inference_ms": float(infer_ms),
        **{f"test_recall_{cid}": float(report[cid]["recall"]) for cid in CLASS_IDS},
    }

    comparison = {}
    for est, loss in (automl.best_loss_per_estimator or {}).items():
        if loss is not None and np.isfinite(loss):
            comparison[est] = {
                "validation_f1_macro": round(float(1.0 - loss), 4),
                "best_config": automl.best_config_per_estimator.get(est),
            }

    return {
        "best_estimator": str(automl.best_estimator),
        "best_config": automl.best_config,
        "comparison": comparison,
        "metrics": metrics,
        "report": report,
        "test_confusion_matrix": cm,
        "test_predictions": [CLASS_IDS[int(i)] for i in test_pred],
        "model": automl,
    }


def run_on_fixtures(
    fixtures_dir: Path,
    manifest_path: Path,
    output_dir: Path,
    *,
    tracking_uri: str,
    time_budget: int = 15,
    seed: int = 42,
) -> dict[str, Any]:
    """Exécute FLAML sur les 28 vraies images PlantVillage épinglées par DVC."""
    import joblib

    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    images = meta["images"]
    train_items = [item for item in images if item["role"] == "reference"]
    test_items = [item for item in images if item["role"] == "smoke"]

    X_train = np.vstack([extract_visual_descriptors(fixtures_dir / i["name"]) for i in train_items])
    y_train = np.array([CLASS_IDS.index(i["class_id"]) for i in train_items], dtype=np.int64)
    X_test = np.vstack([extract_visual_descriptors(fixtures_dir / i["name"]) for i in test_items])
    y_test = np.array([CLASS_IDS.index(i["class_id"]) for i in test_items], dtype=np.int64)

    result = run_flaml_experiment(
        X_train, y_train, X_test, y_test, time_budget=time_budget, seed=seed
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    eval_payload = {
        "architecture": "FLAML AutoML (descripteurs visuels PlantVillage)",
        "dataset_scope": "dvc_28_pinned_plantvillage_images",
        "dataset_revision": meta["revision"],
        "best_estimator": result["best_estimator"],
        "best_config": result["best_config"],
        "estimator_comparison": result["comparison"],
        "metrics": result["metrics"],
        "class_ids": CLASS_IDS,
        "report": result["report"],
        "test_confusion_matrix": result["test_confusion_matrix"],
    }
    eval_path = output_dir / "evaluation.json"
    eval_path.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")
    model_path = output_dir / "flaml_model.joblib"
    joblib.dump(result["model"], model_path)

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="FLAML AutoML (PlantVillage)") as run:
        mlflow.set_tags(
            {
                "model": "FLAML AutoML",
                "model_family": "automl_tabular",
                "dataset_scope": "dvc_28_pinned_plantvillage",
                "dataset_revision": meta["revision"],
            }
        )
        mlflow.log_params(
            {
                "dataset": "PlantVillage tomato (28 images DVC)",
                "classes": ",".join(CLASS_IDS),
                "feature_dim": int(X_train.shape[1]),
                "train_samples": int(len(y_train)),
                "test_samples": int(len(y_test)),
                "best_estimator": result["best_estimator"],
                "time_budget_seconds": time_budget,
                "seed": seed,
            }
        )
        mlflow.log_metrics(result["metrics"])
        mlflow.log_artifact(str(eval_path))
        mlflow.log_artifact(str(model_path))
        eval_payload["mlflow_run_id"] = run.info.run_id

    return eval_payload


def run_on_full_dataset(
    data_dir: Path,
    output_dir: Path,
    *,
    backbone: str,
    tracking_uri: str,
    time_budget: int = 60,
    seed: int = 42,
) -> dict[str, Any]:
    """Exécute FLAML sur les embeddings profonds du jeu complet PlantVillage."""
    import joblib

    with (data_dir / "splits.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    dataset_info = json.loads((data_dir / "dataset.json").read_text(encoding="utf-8"))
    embeddings = extract_deep_embeddings(data_dir, rows, backbone=backbone)

    def _split(name: str):
        idx = [i for i, r in enumerate(rows) if r["split"] == name]
        return embeddings[idx], np.array([CLASS_IDS.index(rows[i]["class_id"]) for i in idx], dtype=np.int64)

    X_train, y_train = _split("train")
    X_val, y_val = _split("validation")
    X_test, y_test = _split("test")

    result = run_flaml_experiment(
        X_train, y_train, X_test, y_test, X_val=X_val, y_val=y_val, time_budget=time_budget, seed=seed
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    eval_payload = {
        "architecture": f"FLAML AutoML ({backbone} embeddings)",
        "dataset_revision": dataset_info["revision"],
        "best_estimator": result["best_estimator"],
        "best_config": result["best_config"],
        "estimator_comparison": result["comparison"],
        "metrics": result["metrics"],
        "class_ids": CLASS_IDS,
        "report": result["report"],
        "test_confusion_matrix": result["test_confusion_matrix"],
    }
    eval_path = output_dir / "evaluation.json"
    eval_path.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")
    joblib.dump(result["model"], output_dir / "flaml_model.joblib")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"FLAML AutoML ({backbone})") as run:
        mlflow.set_tags({"model": f"FLAML-{backbone}", "model_family": "automl_embeddings"})
        mlflow.log_params(
            {
                "dataset": "PlantVillage tomato",
                "backbone": backbone,
                "best_estimator": result["best_estimator"],
                "time_budget_seconds": time_budget,
                "dataset_revision": dataset_info["revision"],
            }
        )
        mlflow.log_metrics(result["metrics"])
        mlflow.log_artifact(str(eval_path))
        eval_payload["mlflow_run_id"] = run.info.run_id

    return eval_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Expérimentation AutoML FLAML intégrée à MLflow.")
    parser.add_argument("--fixtures", type=Path, default=Path("artifacts/operations/fixtures"))
    parser.add_argument("--manifest", type=Path, default=Path("training/release-fixtures.json"))
    parser.add_argument("--data", type=Path, default=None, help="Chemin complet PlantVillage (optionnel).")
    parser.add_argument("--backbone", choices=("convnext", "dinov3"), default="convnext")
    parser.add_argument("--output", type=Path, default=Path("artifacts/flaml-training"))
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///artifacts/operations/mlflow.db"),
    )
    parser.add_argument("--time-budget", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.data:
        out = run_on_full_dataset(
            args.data,
            args.output,
            backbone=args.backbone,
            tracking_uri=args.tracking_uri,
            time_budget=args.time_budget,
            seed=args.seed,
        )
    else:
        out = run_on_fixtures(
            args.fixtures,
            args.manifest,
            args.output,
            tracking_uri=args.tracking_uri,
            time_budget=args.time_budget,
            seed=args.seed,
        )
    print(json.dumps({"best_estimator": out["best_estimator"], "metrics": out["metrics"], "mlflow_run_id": out.get("mlflow_run_id")}, indent=2))


if __name__ == "__main__":
    main()
