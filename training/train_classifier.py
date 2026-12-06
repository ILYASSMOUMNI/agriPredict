import argparse
import csv
import json
import random
from hashlib import file_digest
from pathlib import Path

import mlflow
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ConvNeXt_Base_Weights, convnext_base

from agripredict.contract import CLASSES, IMAGE_SIZE, MEAN, STD, model_crop

DINO_WEIGHTS = "facebook/dinov3-vitl16-pretrain-lvd1689m"
MODEL_NAMES = {"convnext": "ConvNeXt-Base", "dinov3": "DINOv3 ViT-L/16"}
CLASS_IDS = list(CLASSES)


class LeafPhotos(Dataset):
    def __init__(self, root, rows, training=False):
        self.root = root
        self.rows = rows
        steps = [transforms.Lambda(model_crop)]
        if training:
            steps.extend([transforms.RandomHorizontalFlip(), transforms.ColorJitter(brightness=0.15, contrast=0.15)])
        self.transform = transforms.Compose([*steps, transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["image"]) as image:
            pixels = self.transform(ImageOps.exif_transpose(image).convert("RGB"))
        return pixels, CLASS_IDS.index(row["class_id"])


class DinoClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(DINO_WEIGHTS)
        self.encoder.requires_grad_(False)
        self.encoder.eval()
        self.head = nn.Linear(self.encoder.config.hidden_size, len(CLASS_IDS))

    def forward(self, pixels):
        with torch.no_grad():
            features = self.encoder(pixel_values=pixels).last_hidden_state[:, 0]
        return self.head(features.float())


def make_model(name):
    if name == "dinov3":
        return DinoClassifier()
    model = convnext_base(weights=ConvNeXt_Base_Weights.DEFAULT)
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, len(CLASS_IDS))
    return model


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    expected, predicted = [], []
    for photos, labels in loader:
        scores = model(photos.to(device))
        expected.extend(labels.tolist())
        predicted.extend(scores.argmax(dim=1).cpu().tolist())
    return expected, predicted


def export_convnext(model, output, version, threshold):
    model.eval().cpu()
    dummy = torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    artifact = output / "model.onnx"
    torch.onnx.export(
        model, dummy, str(artifact), input_names=["image"], output_names=["logits"],
        opset_version=17, dynamo=False,
    )
    session = ort.InferenceSession(str(artifact), providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        expected = model(dummy).numpy()
    actual = session.run(["logits"], {"image": dummy.numpy()})[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)
    with artifact.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    manifest = {
        "schema_version": 1,
        "name": MODEL_NAMES["convnext"],
        "version": version,
        "class_ids": CLASS_IDS,
        "confidence_threshold": threshold,
        "onnx_sha256": digest,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output.mkdir(parents=True, exist_ok=False)
    split_file = args.data / "splits.csv"
    dataset_info = json.loads((args.data / "dataset.json").read_text(encoding="utf-8"))
    with split_file.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    loaders = {}
    for split in ("train", "validation", "test"):
        subset = [row for row in rows if row["split"] == split]
        if set(row["class_id"] for row in subset) != set(CLASS_IDS):
            raise ValueError(f"Les quatre classes sont requises pour le jeu {split}.")
        loaders[split] = DataLoader(
            LeafPhotos(args.data, subset, training=split == "train"),
            batch_size=args.batch_size, shuffle=split == "train", num_workers=args.workers,
            pin_memory=device.type == "cuda",
        )

    model = make_model(args.model).to(device)
    trainable = model if args.model == "convnext" else model.head
    optimizer = torch.optim.AdamW(trainable.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    loss_fn = nn.CrossEntropyLoss()

    mlflow.set_tracking_uri(args.tracking_uri)
    experiment_name = "AgriPredict · Classification de feuilles"
    if args.artifact_root:
        client = mlflow.MlflowClient()
        if client.get_experiment_by_name(experiment_name) is None:
            client.create_experiment(
                experiment_name, artifact_location=args.artifact_root.resolve().as_uri()
            )
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=MODEL_NAMES[args.model]) as run:
        mlflow.log_params({
            "architecture": MODEL_NAMES[args.model],
            "pretraining": "ImageNet-1K" if args.model == "convnext" else DINO_WEIGHTS,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "seed": args.seed,
            "device": str(device),
            "torch": torch.__version__,
            "dataset_revision": dataset_info["revision"],
            "split_seed": dataset_info["split_seed"],
        })
        mlflow.log_artifact(str(split_file))
        mlflow.log_dict(dataset_info, "dataset.json")
        best_score = -1.0
        checkpoint = args.output / "best.pt"
        for epoch in range(1, args.epochs + 1):
            trainable.train()
            total_loss, samples = 0.0, 0
            for photos, labels in loaders["train"]:
                photos, labels = photos.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=device.type == "cuda"):
                    loss = loss_fn(model(photos), labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total_loss += loss.item() * labels.size(0)
                samples += labels.size(0)
            expected, predicted = evaluate(model, loaders["validation"], device)
            score = f1_score(expected, predicted, average="macro", zero_division=0)
            mlflow.log_metrics({"train_loss": total_loss / samples, "validation_f1_macro": score}, step=epoch)
            print(f"Époque {epoch}/{args.epochs} · F1 validation {score:.4f}", flush=True)
            if score > best_score:
                best_score = score
                torch.save(trainable.state_dict(), checkpoint)

        trainable.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        expected, predicted = evaluate(model, loaders["test"], device)
        labels = list(range(len(CLASS_IDS)))
        report = classification_report(
            expected, predicted, labels=labels, target_names=CLASS_IDS, output_dict=True, zero_division=0
        )
        metrics = {
            "best_validation_f1_macro": best_score,
            "test_f1_macro": report["macro avg"]["f1-score"],
            **{f"test_recall_{class_id}": report[class_id]["recall"] for class_id in CLASS_IDS},
        }
        mlflow.log_metrics(metrics)
        evaluation = {
            "model_version": run.info.run_id,
            "metrics": metrics, "class_ids": CLASS_IDS, "report": report,
            "test_confusion_matrix": confusion_matrix(expected, predicted, labels=labels).tolist(),
        }
        (args.output / "evaluation.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(args.output / "evaluation.json"))
        mlflow.log_artifact(str(checkpoint))
        if args.model == "convnext":
            export_convnext(model, args.output, run.info.run_id, args.threshold)
            for filename in ("manifest.json", "model.onnx"):
                mlflow.log_artifact(str(args.output / filename), artifact_path="inference")
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraîner et comparer les classificateurs AgriPredict.")
    parser.add_argument("--model", choices=MODEL_NAMES, default="convnext")
    parser.add_argument("--data", type=Path, default=Path("data/plantvillage"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    parser.add_argument("--artifact-root", type=Path)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.workers < 0 or args.lr <= 0 or not 0 <= args.threshold <= 1:
        parser.error("Vérifiez le nombre d’époques, la taille de lot, les workers, le taux et le seuil.")
    train(args)
