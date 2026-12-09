import argparse
import csv
import json
import shutil
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from sklearn.model_selection import GroupShuffleSplit

REPO = "mohanty/PlantVillage"
CLASS_FOLDERS = {
    "Tomato___healthy": "healthy",
    "Tomato___Early_blight": "early_blight",
    "Tomato___Late_blight": "late_blight",
    "Tomato___Leaf_Mold": "leaf_mold",
}

#Fonction pour sélectionner les lignes pertinentes à partir des fichiers de splits et de la carte des feuilles.
def select_rows(split_file, leaf_map):
    rows = []
    for line in Path(split_file).read_text(encoding="utf-8").splitlines():
        path = PurePosixPath(line.strip())
        if len(path.parts) != 4 or path.parts[:2] != ("raw", "color"):
            continue
        class_folder = path.parts[2]
        if class_folder not in CLASS_FOLDERS or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        image_id = path.stem.rsplit("___", 1)[-1].split("copy", 1)[0].strip().lower()
        suggestions = leaf_map.get(image_id, [])
        leaf_id = suggestions[0] if len(suggestions) == 1 else next(
            (suggestion for suggestion in suggestions if class_folder in suggestion),
            f"{class_folder}:{image_id}",
        )
        rows.append({"image": str(path), "class_id": CLASS_FOLDERS[class_folder], "leaf_id": leaf_id})
    return rows

# Fonction pour créer les splits d'entraînement, de validation et de test en utilisant les fichiers fournis et la carte des feuilles.
def split_validation(rows, seed):
    result = {"train": [], "validation": []}
    for class_id in CLASS_FOLDERS.values():
        subset = [row for row in rows if row["class_id"] == class_id]
        # Faire un split de validation en utilisant GroupShuffleSplit pour éviter que les images de la même feuille se retrouvent dans les deux ensembles.
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        train, validation = next(splitter.split(subset, groups=[row["leaf_id"] for row in subset]))
        result["train"].extend(subset[index] for index in train)
        result["validation"].extend(subset[index] for index in validation)
    return result

def make_splits(train_file, test_file, leaf_map, seed):
    test = select_rows(test_file, leaf_map)
    held_out_groups = {row["leaf_id"] for row in test}
    original_train = select_rows(train_file, leaf_map)
    train = [row for row in original_train if row["leaf_id"] not in held_out_groups]
    return {**split_validation(train, seed), "test": test}, len(original_train) - len(train)

# Fonction principale pour préparer le jeu de données PlantVillage en téléchargeant les fichiers nécessaires, en créant les splits et en enregistrant les images et les métadonnées.
def prepare(output, revision, seed):
    from huggingface_hub import HfApi, hf_hub_download

    revision = HfApi().dataset_info(REPO, revision=revision).sha

    def download(filename):
        return hf_hub_download(REPO, filename, repo_type="dataset", revision=revision)

    leaf_map = json.loads(Path(download("leaf_grouping/leaf-map.json")).read_text(encoding="utf-8"))
    splits, excluded = make_splits(
        download("splits/color_train.txt"), download("splits/color_test.txt"), leaf_map, seed
    )

    seen_groups = set()
    for rows in splits.values():
        groups = {row["leaf_id"] for row in rows}
        if set(row["class_id"] for row in rows) != set(CLASS_FOLDERS.values()):
            raise ValueError("Un jeu de données ne contient pas les quatre classes.")
        if groups & seen_groups:
            raise ValueError("Des identifiants de feuilles se retrouvent dans plusieurs jeux.")
        seen_groups.update(groups)

    output.mkdir(parents=True, exist_ok=True)
    rows_for_manifest = []
    with ZipFile(download("data.zip")) as archive:
        for split, rows in splits.items():
            for row in rows:
                filename = PurePosixPath(row["image"]).name
                relative_path = Path(split) / row["class_id"] / filename
                destination = output / relative_path
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(row["image"]) as source, destination.open("wb") as target:
                    shutil.copyfileobj(source, target)
                rows_for_manifest.append(
                    {"split": split, **row, "image": relative_path.as_posix()}
                )

    with (output / "splits.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["split", "image", "class_id", "leaf_id"])
        writer.writeheader()
        writer.writerows(rows_for_manifest)
    metadata = {
        "source": REPO,
        "revision": revision,
        "split_seed": seed,
        "excluded_training_images": excluded,
        "sizes": {split: len(rows) for split, rows in splits.items()},
    }
    (output / "dataset.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Préparer les images couleur de PlantVillage.")
    parser.add_argument("--output", type=Path, default=Path("data/plantvillage"))
    parser.add_argument("--revision", default="main")
    parser.add_argument("--seed", type=int, default=42)
    options = parser.parse_args()
    prepare(options.output, options.revision, options.seed)
