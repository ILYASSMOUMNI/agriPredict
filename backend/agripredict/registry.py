"""Import Colab evaluations, register release bundles and activate an MLflow alias."""

import argparse
import json
import shutil
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from .release import Deployment, atomic_json, check_model, deployment_directory, read_deployment
from .schemas import Evaluation, EvaluationScores, ModelManifest

EXPERIMENT = "AgriPredict · Comparaison Colab"
REGISTERED_MODEL = "AgriPredict-Tomate"
ALIAS = "champion"


def get_client(root: Path) -> MlflowClient:
    operations = root / "operations"
    operations.mkdir(parents=True, exist_ok=True)
    uri = f"sqlite:///{(operations / 'mlflow.db').as_posix()}"
    return MlflowClient(tracking_uri=uri, registry_uri=uri)


def evaluation_run(client: MlflowClient, root: Path, name: str, path: Path, version: str | None = None):
    payload = path.read_bytes()
    evaluation = EvaluationScores.model_validate_json(payload)
    fingerprint = sha256(payload).hexdigest()
    experiment = client.get_experiment_by_name(EXPERIMENT)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(
        EXPERIMENT, artifact_location=(root / "operations" / "mlflow-artifacts").as_uri()
    )
    existing = client.search_runs(
        [experiment_id], filter_string=f"tags.report_sha256 = '{fingerprint}'", max_results=5,
    )
    for run in existing:
        if run.info.status == "FINISHED" and run.data.tags.get("model") == name:
            return run.info.run_id
    tags = {"model": name, "source": "imported Colab evaluation", "report_sha256": fingerprint}
    if version:
        tags["original_run_id"] = version
    run = client.create_run(experiment_id, run_name=name, tags=tags)
    run_id = run.info.run_id
    try:
        client.log_param(run_id, "dataset", "PlantVillage tomato")
        client.log_param(run_id, "classes", ",".join(evaluation.class_ids))
        for metric, value in evaluation.metrics.items():
            client.log_metric(run_id, metric, value)
        client.log_artifact(run_id, str(path))
    except Exception:
        client.set_terminated(run_id, "FAILED")
        raise
    client.set_terminated(run_id, "FINISHED")
    return run_id


def import_runs(client: MlflowClient, root: Path):
    for name, child in (("ConvNeXt-Base", "convnext-training"), ("DINOv3 ViT-L/16", "dinov3-training")):
        path = root / child / "evaluation.json"
        manifest_file = root / "model" / "manifest.json"
        manifest = ModelManifest.model_validate_json(manifest_file.read_bytes()) if manifest_file.exists() else None
        version = manifest.version if manifest and manifest.name == name else None
        print(f"{name} · exécution MLflow {evaluation_run(client, root, name, path, version)}")


def register(client: MlflowClient, root: Path, model: Path):
    manifest = ModelManifest.model_validate_json((model / "manifest.json").read_bytes())
    report_path = model / "evaluation.json"
    report = Evaluation.model_validate_json(report_path.read_bytes())
    if report.model_version != manifest.version or report.class_ids != manifest.class_ids:
        raise ValueError("L’évaluation ne correspond pas à l’export.")

    relative = f"registry/{manifest.onnx_sha256}"
    bundle = deployment_directory(root, Deployment(registry_version="", model_version=manifest.version, directory=relative))
    if bundle.exists():
        if any(
            (model / filename).read_bytes() != (bundle / filename).read_bytes()
            for filename in ("manifest.json", "evaluation.json")
        ):
            raise ValueError("Un paquet enregistré utilise déjà cette empreinte avec d’autres métadonnées.")
    else:
        bundle.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=bundle.parent) as directory:
            staging = Path(directory) / "bundle"
            staging.mkdir()
            for filename in ("manifest.json", "evaluation.json", "model.onnx"):
                shutil.copyfile(model / filename, staging / filename)
            if (model / "input-guard.json").is_file():
                shutil.copyfile(model / "input-guard.json", staging / "input-guard.json")
            check = check_model(staging, root / "operations" / "fixtures", require_guard=True)
            if not check.passed:
                raise ValueError("Le candidat a échoué au contrôle des quatre classes.")
            staging.rename(bundle)

    if not client.search_registered_models(filter_string=f"name = '{REGISTERED_MODEL}'"):
        client.create_registered_model(REGISTERED_MODEL)
    for version in client.search_model_versions(f"name = '{REGISTERED_MODEL}'"):
        if version.tags.get("onnx_sha256") == manifest.onnx_sha256:
            print(f"Candidat déjà enregistré · version MLflow {version.version}")
            return

    imported = root / "convnext-training" / "evaluation.json"
    run_report = report_path
    if manifest.name == "ConvNeXt-Base" and imported.is_file():
        historical = EvaluationScores.model_validate_json(imported.read_bytes())
        if historical.class_ids == report.class_ids and historical.metrics == report.metrics and historical.test_confusion_matrix == report.test_confusion_matrix:
            run_report = imported
    run_id = evaluation_run(client, root, manifest.name, run_report, manifest.version)
    version = client.create_model_version(
        REGISTERED_MODEL, bundle.as_uri(), run_id=run_id,
        tags={"bundle": relative, "onnx_sha256": manifest.onnx_sha256, "model_version": manifest.version},
    )
    print(f"{manifest.name} · candidat enregistré en version MLflow {version.version}")


def promote(client: MlflowClient, root: Path, version_number: str):
    version = client.get_model_version(REGISTERED_MODEL, version_number)
    deployment = Deployment(
        registry_version=str(version.version), model_version=version.tags["model_version"],
        directory=version.tags["bundle"],
    )
    bundle = deployment_directory(root, deployment)
    check = check_model(bundle, root / "operations" / "fixtures", require_guard=True)
    if not check.passed or check.model_version != deployment.model_version or check.onnx_sha256 != version.tags["onnx_sha256"]:
        raise ValueError("La version enregistrée a échoué au contrôle de promotion.")
    try:
        previous = client.get_model_version_by_alias(REGISTERED_MODEL, ALIAS)
    except MlflowException as error:
        if error.error_code != "INVALID_PARAMETER_VALUE" and error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        previous = None
    client.set_registered_model_alias(REGISTERED_MODEL, ALIAS, version_number)
    try:
        atomic_json(root / "deployment.json", deployment.model_dump())
    except Exception:
        if previous:
            client.set_registered_model_alias(REGISTERED_MODEL, ALIAS, previous.version)
        else:
            client.delete_registered_model_alias(REGISTERED_MODEL, ALIAS)
        raise
    print(f"{ALIAS} → version MLflow {version_number}. Redémarrez l’API pour la charger.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("import-runs", "register", "promote", "status"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/model"))
    parser.add_argument("--version")
    args = parser.parse_args()
    root = args.artifacts.resolve()
    client = get_client(root)
    if args.command == "import-runs":
        import_runs(client, root)
    elif args.command == "register":
        register(client, root, args.model.resolve())
    elif args.command == "promote":
        if not args.version:
            parser.error("--version est requis pour une promotion.")
        promote(client, root, args.version)
    else:
        deployment = read_deployment(root)
        try:
            alias = client.get_model_version_by_alias(REGISTERED_MODEL, ALIAS).version
        except MlflowException as error:
            if error.error_code not in {"INVALID_PARAMETER_VALUE", "RESOURCE_DOES_NOT_EXIST"}:
                raise
            alias = None
        print(json.dumps({
            "alias": ALIAS, "registry_version": alias,
            "deployment": deployment.model_dump() if deployment else None,
        }, indent=2))


if __name__ == "__main__":
    main()
