"""Pipeline Prefect orchestrant le cycle MLOps complet d'AgriPredict.

Réutilise directement les modules du projet sans duplication :
1. Vérification des artefacts du modèle ONNX (`artifacts/model/`)
2. Préparation / validation SHA-256 des 28 photos PlantVillage (`agripredict.release`)
3. Contrôle qualité ONNX sur les 4 classes (`check_model`)
4. Construction de la référence de dérive (`reference.json`)
5. Synchronisation & enregistrement MLflow Registry (`agripredict.registry`)
6. Promotion sécurisée de l'alias `champion` (uniquement si les 4 classes passent)
7. Expérimentation complémentaire FLAML AutoML (`training.train_flaml`)
8. Export CSV pour Orange Data Mining (`training.export_orange_data`)
"""

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import time
from typing import Any
from uuid import uuid4

from prefect import flow, get_run_logger, task

from agripredict.drift import measure_light
from agripredict.classifier import decode_image
from agripredict.registry import ALIAS, REGISTERED_MODEL, get_client, import_runs, promote, register
from agripredict.release import (
    FIXTURE_DIR,
    atomic_json,
    check_model,
    fixture_bytes,
    fixture_metadata,
    prepare_fixtures,
)
from training.export_orange_data import export_for_orange
from training.train_flaml import run_on_fixtures


@task(name="1-verify-model-artifacts")
def verify_model_artifacts_task(model_dir: Path) -> dict[str, Any]:
    logger = get_run_logger()
    required = [model_dir / "model.onnx", model_dir / "manifest.json", model_dir / "evaluation.json"]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Artefacts manquants : {', '.join(missing)}")
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    logger.info("Modèle vérifié : %s (%s)", manifest["name"], manifest["version"])
    return manifest


@task(name="2-prepare-plantvillage-fixtures", retries=2, retry_delay_seconds=5)
def prepare_fixtures_task(fixtures_dir: Path) -> int:
    logger = get_run_logger()
    meta = fixture_metadata()
    all_valid = fixtures_dir.is_dir() and all(
        (fixtures_dir / item["name"]).is_file() for item in meta["images"]
    )
    if all_valid:
        try:
            for item in meta["images"]:
                fixture_bytes(fixtures_dir, item)
            logger.info("28 photos PlantVillage déjà présentes et SHA-256 valides — téléchargement évité.")
            return len(meta["images"])
        except ValueError:
            logger.warning("Empreinte invalide détectée, re-téléchargement des fixtures.")
    prepare_fixtures(fixtures_dir)
    return len(meta["images"])


@task(name="3-check-onnx-release", retries=1, retry_delay_seconds=5)
def check_onnx_release_task(model_dir: Path, fixtures_dir: Path, output_path: Path) -> dict[str, Any]:
    logger = get_run_logger()
    result = check_model(model_dir, fixtures_dir)
    atomic_json(output_path, result.model_dump())
    correct = sum(item.predicted == item.expected and not item.uncertain for item in result.examples)
    logger.info("Contrôle ONNX : %d/%d classes validées (passed=%s)", correct, len(result.examples), result.passed)
    if not result.passed:
        raise RuntimeError("Le modèle ONNX a échoué au contrôle des quatre classes.")
    return result.model_dump()


@task(name="4-build-drift-reference")
def build_drift_reference_task(fixtures_dir: Path, output_path: Path) -> int:
    logger = get_run_logger()
    meta = fixture_metadata()
    reference = [
        measure_light(decode_image(fixture_bytes(fixtures_dir, item)))
        for item in meta["images"]
        if item["role"] == "reference"
    ]
    atomic_json(
        output_path,
        {"source": meta["repository"], "revision": meta["revision"], "brightness": reference},
    )
    logger.info("Référence de luminosité construite sur %d photos.", len(reference))
    return len(reference)


@task(name="5-register-mlflow-model", retries=1, retry_delay_seconds=5)
def register_mlflow_task(artifact_root: Path, model_dir: Path) -> str:
    logger = get_run_logger()
    client = get_client(artifact_root)
    if (artifact_root / "convnext-training" / "evaluation.json").is_file() and (
        artifact_root / "dinov3-training" / "evaluation.json"
    ).is_file():
        import_runs(client, artifact_root)
    register(client, artifact_root, model_dir.resolve())
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    versions = client.search_model_versions(f"name = '{REGISTERED_MODEL}'")
    matched = next(
        (v.version for v in versions if v.tags.get("onnx_sha256") == manifest["onnx_sha256"]),
        versions[-1].version,
    )
    logger.info("Version MLflow enregistrée : %s (%s)", REGISTERED_MODEL, matched)
    return str(matched)


@task(name="6-promote-champion")
def promote_champion_task(artifact_root: Path, registry_version: str) -> dict[str, Any]:
    logger = get_run_logger()
    client = get_client(artifact_root)
    promote(client, artifact_root, registry_version)
    logger.info("Alias '%s' activé sur la version MLflow %s.", ALIAS, registry_version)
    return {"alias": ALIAS, "registry_version": registry_version}


@task(name="7-run-flaml-automl")
def run_flaml_task(
    fixtures_dir: Path,
    output_dir: Path,
    tracking_uri: str,
    time_budget: int = 10,
) -> dict[str, Any]:
    logger = get_run_logger()
    result = run_on_fixtures(
        fixtures_dir,
        Path("training/release-fixtures.json"),
        output_dir,
        tracking_uri=tracking_uri,
        time_budget=time_budget,
    )
    logger.info(
        "FLAML terminé : best=%s, test_f1=%.4f",
        result["best_estimator"],
        result["metrics"]["test_f1_macro"],
    )
    return {"best_estimator": result["best_estimator"], "metrics": result["metrics"]}


@task(name="8-export-orange-dataset")
def export_orange_task(fixtures_dir: Path, model_dir: Path, output_csv: Path) -> str:
    logger = get_run_logger()
    path = export_for_orange(
        fixtures_dir, Path("training/release-fixtures.json"), output_csv, model_dir=model_dir
    )
    logger.info("Dataset Orange Data Mining exporté : %s", path)
    return str(path)


@flow(name="agripredict-mlops-pipeline")
def agripredict_mlops_flow(
    artifact_root: Path = Path("artifacts"),
    model_dir: Path = Path("artifacts/model"),
    fixtures_dir: Path = FIXTURE_DIR,
    tracking_uri: str = "sqlite:///artifacts/operations/mlflow.db",
    run_flaml: bool = False,
    flaml_time_budget: int = 10,
    promote_model: bool = True,
) -> dict[str, Any]:
    """Flow Prefect reproductible reliant DVC/release, MLflow Registry, FLAML et Orange."""
    run_id = str(uuid4())
    started_at = datetime.now(UTC)
    t_flow = time.perf_counter()
    tasks_report: list[dict[str, Any]] = []
    status = "COMPLETED"
    error_message: str | None = None
    summary: dict[str, Any] = {}

    def _run_step(name: str, fn, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            out = fn(*args, **kwargs)
            tasks_report.append(
                {"name": name, "status": "COMPLETED", "duration_seconds": round(time.perf_counter() - t0, 3)}
            )
            return out
        except Exception as exc:
            tasks_report.append(
                {
                    "name": name,
                    "status": "FAILED",
                    "duration_seconds": round(time.perf_counter() - t0, 3),
                    "error": str(exc),
                }
            )
            raise

    try:
        ops_dir = artifact_root / "operations"
        manifest = _run_step("verify-model-artifacts", verify_model_artifacts_task, model_dir)
        n_fixtures = _run_step("prepare-fixtures", prepare_fixtures_task, fixtures_dir)
        check = _run_step(
            "check-onnx-release",
            check_onnx_release_task,
            model_dir,
            fixtures_dir,
            ops_dir / "release-check.json",
        )
        n_ref = _run_step(
            "build-drift-reference",
            build_drift_reference_task,
            fixtures_dir,
            ops_dir / "reference.json",
        )
        reg_version = _run_step("register-mlflow", register_mlflow_task, artifact_root, model_dir)
        promo = (
            _run_step("promote-champion", promote_champion_task, artifact_root, reg_version)
            if promote_model
            else {"alias": ALIAS, "registry_version": reg_version, "promoted": False}
        )
        flaml_summary = None
        if run_flaml:
            flaml_summary = _run_step(
                "run-flaml-automl",
                run_flaml_task,
                fixtures_dir,
                artifact_root / "flaml-training",
                tracking_uri,
                flaml_time_budget,
            )
        orange_csv = _run_step(
            "export-orange",
            export_orange_task,
            fixtures_dir,
            model_dir,
            Path("orange/data/plantvillage_tomato_orange.csv"),
        )
        summary = {
            "model_name": manifest["name"],
            "model_version": manifest["version"],
            "fixtures_verified": n_fixtures,
            "release_check_passed": check["passed"],
            "drift_reference_samples": n_ref,
            "promotion": promo,
            "flaml": flaml_summary,
            "orange_csv": orange_csv,
        }
    except Exception as exc:
        status = "FAILED"
        error_message = str(exc)
        raise
    finally:
        atomic_json(
            artifact_root / "operations" / "prefect-run.json",
            {
                "run_id": run_id,
                "flow_name": "agripredict-mlops-pipeline",
                "status": status,
                "started_at": started_at.isoformat(),
                "ended_at": datetime.now(UTC).isoformat(),
                "duration_seconds": round(time.perf_counter() - t_flow, 3),
                "error": error_message,
                "tasks": tasks_report,
                "summary": summary,
            },
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Lancer le pipeline Prefect AgriPredict.")
    parser.add_argument("--with-flaml", action="store_true", help="Inclure l'expérimentation FLAML.")
    parser.add_argument("--flaml-budget", type=int, default=10)
    parser.add_argument("--no-promote", action="store_true")
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///artifacts/operations/mlflow.db"),
    )
    args = parser.parse_args()
    result = agripredict_mlops_flow(
        tracking_uri=args.tracking_uri,
        run_flaml=args.with_flaml,
        flaml_time_budget=args.flaml_budget,
        promote_model=not args.no_promote,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
