import logging
from pathlib import Path

from .contract import CLASSES
from .schemas import EvaluationScores, ModelBenchmark

logger = logging.getLogger(__name__)


def load_benchmarks(artifact_root: Path) -> list[ModelBenchmark]:
    runs = (
        ("ConvNeXt-Base", artifact_root / "convnext-training" / "evaluation.json"),
        ("DINOv3 ViT-L/16", artifact_root / "dinov3-training" / "evaluation.json"),
    )
    if not all(path.is_file() for _, path in runs):
        return []
    benchmarks = []
    expected_support = None
    for name, path in runs:
        try:
            evaluation = EvaluationScores.model_validate_json(path.read_text(encoding="utf-8"))
            matrix = evaluation.test_confusion_matrix
            if (
                evaluation.class_ids != list(CLASSES)
                or len(matrix) != len(CLASSES)
                or any(len(row) != len(CLASSES) or min(row) < 0 for row in matrix)
            ):
                raise ValueError("Matrice de confusion incompatible.")
            support = [sum(row) for row in matrix]
            if expected_support is not None and expected_support != support:
                raise ValueError("Les jeux de test ont des comptes de classe différents.")
            expected_support = support
            correct = sum(row[index] for index, row in enumerate(matrix))
            benchmarks.append(ModelBenchmark(
                name=name,
                validation_f1_macro=evaluation.metrics["best_validation_f1_macro"],
                test_f1_macro=evaluation.metrics["test_f1_macro"],
                test_images=sum(support),
                test_errors=sum(support) - correct,
            ))
        except (KeyError, ValueError, OSError):
            logger.exception("Comparaison du modèle indisponible pour %s.", name)
            return []
    return benchmarks
