from base64 import b64decode, b64encode
from importlib.resources import files
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from zlib import compress, decompress

from pydantic import BaseModel, Field


class UnsupportedImage(ValueError):
    pass


class ImageGuard(BaseModel):
    onnx_sha256: str
    weights: list[float] = Field(min_length=1)
    intercept: float
    threshold: float
    references: str
    tomato_count: int = Field(gt=0)
    min_similarity: float = Field(ge=0, le=1)

    @classmethod
    def load(cls, directory: Path, fingerprint: str):
        local = directory / "input-guard.json"
        source = local if local.is_file() else files("agripredict").joinpath(
            "data", f"input-guard-{fingerprint}.json"
        )
        if not source.is_file():
            raise ValueError("Filtre d’image absent pour cette version du modèle.")
        guard = cls.model_validate_json(source.read_text(encoding="utf-8"))
        if guard.onnx_sha256 != fingerprint:
            raise ValueError("Le filtre d’image ne correspond pas à l’export ONNX.")
        if not all(isfinite(value) for value in [*guard.weights, guard.intercept, guard.threshold]):
            raise ValueError("Les paramètres du filtre d’image sont invalides.")
        return guard

    @classmethod
    def from_references(cls, *, tomato, other, **settings):
        import numpy as np

        vectors = np.concatenate([tomato, other]).astype("<f2")
        references = b64encode(compress(vectors.tobytes())).decode("ascii")
        return cls(references=references, tomato_count=len(tomato), **settings)

    def reference_matrix(self):
        import numpy as np

        data = decompress(b64decode(self.references, validate=True))
        matrix = np.frombuffer(data, dtype="<f2").astype(np.float32).reshape(-1, len(self.weights))
        if len(matrix) <= self.tomato_count or not np.isfinite(matrix).all():
            raise ValueError("Les références du filtre d’image sont invalides.")
        return matrix

    def accepts(self, vector, reference_matrix):
        scores = reference_matrix @ vector
        tomato_similarity = scores[:self.tomato_count].max()
        other_similarity = scores[self.tomato_count:].max()
        margin = vector @ self.weights + self.intercept
        return margin >= self.threshold and tomato_similarity >= max(self.min_similarity, other_similarity)


def normalized_embedding(values):
    import numpy as np

    vector = np.asarray(values, dtype=np.float32).ravel()
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm == 0:
        raise UnsupportedImage("La photo ne contient pas de feuille de tomate identifiable.")
    return vector / norm


def embedding_session(model_path: Path, options):
    import onnx
    import onnxruntime as ort

    model = onnx.load(model_path)
    logits = model.graph.output[0].name
    producer = next(node for node in model.graph.node if logits in node.output)
    if producer.op_type != "Gemm":
        raise ValueError("Cet export ONNX ne fournit pas la représentation attendue.")
    feature_name = producer.input[0]
    weights = next(item for item in model.graph.initializer if item.name == producer.input[1])
    transposed = next((attribute.i for attribute in producer.attribute if attribute.name == "transB"), 0)
    feature_size = weights.dims[1 if transposed else 0]
    model.graph.output.append(onnx.helper.make_tensor_value_info(
        feature_name, onnx.TensorProto.FLOAT, [1, feature_size],
    ))
    with TemporaryDirectory(prefix="agripredict-onnx-") as directory:
        path = Path(directory) / "embedding.onnx"
        onnx.save(model, path)
        del model
        session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    return session, feature_name, feature_size
