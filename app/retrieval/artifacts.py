import hashlib
from pathlib import Path

from .encoder import MODELS

REPO_ID, REVISION, _ = MODELS["e5_large"]
ARTIFACTS = {
    "model.onnx": (
        "onnx/model_qint8_avx512_vnni.onnx",
        561845741,
        "46f5d13dba7ade0160c67d346087d870162950882be17ff9319f873cf6fedff1",
    ),
    "tokenizer.json": (
        "tokenizer.json",
        17082660,
        "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626",
    ),
}


def file_sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def validate_artifact(path: Path, size: int, checksum: str):
    if not path.is_file() or path.stat().st_size != size or file_sha256(path) != checksum:
        raise ValueError(f"Missing or invalid model artifact: {path.name}. Run scripts/download_retriever.py.")


def validate_model_dir(model_dir: Path):
    for name, (_, size, checksum) in ARTIFACTS.items():
        validate_artifact(model_dir / "e5_large" / name, size, checksum)
