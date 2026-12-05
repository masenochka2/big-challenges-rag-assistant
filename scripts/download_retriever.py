"""Explicitly fetch pinned V2 artifacts. Never downloads during a chat request."""
import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from retrieval.artifacts import ARTIFACTS, REPO_ID, REVISION, validate_artifact, validate_model_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    args = parser.parse_args()
    from huggingface_hub import hf_hub_download

    target = args.model_dir / "e5_large"
    target.mkdir(parents=True, exist_ok=True)
    for name, (remote, size, checksum) in ARTIFACTS.items():
        path = target / name
        try:
            validate_artifact(path, size, checksum)
        except ValueError:
            with tempfile.TemporaryDirectory(dir=target) as temp:
                downloaded = Path(hf_hub_download(REPO_ID, remote, revision=REVISION, local_dir=temp, token=False))
                validate_artifact(downloaded, size, checksum)
                downloaded.replace(path)
        print(f"Verified {name}")
    validate_model_dir(args.model_dir)
    print("E5-large INT8 artifacts are ready.")


if __name__ == "__main__":
    main()
