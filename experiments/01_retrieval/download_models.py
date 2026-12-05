import argparse
import subprocess
from pathlib import Path
from evaluate_full import MODELS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    args = parser.parse_args()
    for name, (repo, revision, _) in MODELS.items():
        target = args.model_dir / name
        target.mkdir(parents=True, exist_ok=True)
        for remote, local in [("onnx/model_qint8_avx512_vnni.onnx", "model.onnx"),
                              ("tokenizer.json", "tokenizer.json")]:
            path = target / local
            if path.exists() and path.stat().st_size:
                continue
            temporary = path.with_suffix(path.suffix+".part")
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{remote}"
            subprocess.run(["curl", "--fail", "--location", "--retry", "2",
                            "--show-error", "--output", str(temporary), url], check=True)
            temporary.replace(path)


if __name__ == "__main__":
    main()
