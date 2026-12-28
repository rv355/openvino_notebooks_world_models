#!/usr/bin/env python3
"""Download the InternVLA-A1.5 checkpoint, the Qwen3.5-2B backbone files and the reference code.

Fetches:
  - InternRobotics/InternVLA-A1.5-base (Hugging Face Hub)  -> pretrained/InternVLA-A1.5-base/
  - Qwen/Qwen3.5-2B (Hugging Face Hub)                     -> pretrained/Qwen3.5-2B/
  - InternRobotics/InternVLA-A-series (GitHub, pinned)     -> InternVLA-A-series/

The policy constructor builds its VLM from Qwen3.5-2B (config, tokenizer and weights) before the
InternVLA-A1.5 checkpoint overwrites the weights. The reference code is only needed for the PyTorch
reference and the conversion.

Usage:
    python download_checkpoints.py [--output-dir pretrained]
"""

import argparse
import io
import shutil
import urllib.request
import zipfile
from pathlib import Path

from huggingface_hub import snapshot_download

NOTEBOOK_DIR = Path(__file__).resolve().parent
CHECKPOINT = ("InternRobotics/InternVLA-A1.5-base", "325331b52fc788a7a84419dfcb4930a43b14df1e")
VLM = ("Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc")
REFERENCE_REPO = "https://github.com/InternRobotics/InternVLA-A-series"
# Head of the internvla-a15 branch; `master` hosts a newer model generation.
REFERENCE_COMMIT = "e6fc904f9edbfb14532e97095fc2372202517f76"
REFERENCE_DIR = NOTEBOOK_DIR / "InternVLA-A-series"


def download_checkpoints(output_dir: Path) -> tuple[Path, Path]:
    dirs = []
    for (repo_id, revision), patterns in (
        (CHECKPOINT, ["config.json", "model.safetensors", "stats.json"]),
        (VLM, ["*.json", "*.jinja", "*.txt", "*.safetensors"]),
    ):
        dest = Path(output_dir) / repo_id.split("/")[-1]
        print(f"Downloading {repo_id}@{revision[:8]} -> {dest}")
        # local_dir avoids cache symlinks, which fail on Windows without privileges (WinError 1314).
        snapshot_download(repo_id=repo_id, revision=revision, local_dir=dest, allow_patterns=patterns)
        dirs.append(dest)
    return dirs[0], dirs[1]


def download_reference_code(dest: Path = REFERENCE_DIR) -> Path:
    if (dest / "src" / "lerobot").is_dir():
        return dest
    url = f"{REFERENCE_REPO}/archive/{REFERENCE_COMMIT}.zip"
    print(f"Downloading {url} -> {dest}")
    with urllib.request.urlopen(url, timeout=60) as response:  # nosec B310 - fixed https URL
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    root = archive.namelist()[0].split("/")[0]
    tmp = dest.with_name(dest.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    archive.extractall(tmp)
    shutil.rmtree(dest, ignore_errors=True)
    (tmp / root).rename(dest)
    tmp.rmdir()
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--output-dir",
        default=str(NOTEBOOK_DIR / "pretrained"),
        help="Directory to download the checkpoints into (default: %(default)s)",
    )
    args = parser.parse_args()
    for dest in (*download_checkpoints(Path(args.output_dir)), download_reference_code()):
        print("Done:", dest)


if __name__ == "__main__":
    main()
