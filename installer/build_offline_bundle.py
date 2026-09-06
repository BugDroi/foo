#!/usr/bin/env python3
"""Build an offline bundle on an online machine for the current OS."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "installer" / "requirements.lock"
CLIP_CACHE = Path.home() / ".cache" / "clip" / "ViT-B-32.pt"


def run(command: list[str]) -> None:
    print("$", " ".join(command))
    subprocess.run(command, check=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_tree(source: Path, destination: Path) -> None:
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def find_clip_wheel() -> Path | None:
    cache = Path.home() / ".cache" / "pip" / "wheels"
    matches = sorted(cache.glob("**/openai_clip-1.0.1-*.whl"))
    return matches[0] if matches else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Bundle directory to create")
    parser.add_argument(
        "--clip-model",
        type=Path,
        default=CLIP_CACHE,
        help="Path to the downloaded CLIP ViT-B/32 weights",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable used to download target-compatible wheels",
    )
    parser.add_argument(
        "--skip-wheel-download",
        action="store_true",
        help="Reuse an existing wheels directory instead of downloading wheels",
    )
    parser.add_argument(
        "--runtime",
        type=Path,
        required=True,
        help="Prepared target runtime directory (Windows embeddable Python or Linux venv)",
    )
    parser.add_argument(
        "--torch-wheel-dir",
        type=Path,
        help="Directory containing target-compatible torch/torchvision/torchaudio wheels",
    )
    parser.add_argument(
        "--torch-index-url",
        default="https://download.pytorch.org/whl/cpu",
        help="PyTorch index used when --torch-wheel-dir is not supplied",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {output}")
    if not LOCK.is_file():
        raise SystemExit(f"Lock file not found: {LOCK}")
    if not args.runtime.is_dir():
        raise SystemExit(f"Runtime directory not found: {args.runtime}")
    if not args.clip_model.is_file():
        raise SystemExit(
            f"CLIP model not found: {args.clip_model}\n"
            "Download ViT-B/32 on an online machine before building."
        )

    output.mkdir(parents=True)
    app = output / "app"
    copy_tree(ROOT / "script", app / "script")
    shutil.copy2(ROOT / "gradio-ui.py", app / "gradio-ui.py")
    shutil.copy2(ROOT / "run.sh", output / "run.sh")
    shutil.copy2(ROOT / "run.bat", output / "run.bat")
    shutil.copy2(ROOT / "installer" / "install-offline.py", output / "install-offline.py")
    shutil.copy2(LOCK, output / "requirements.lock")
    copy_tree(args.runtime, output / "runtime" / "python")

    models = output / "models"
    (models / "clip").mkdir(parents=True)
    shutil.copy2(args.clip_model, models / "clip" / "ViT-B-32.pt")
    llm = output / "llm"
    llm.mkdir(parents=True)
    for name in (
        "llamafile-0.10.4-thin",
        "sarashina2.2-3b-instruct-v0.1-3.4B-Q4_K_M.gguf",
    ):
        source = ROOT / "llm" / name
        if not source.is_file():
            raise SystemExit(f"LLM asset not found: {source}")
        shutil.copy2(source, llm / name)
    shutil.copy2(ROOT / "llm" / "run.sh", llm / "run.sh")
    shutil.copy2(ROOT / "llm" / "run.bat", llm / "run.bat")

    wheels = output / "wheels"
    if args.skip_wheel_download:
        wheels.mkdir()
    else:
        clip_wheel = find_clip_wheel()
        if clip_wheel is None:
            raise SystemExit(
                "openai-clip is not published on the configured package index. "
                "Provide openai_clip-1.0.1-py3-none-any.whl in the pip cache."
            )
        shutil.copy2(clip_wheel, wheels / clip_wheel.name)
        lock_lines = [
            line
            for line in LOCK.read_text(encoding="utf-8").splitlines()
            if not line.lower().startswith(("openai-clip==", "torch==", "torchvision==", "torchaudio=="))
        ]
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".lock", delete=False) as stream:
            stream.write("\n".join(lock_lines) + "\n")
            download_lock = Path(stream.name)
        run(
            [
                args.python,
                "-m",
                "pip",
                "download",
                "--only-binary=:all:",
                "--dest",
                str(wheels),
                "-r",
                str(download_lock),
            ]
        )
        download_lock.unlink(missing_ok=True)
        if args.torch_wheel_dir:
            torch_wheels = sorted(args.torch_wheel_dir.glob("*.whl"))
            if not torch_wheels:
                raise SystemExit(f"No wheels found in --torch-wheel-dir: {args.torch_wheel_dir}")
            for wheel in torch_wheels:
                shutil.copy2(wheel, wheels / wheel.name)
        else:
            run(
                [
                    args.python,
                    "-m",
                    "pip",
                    "download",
                    "--only-binary=:all:",
                    "--dest",
                    str(wheels),
                    "--index-url",
                    args.torch_index_url,
                    "torch==2.13.0+cpu",
                    "torchvision==0.28.0+cpu",
                    "torchaudio==2.11.0+cpu",
                ]
            )

    files = {}
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.name not in {"manifest.json", "SHA256SUMS"}:
            relative = path.relative_to(output).as_posix()
            files[relative] = {"bytes": path.stat().st_size, "sha256": sha256(path)}

    manifest = {
        "format": 1,
        "platform": platform.system().lower(),
        "machine": platform.machine().lower(),
        "python": platform.python_version(),
        "offline": True,
        "files": files,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output / "SHA256SUMS").write_text(
        "".join(f"{item['sha256']}  {name}\n" for name, item in files.items()),
        encoding="utf-8",
    )
    print(f"Bundle created: {output}")


if __name__ == "__main__":
    main()
