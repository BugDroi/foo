#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified installer for the SC scanner project.

One entry point replaces the previous collection of install scripts:

    python installer/install.py setup     # development venv (default command)
    python installer/install.py runtime   # target runtime for offline bundles
    python installer/install.py bundle    # build an offline bundle
    python installer/install.py verify    # verify an offline bundle

The legacy scripts (install.sh/.bat, prepare-runtime.sh/.ps1,
build_offline_bundle.py, install-offline.py) are thin wrappers around this file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

INSTALLER_DIR = Path(__file__).resolve().parent
ROOT = INSTALLER_DIR.parent
VENV_DIR = ROOT / "venv"
LOCK = INSTALLER_DIR / "requirements.lock"
LEGACY_REQ = INSTALLER_DIR / "requirements.txt"
ENV_EXAMPLE = ROOT / ".env.example"
ENV_FILE = ROOT / ".env"
CLIP_CACHE = Path.home() / ".cache" / "clip" / "ViT-B-32.pt"

TORCH_NAMES = {"torch", "torchvision", "torchaudio"}
CPU_INDEX = "https://download.pytorch.org/whl/cpu"
COMMANDS = ("setup", "runtime", "bundle", "verify")

BANNER = """
=============================
  SC Scanner installer
=============================
"""


def run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
    print(f"  $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, check=check)


def is_admin() -> bool:
    """True when running with elevated privileges (sudo / Administrator)."""
    if platform.system() == "Windows":
        try:
            import ctypes

            return bool(ctypes.windll.shell32.IsUserAnAdmin())
        except Exception:
            return False
    return hasattr(os, "geteuid") and os.geteuid() == 0


def find_python() -> str:
    """Prefer python3, then python (Windows often only provides 'python')."""
    for name in ("python3", "python"):
        path = shutil.which(name)
        if not path:
            continue
        try:
            out = subprocess.check_output(
                [path, "-c", "import sys; print(sys.version)"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            if out.strip():
                return path
        except Exception:
            continue
    print("Error: Python 3 not found. Install Python 3.10+ and retry.", file=sys.stderr)
    raise SystemExit(1)


def venv_python(venv: Path) -> Path:
    if platform.system() == "Windows":
        return venv / "Scripts" / "python.exe"
    return venv / "bin" / "python"


def pip_command(py: Path) -> list[str]:
    return [str(py), "-m", "pip"]


def bootstrap_pip(py: Path) -> None:
    """Repair venvs that were created without pip (e.g. `venv --without-pip`)."""
    result = subprocess.run(
        [str(py), "-m", "pip", "--version"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print("[INFO] pip is missing from the venv; bootstrapping it with ensurepip.")
        run([str(py), "-m", "ensurepip", "--upgrade"])


def pip_install(py: Path, args: list[str]) -> None:
    run(pip_command(py) + ["install", "--no-cache-dir", *args])


def detect_nvidia() -> bool:
    if shutil.which("nvidia-smi") is None:
        return False
    try:
        result = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result.returncode == 0 and bool(result.stdout.strip())
    except Exception:
        return False


def lock_torch_pins() -> list[str]:
    """Return the pinned CPU torch packages from requirements.lock."""
    if not LOCK.is_file():
        return []
    return [
        line.strip()
        for line in LOCK.read_text(encoding="utf-8").splitlines()
        if re.match(r"^(torch|torchvision|torchaudio)==", line.strip(), re.IGNORECASE)
    ]


@contextmanager
def temp_requirements(lines: list[str]) -> Iterator[Path]:
    fd, name = tempfile.mkstemp(prefix="sc-scanner-", suffix=".txt", text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write("\n".join(lines) + "\n")
        yield Path(name)
    finally:
        Path(name).unlink(missing_ok=True)


def filtered_requirements(source: Path) -> list[str]:
    """Copy a requirements file, dropping torch (installed in a separate step)."""
    if not source.is_file():
        raise SystemExit(f"Requirements file not found: {source}")
    lines: list[str] = []
    for raw in source.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            lines.append(raw)
            continue
        name = re.split(r"[=<>!~\[]", stripped, maxsplit=1)[0].strip().lower()
        if name in TORCH_NAMES:
            print(f"  [skip] {stripped}  (installed by the torch step)")
            continue
        lines.append(raw)
    # openai-clip imports pkg_resources, which setuptools 81+ no longer ships.
    if not any(line.strip().lower().startswith("setuptools") for line in lines):
        lines.append("setuptools<81")
    return lines


def create_venv(output: Path, base_python: str, *, force: bool = False) -> None:
    if output.exists():
        if not force:
            print(f"[INFO] Existing venv found: {output}")
            print("       Reusing it. Use --force to recreate it from scratch.")
            return
        shutil.rmtree(output)
    print(f"Creating virtual environment: {output}")
    run([base_python, "-m", "venv", str(output)])


def install_torch(py: Path, *, force_cpu: bool, force_gpu: bool) -> None:
    print()
    print("--- Detecting GPU ---")
    if force_cpu:
        print("[FORCE] CPU-only PyTorch requested.")
        use_gpu = False
    elif force_gpu:
        print("[FORCE] CUDA PyTorch requested.")
        use_gpu = True
    elif detect_nvidia():
        print("[OK] NVIDIA GPU detected.")
        use_gpu = True
    else:
        print("[SKIP] No NVIDIA GPU detected.")
        use_gpu = False

    if use_gpu:
        print("Installing CUDA-enabled PyTorch...")
        pip_install(py, ["torch", "torchvision", "torchaudio"])
    else:
        print("Installing CPU-only PyTorch...")
        pins = lock_torch_pins() or ["torch", "torchvision", "torchaudio"]
        pip_install(py, ["--index-url", CPU_INDEX, *pins])


def setup(args: argparse.Namespace) -> int:
    print(BANNER)
    print(f"OS: {platform.system()} {platform.release()} ({platform.machine()})")
    if is_admin() and not args.allow_root:
        print("Error: Do not run this script with sudo / as Administrator.", file=sys.stderr)
        print("Example:  python installer/install.py setup", file=sys.stderr)
        print("(If really needed: add --allow-root)", file=sys.stderr)
        return 1
    if args.cpu and args.gpu:
        print("Error: --cpu and --gpu are mutually exclusive.", file=sys.stderr)
        return 1

    base_python = args.python or find_python()
    print(f"Base Python: {base_python}")
    create_venv(VENV_DIR, base_python)
    py = venv_python(VENV_DIR)
    if not py.is_file():
        raise SystemExit(f"venv Python not found at {py}")

    bootstrap_pip(py)
    pip_install(py, ["--upgrade", "pip", "setuptools", "wheel"])
    install_torch(py, force_cpu=args.cpu, force_gpu=args.gpu)

    source = (
        Path(args.req).resolve()
        if args.req
        else (LOCK if LOCK.is_file() else LEGACY_REQ)
    )
    print()
    print(f"--- Installing remaining libraries from {source.name} ---")
    with temp_requirements(filtered_requirements(source)) as req_file:
        pip_install(py, ["-r", str(req_file)])

    if not ENV_FILE.exists() and ENV_EXAMPLE.exists():
        shutil.copy2(ENV_EXAMPLE, ENV_FILE)
        print(f"Created {ENV_FILE} (fill in GEMINI_API_KEY to use the C branch).")

    print()
    print("=============================")
    print(" Setup complete!")
    print("=============================")
    print("1. Activate the virtual environment:")
    if platform.system() == "Windows":
        print(r"     venv\Scripts\activate")
    else:
        print("     source venv/bin/activate")
    print("2. Set GEMINI_API_KEY in .env (required by the C branch).")
    print("3. Launch the UI:")
    print("     ./run.sh        # Gradio")
    print("     ./run-web.sh    # React + FastAPI")
    return 0


def default_runtime_dir() -> Path:
    name = "win-x64-cpu" if platform.system() == "Windows" else "linux-x86_64-cpu"
    return ROOT / "build" / "runtime" / name


def runtime(args: argparse.Namespace) -> int:
    output = Path(args.output).resolve()
    system = platform.system()
    machine = platform.machine().lower()
    if system == "Linux" and machine not in {"x86_64", "amd64"}:
        raise SystemExit(f"Unsupported Linux architecture for the bundled runtime: {machine}")
    if system == "Windows" and machine not in {"amd64", "x86_64"}:
        raise SystemExit(f"Unsupported Windows architecture for the bundled runtime: {machine}")
    if system == "Darwin":
        raise SystemExit("Runtime preparation is only supported on Linux and Windows x86_64.")

    if output.exists() and not args.force:
        raise SystemExit(f"Refusing to overwrite existing runtime: {output} (use --force)")

    base_python = args.python or find_python()
    create_venv(output, base_python, force=args.force)
    py = venv_python(output)
    bootstrap_pip(py)
    pip_install(py, ["--upgrade", "pip", "setuptools", "wheel"])

    pins = lock_torch_pins()
    if pins:
        print("Installing pinned CPU PyTorch from the PyTorch CPU index...")
        pip_install(py, ["--index-url", CPU_INDEX, *pins])
    with temp_requirements(filtered_requirements(LOCK)) as req_file:
        pip_install(py, ["-r", str(req_file)])

    print(f"Runtime prepared: {output}")
    return 0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_tree(source: Path, destination: Path) -> None:
    shutil.copytree(
        source,
        destination,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )


def find_clip_wheel() -> Path | None:
    cache = Path.home() / ".cache" / "pip" / "wheels"
    matches = sorted(cache.glob("**/openai_clip-1.0.1-*.whl"))
    return matches[0] if matches else None


def bundle(args: argparse.Namespace) -> int:
    output = Path(args.output).resolve()
    if output.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {output}")
    if not LOCK.is_file():
        raise SystemExit(f"Lock file not found: {LOCK}")
    runtime_dir = Path(args.runtime).resolve()
    if not runtime_dir.is_dir():
        raise SystemExit(f"Runtime directory not found: {runtime_dir}")
    clip_model = Path(args.clip_model).resolve()
    if not clip_model.is_file():
        raise SystemExit(
            f"CLIP model not found: {clip_model}\n"
            "Download ViT-B/32 on an online machine before building."
        )

    output.mkdir(parents=True)
    app = output / "app"
    copy_tree(ROOT / "script", app / "script")
    shutil.copy2(ROOT / "gradio-ui.py", app / "gradio-ui.py")
    shutil.copy2(ROOT / "run.sh", output / "run.sh")
    shutil.copy2(ROOT / "run.bat", output / "run.bat")
    shutil.copy2(LOCK, output / "requirements.lock")

    # Keep the verifier self-contained inside the bundle.
    bundled_installer = app / "installer"
    bundled_installer.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(__file__).resolve(), bundled_installer / "install.py")
    shutil.copy2(INSTALLER_DIR / "install-offline.py", output / "install-offline.py")

    copy_tree(runtime_dir, output / "runtime" / "python")
    clip_destination = output / "models" / "clip" / "ViT-B-32.pt"
    clip_destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(clip_model, clip_destination)

    wheels = output / "wheels"
    if args.skip_wheel_download:
        wheels.mkdir()
    else:
        clip_wheel = find_clip_wheel()
        if clip_wheel is None:
            raise SystemExit(
                "openai-clip is not published on the configured package index. "
                "Provide openai_clip-1.0.1-py3-none-any.whl in the pip cache, "
                "or pass --skip-wheel-download."
            )
        wheels.mkdir()
        shutil.copy2(clip_wheel, wheels / clip_wheel.name)
        download_lines = [
            line
            for line in LOCK.read_text(encoding="utf-8").splitlines()
            if not line.lower().startswith(
                ("openai-clip==", "torch==", "torchvision==", "torchaudio==")
            )
        ]
        with temp_requirements(download_lines) as download_lock:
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
        if args.torch_wheel_dir:
            torch_wheels = sorted(Path(args.torch_wheel_dir).glob("*.whl"))
            if not torch_wheels:
                raise SystemExit(
                    f"No wheels found in --torch-wheel-dir: {args.torch_wheel_dir}"
                )
            for wheel in torch_wheels:
                shutil.copy2(wheel, wheels / wheel.name)
        else:
            pins = lock_torch_pins() or ["torch", "torchvision", "torchaudio"]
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
                    *pins,
                ]
            )

    files: dict[str, dict[str, object]] = {}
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
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output / "SHA256SUMS").write_text(
        "".join(f"{item['sha256']}  {name}\n" for name, item in files.items()),
        encoding="utf-8",
    )
    print(f"Bundle created: {output}")
    return 0


def verify(args: argparse.Namespace) -> int:
    bundle_dir = (Path(args.bundle).resolve() if args.bundle else ROOT)
    sums = bundle_dir / "SHA256SUMS"
    if not sums.is_file():
        raise SystemExit(f"Missing checksum file: {sums}")

    errors: list[str] = []
    for line in sums.read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        path = bundle_dir / relative
        if not path.is_file():
            errors.append(f"missing: {relative}")
        elif sha256(path) != expected:
            errors.append(f"changed: {relative}")
    if errors:
        raise SystemExit("Offline bundle verification failed:\n- " + "\n- ".join(errors))

    runtime_dir = bundle_dir / "runtime" / "python"
    if not runtime_dir.is_dir():
        raise SystemExit(f"Missing bundled runtime: {runtime_dir}")
    print(f"Offline bundle verified: {bundle_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="install.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_setup = sub.add_parser("setup", help="create/update the development venv (default)")
    p_setup.add_argument("--cpu", action="store_true", help="force CPU-only PyTorch")
    p_setup.add_argument("--gpu", action="store_true", help="force CUDA PyTorch")
    p_setup.add_argument("--python", default=None, help="base Python executable")
    p_setup.add_argument("--req", type=Path, default=None, help="custom requirements file")
    p_setup.add_argument(
        "--allow-root", action="store_true", help="allow running as root/Administrator"
    )
    p_setup.add_argument(
        "--skip-download", action="store_true", help="deprecated; local assets are not downloaded"
    )
    p_setup.set_defaults(func=setup)

    p_runtime = sub.add_parser("runtime", help="prepare a target runtime for offline bundles")
    p_runtime.add_argument(
        "output", nargs="?", default=str(default_runtime_dir()), help="runtime directory"
    )
    p_runtime.add_argument("--force", action="store_true", help="overwrite an existing runtime")
    p_runtime.add_argument("--python", default=None, help="base Python executable")
    p_runtime.set_defaults(func=runtime)

    p_bundle = sub.add_parser("bundle", help="build an offline bundle")
    p_bundle.add_argument("--output", type=Path, required=True, help="bundle directory to create")
    p_bundle.add_argument(
        "--clip-model", type=Path, default=CLIP_CACHE, help="path to the ViT-B/32 weights"
    )
    p_bundle.add_argument(
        "--python", default=sys.executable, help="Python used to download target wheels"
    )
    p_bundle.add_argument(
        "--skip-wheel-download",
        action="store_true",
        help="reuse an existing wheels directory instead of downloading wheels",
    )
    p_bundle.add_argument("--runtime", type=Path, required=True, help="prepared runtime directory")
    p_bundle.add_argument("--torch-wheel-dir", type=Path, help="directory with torch wheels")
    p_bundle.add_argument(
        "--torch-index-url",
        default=CPU_INDEX,
        help="PyTorch index used when --torch-wheel-dir is not supplied",
    )
    p_bundle.set_defaults(func=bundle)

    p_verify = sub.add_parser("verify", help="verify an extracted offline bundle")
    p_verify.add_argument("--bundle", type=Path, default=None, help="bundle directory")
    p_verify.set_defaults(func=verify)

    return parser


def main(argv: list[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    if args_list and args_list[0] in COMMANDS:
        parsed = parser.parse_args(args_list)
        return parsed.func(parsed)
    if args_list and args_list[0] in {"-h", "--help"}:
        parser.parse_args(args_list)  # prints top-level help and exits
        return 0
    # Legacy invocation: `install.py --cpu`, `install.py --req ...`, or no args.
    parsed = parser.parse_args(["setup", *args_list])
    return parsed.func(parsed)


if __name__ == "__main__":
    raise SystemExit(main())
