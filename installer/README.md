# Installer

All installation logic lives in a single script: `install.py`. Everything else in
this directory is a thin compatibility wrapper that forwards to it.

## Commands

```bash
python installer/install.py --help          # top-level help

# Development environment (default command; legacy flags still work)
python installer/install.py setup           # same as: python installer/install.py
python installer/install.py setup --cpu     # force CPU-only PyTorch
python installer/install.py setup --gpu     # force CUDA PyTorch
python installer/install.py setup --req requirements.txt

# Runtime used by offline bundles
python installer/install.py runtime [output-dir] [--force]

# Build / verify an offline bundle
python installer/install.py bundle --runtime <dir> --output <dir>
python installer/install.py verify --bundle <dir>
```

`setup` creates `venv/`, repairs a missing `pip`, installs PyTorch plus the pinned
dependencies from `requirements.lock`, and creates `.env` from `.env.example` when
it does not exist.

## Compatibility wrappers

| Old entry point | New command |
|---|---|
| `installer/install.sh` / `installer/install.bat` | `install.py setup` |
| `installer/prepare-runtime.sh` / `.ps1` | `install.py runtime` |
| `installer/build_offline_bundle.py` | `install.py bundle` |
| `installer/install-offline.py` | `install.py verify` |

The offline bundle includes a copy of `install.py` and `install-offline.py`, so
`install-offline.py` still works in an extracted bundle without this repository.
