#!/usr/bin/env python3
"""Preflight checks for the BNU offline runtime."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
import argparse


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import sitecustomize  # noqa: F401
from vae_utils import DEFAULT_VAE_PATH, resolve_diffusers_model_dir


REQUIRED_IMPORTS = [
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("numpy", "numpy"),
    ("PIL", "Pillow"),
    ("tqdm", "tqdm"),
    ("yaml", "PyYAML"),
    ("pyarrow", "pyarrow!=19.0.0"),
    ("huggingface_hub", "huggingface-hub"),
    ("httpx", "httpx"),
    ("httpcore", "httpcore"),
    ("regex", "regex"),
    ("safetensors", "safetensors"),
    ("tokenizers", "tokenizers"),
    ("torch_fidelity", "torch-fidelity"),
    ("transformers", "transformers"),
    ("diffusers", "diffusers"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check BNU offline runtime dependencies")
    parser.add_argument("--vae_model", default=os.environ.get("VAE_PATH", DEFAULT_VAE_PATH),
                        help="Local diffusers VAE directory to verify")
    return parser.parse_args()


def import_or_record(module_name: str, package_name: str, missing: list[str]) -> None:
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        missing_name = exc.name or module_name
        missing.append(package_name if missing_name == module_name else missing_name)
    except ImportError as exc:
        missing.append(f"{package_name} ({exc})")
    else:
        version = getattr(module, "__version__", "unknown")
        print(f"[preflight] {module_name}: {version}")


def main() -> None:
    args = parse_args()
    print(f"[preflight] project_root={PROJECT_ROOT}")
    print(f"[preflight] HF_HUB_OFFLINE={os.environ.get('HF_HUB_OFFLINE')}")
    print(f"[preflight] vae_model={args.vae_model}")

    missing: list[str] = []
    for module_name, package_name in REQUIRED_IMPORTS:
        import_or_record(module_name, package_name, missing)

    if missing:
        unique = []
        for item in missing:
            if item not in unique:
                unique.append(item)
        print("\n[preflight] missing/incompatible packages:")
        for item in unique:
            print(f"  - {item}")
        print("\nInstall from local wheels on BNU, for example:")
        print(
            "  pip install --no-index --find-links "
            "/path/to/home/wheels -r requirements-offline-extra.txt"
        )
        raise SystemExit(1)

    import torch

    try:
        import transformers
        from packaging.version import Version

        if Version(torch.__version__.split("+", 1)[0]) < Version("2.4") and Version(
            transformers.__version__
        ) >= Version("4.52"):
            print(
                "[preflight] warning: transformers "
                f"{transformers.__version__} expects newer torch than {torch.__version__}. "
                "If imports keep failing, use an older local transformers wheel compatible with torch 2.1.2."
            )
    except Exception:
        pass

    print(f"[preflight] torch.xpu={hasattr(torch, 'xpu')}")
    print(f"[preflight] torch.distributed.device_mesh={hasattr(torch.distributed, 'device_mesh')}")

    from diffusers import AutoencoderKL  # noqa: F401

    print("[preflight] diffusers AutoencoderKL import OK")

    resolved_vae = resolve_diffusers_model_dir(args.vae_model)
    print(f"[preflight] VAE path OK: {args.vae_model} -> {resolved_vae}")


if __name__ == "__main__":
    main()
