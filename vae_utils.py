"""Helpers for loading local diffusers VAE directories on offline servers."""

from __future__ import annotations

from pathlib import Path


DEFAULT_VAE_PATH = "/path/to/mcr2diff_project/pretrained/sd-vae-ft-ema"

WEIGHT_GLOBS = (
    "diffusion_pytorch_model*.bin",
    "diffusion_pytorch_model*.safetensors",
    "model*.bin",
    "model*.safetensors",
    "pytorch_model*.bin",
    "pytorch_model*.safetensors",
)


def _has_weight_file(model_dir: Path) -> bool:
    return any(next(model_dir.glob(pattern), None) is not None for pattern in WEIGHT_GLOBS)


def _candidate_score(root: Path, config_path: Path) -> int:
    model_dir = config_path.parent
    parts = set(model_dir.parts)
    score = 0
    if model_dir == root:
        score += 100
    if model_dir.name == "vae":
        score += 90
    if "snapshots" in parts:
        score += 80
    if _has_weight_file(model_dir):
        score += 20
    return score


def resolve_diffusers_model_dir(model_path: str | Path) -> Path:
    """Find the directory that actually contains a diffusers config.json file."""
    root = Path(model_path).expanduser()
    if not root.exists():
        raise FileNotFoundError(
            f"VAE path does not exist: {root}\n"
            "Expected a local diffusers VAE directory, for example one containing "
            "config.json and diffusion_pytorch_model.safetensors."
        )
    if root.is_file():
        raise FileNotFoundError(
            f"VAE path points to a file, but this script expects a diffusers directory: {root}\n"
            "Use a directory containing config.json, not a .ckpt/.safetensors checkpoint file."
        )

    direct = root / "config.json"
    if direct.is_file():
        if not _has_weight_file(root):
            raise FileNotFoundError(
                f"Found VAE config.json at {root}, but no diffusers weight file was found there.\n"
                "Expected one of: diffusion_pytorch_model*.bin, "
                "diffusion_pytorch_model*.safetensors, model*.bin, model*.safetensors."
            )
        return root

    configs = sorted(root.rglob("config.json"))
    if not configs:
        raise FileNotFoundError(
            f"No config.json found under VAE path: {root}\n"
            "On the server, inspect it with:\n"
            f"  find {root} -maxdepth 5 -name config.json -o -name 'diffusion_pytorch_model*'\n"
            "If the VAE was uploaded as a HuggingFace cache, point VAE_PATH to the "
            "snapshot directory that contains config.json."
        )

    configs.sort(key=lambda path: _candidate_score(root, path), reverse=True)
    best = configs[0].parent
    if not _has_weight_file(best):
        raise FileNotFoundError(
            f"Found VAE config.json at {best}, but no diffusers weight file was found there.\n"
            "Expected one of: diffusion_pytorch_model*.bin, "
            "diffusion_pytorch_model*.safetensors, model*.bin, model*.safetensors."
        )
    return best


def load_autoencoder_kl(model_path: str | Path, device=None):
    """Load AutoencoderKL from a resolved local diffusers directory."""
    import sitecustomize  # noqa: F401
    from diffusers import AutoencoderKL

    resolved = resolve_diffusers_model_dir(model_path)
    vae = AutoencoderKL.from_pretrained(
        str(resolved),
        local_files_only=True,
    )
    if device is not None:
        vae = vae.to(device)
    return vae, resolved
