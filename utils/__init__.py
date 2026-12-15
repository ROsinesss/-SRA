from .metrics import FIDCalculator, DiffusionSampler, generate_samples
try:
    from .logger import WandBLogger
except ModuleNotFoundError as exc:
    if exc.name != "wandb":
        raise

    class WandBLogger:
        def __init__(self, *args, **kwargs):
            print("[日志] wandb 未安装，使用空日志器")

        def log_step(self, *args, **kwargs):
            pass

        def log_images(self, *args, **kwargs):
            pass

        def log_fid(self, *args, **kwargs):
            pass

        def log_is(self, *args, **kwargs):
            pass

        def finish(self):
            pass
from .setup import (
    load_config,
    set_seed,
    setup_distributed,
    setup_training,
    create_ema,
    update_ema,
    save_checkpoint,
    load_checkpoint,
)

__all__ = [
    "FIDCalculator",
    "DiffusionSampler",
    "generate_samples",
    "WandBLogger",
    "load_config",
    "set_seed",
    "setup_distributed",
    "setup_training",
    "create_ema",
    "update_ema",
    "save_checkpoint",
    "load_checkpoint",
]
