"""Training package exports with lazy imports to avoid eager heavy dependencies.

Importing a submodule such as ``src.training.reduction`` or
``src.training.arm_workflow`` loads nothing else from this package; the names
below are resolved on first access.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .distributed import (
        load_model_weights_only,
        save_native_ddp_checkpoint,
        setup_distributed,
        wrap_model_distributed,
    )
    from .trainer_native import train_native_ddp
    from .trainer_zone_a import ZoneATrainer
    from .trainer_zone_a_new import GradientSync, ModelAdapter, ModelTrainer

__all__ = [
    "ZoneATrainer",
    "ModelAdapter",
    "ModelTrainer",
    "GradientSync",
    "train_native_ddp",
    "setup_distributed",
    "wrap_model_distributed",
    "save_native_ddp_checkpoint",
    "load_model_weights_only",
]

_DISTRIBUTED_NAMES = (
    "setup_distributed",
    "wrap_model_distributed",
    "save_native_ddp_checkpoint",
    "load_model_weights_only",
)


def __getattr__(name):
    if name == "ZoneATrainer":
        from .trainer_zone_a import ZoneATrainer

        return ZoneATrainer
    if name in ("ModelAdapter", "ModelTrainer", "GradientSync"):
        from . import trainer_zone_a_new

        return getattr(trainer_zone_a_new, name)
    if name == "train_native_ddp":
        from .trainer_native import train_native_ddp

        return train_native_ddp
    if name in _DISTRIBUTED_NAMES:
        from . import distributed

        return getattr(distributed, name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
