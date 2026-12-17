"""Training configuration, kept in one place so every run can be reproduced."""

from dataclasses import asdict, dataclass

# Index 0 / index 1. The network has one sigmoid output: P(defective).
CLASS_NAMES = ("good", "defective")
SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class TrainConfig:
    image_size: int = 320
    batch_size: int = 16
    head_steps: int = 100  # backbone frozen
    fine_tune_steps: int = 700  # later backbone blocks trained too
    steps_per_epoch: int = 50
    head_lr: float = 1e-3
    fine_tune_lr: float = 3e-4
    weight_decay: float = 1e-4
    averaging: float = 0.99  # moving average of the weights; 0 turns it off
    fine_tune_from: str = "block_6_expand"
    patch_loss_weight: float = 1.0
    target_recall: float = 0.95
    seed: int = 2

    def to_dict(self) -> dict:
        return asdict(self)
