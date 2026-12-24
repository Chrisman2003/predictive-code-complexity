from dataclasses import dataclass
from typing import Literal


@dataclass
class ProbingConfig:
    """Configuration for layer-wise representation probing across backbone layers."""
    backend: Literal["pytorch", "sklearn"] = "pytorch"
    task_type: Literal["coral", "regression"] = "coral"
    pooling: Literal["cls", "eos", "mean", "max"] = "mean"
    regression_loss: Literal["huber", "mse", "mae"] = "huber"
    huber_delta: float = 1.0
    target_transform: Literal["none", "log1p"] = "none"
    batch_size: int = 32
    epochs: int = 25
    patience: int = 5
    lr: float = 1e-2
    weight_decay: float = 1e-4
    ridge_alpha: float = 1.0
    max_iter: int = 1000
