from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal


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


@dataclass
class AblationConfig:
    """Components switched off by the training and inference ablators (one at a time)."""
    num_seeds: int = 10 # Uses seeds 0 to num_seeds - 1. Training: one run per seed and ablation. Inference: only for random edits

    # Ablation name -> TrainingConfig values that replace the baseline's. Entries without effect on the baseline are skipped
    training: Dict[str, Dict[str, Any]] = field(default_factory=lambda: {
        "no_fine_tuning": {"fine_tune": "fullfreeze"},
        "no_llrd": {"llrd_factor": 1.0},
        "no_freeze_phase": {"freeze_epochs": 0},
        "no_lr_warmup": {"warmup_ratio": 0.0},
        "no_dropout": {"dropout_prob": 0.0},
        "no_weight_decay": {"weight_decay": 0.0},
        "no_hidden_layers": {"mlp_head_depth": 0},
        "mean_pooling": {"pooling": "mean"},
        "no_ordinal_head": {"head_type": "regression"},
        "no_target_transform": {"target_transform": "none"},
        "no_huber_loss": {"regression_loss": "mse"},
    })

    # Inputs and components removed from the trained model, see ablate_text() and ablate_component()
    inference: List[str] = field(default_factory=lambda: [
        "title_only",
        "description_only",
        "no_code",
        "shuffled_words",
        "mismatched_stories",
        "short_context",
        "uniform_pooling",
        "no_adapters",
        "skip_blocks",
    ])
    short_context_tokens: int = 64 # Token limit used by "short_context"
