from dataclasses import dataclass, asdict, field
from typing import Optional, List, Dict, Any, Literal

@dataclass
class ModelConfig:
    """Immutable properties fixed by the specific dataset and task."""
    # Model Context
    model_name: str = "microsoft/codebert-base"
    max_length: int = 512 # Sequence length
    num_classes: int = 7
    scale: List[float] = field(default_factory=lambda: [1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0]) # If non-regression head is used
    
    # Execution Context
    seed: int = 42
    run_dir: Optional[str] = None
    resume_path: Optional[str] = None


@dataclass
class TrainingConfig:
    """All tunable hyperparameters and execution configurations."""
    # Structural Hyperparameters
    fine_tune: Literal["fullfreeze", "partialfreeze", "unfreeze", "lora", "qlora"] = "fullfreeze"
    pooling: Literal["cls", "eos", "mean", "max", "self-attentive"] = "self-attentive"
    activation_fn: Literal["gelu", "relu", "silu"] = "gelu"
    optimizer_type: Literal["adamw", "adam"] = "adamw"
    head_type: Literal["coral", "regression"] = "coral"
    regression_loss: Literal["huber", "mse", "mae"] = "huber"
    huber_delta: float = 1.0
    target_transform: Literal["none", "log1p"] = "none"
    
    # Schedule Hyperparameters
    batch_size: int = 16
    epochs: int = 20
    freeze_epochs: int = 1
    patience: int = 8
    warmup_ratio: float = 0.1
    
    # Model Capacity Hyperparameters
    mlp_head_width: int = 256
    backbone_lr: float = 3e-5
    head_lr: float = 1e-3
    llrd_factor: float = 0.9
    unfreeze_layers_from: int = 8

    # LoRA / QLoRA Hyperparameters (only used by fine_tune "lora" / "qlora"; adapters train with backbone_lr)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: Any = "all-linear" # "all-linear" or a list of module names, e.g. ["query", "value"]

    # Memory / Speed
    gradient_checkpointing: bool = False # Recompute backbone activations in backward: far less memory, ~30% slower
    bf16: bool = False # Run the backbone under bfloat16 autocast (pooler, head and loss stay fp32)

    # Regularization Hyperparameters
    weight_decay: float = 0.01
    dropout_prob: float = 0.20


@dataclass
class DistributedConfig:
    """Configuration for multi-GPU distributed training (DDP or FSDP) over NCCL."""
    strategy: Literal["none", "ddp", "fsdp"] = "none"
    ddp_find_unused_parameters: bool = True
    fsdp_reshard_after_forward: bool = True
    
    
@dataclass
class TuningSearchSpace:
    """Defines parameter spaces and Optuna execution options for hyperparameter tuning."""
    # Search Space Boundaries
    # List instead of Literal for search spaces. Literal does not produce an iterable datastructure
    head_lr: List[float] = field(default_factory=lambda: [3e-4, 1e-3, 3e-3])
    backbone_lr: List[float] = field(default_factory=lambda: [1e-5, 3e-5, 5e-5])
    weight_decay: List[float] = field(default_factory=lambda: [0.01, 0.05, 0.1])
    dropout_prob: List[float] = field(default_factory=lambda: [0.1, 0.2, 0.3])
    mlp_head_width: List[int] = field(default_factory=lambda: [128, 256, 512])
    batch_size: List[int] = field(default_factory=lambda: [16, 32])

    # Tuning Execution Constraints
    sampler: Literal["tpe", "grid"] = "tpe"
    n_trials: int = 15
    tune_epochs: int = 15
    tune_patience: int = 5
    use_pruner: bool = False
    use_sqlite: bool = False
    tuning_dir: Optional[str] = None
    study_name: str = "transformer_tuning"

    def get_search_space(self, fine_tune=None):
        """Extracts the active hyperparameter search space for the given fine-tuning mode.

        Args:
            fine_tune: Optional fine-tuning mode; omits backbone_lr when set to 'fullfreeze'.

        Returns:
            Dictionary mapping active hyperparameter names to their candidate value lists.
        """
        space = {
            "head_lr": self.head_lr,
            "backbone_lr": self.backbone_lr,
            "weight_decay": self.weight_decay,
            "dropout_prob": self.dropout_prob,
            "mlp_head_width": self.mlp_head_width,
            "batch_size": self.batch_size,
        }
        if fine_tune == "fullfreeze":
            space.pop("backbone_lr")
        return space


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