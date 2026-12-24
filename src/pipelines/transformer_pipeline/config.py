from dataclasses import dataclass, asdict, field
from typing import Optional, List, Dict, Any, Literal

INTERVAL_COVERAGE = 0.9 # Share of stories whose true points a prediction interval should contain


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
    pooling: Literal["cls", "eos", "mean", "max", "self-attentive", "qformer"] = "self-attentive"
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
    mlp_head_depth: int = 0 # Hidden layers in the head; 0 = the pooled embedding feeds the output layer directly
    mlp_head_width: int = 256 # Width of every hidden layer (unused when mlp_head_depth is 0)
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
    
    
@dataclass(frozen=True)
class FloatRange:
    """Continuous range: "tpe" samples any value in [low, high], "grid" tries grid_points spaced values."""
    low: float
    high: float
    log: bool = False # Sample and space values logarithmically, e.g. for learning rates
    grid_points: int = 3

    def suggest(self, trial, name):
        """Samples one value from the range for the given Optuna trial."""
        return trial.suggest_float(name, self.low, self.high, log=self.log)

    def grid_values(self):
        """Lists the evenly (or logarithmically) spaced values tried by grid search, including both ends."""
        if self.grid_points == 1:
            return [self.low]
        fractions = [i / (self.grid_points - 1) for i in range(1, self.grid_points - 1)]
        if self.log:
            inner = [self.low * (self.high / self.low) ** f for f in fractions]
        else:
            inner = [self.low + (self.high - self.low) * f for f in fractions]
        return [self.low, *(float(f"{v:.6g}") for v in inner), self.high]


@dataclass(frozen=True)
class IntRange:
    """Discrete range: the integers low, low + step, ..., high (inclusive)."""
    low: int
    high: int
    step: int = 1

    def suggest(self, trial, name):
        """Samples one integer from the range for the given Optuna trial."""
        return trial.suggest_int(name, self.low, self.high, step=self.step)

    def grid_values(self):
        """Lists every integer in the range."""
        return list(range(self.low, self.high + 1, self.step))


@dataclass(frozen=True)
class Choices:
    """Unordered set of options, for values without a meaningful range (e.g. names)."""
    options: tuple

    def suggest(self, trial, name):
        """Samples one option for the given Optuna trial."""
        return trial.suggest_categorical(name, self.options)

    def grid_values(self):
        """Lists every option."""
        return list(self.options)


@dataclass
class TuningSearchSpace:
    """Defines parameter spaces and Optuna execution options for hyperparameter tuning (enabled with --tune)."""
    # Search Space Boundaries
    # Every entry can be a FloatRange (continuous), an IntRange (discrete) or Choices (categorical)
    head_lr: Any = FloatRange(3e-4, 3e-3, log=True)
    backbone_lr: Any = FloatRange(1e-5, 5e-5, log=True)
    weight_decay: Any = FloatRange(0.01, 0.1, log=True)
    dropout_prob: Any = FloatRange(0.1, 0.3)
    mlp_head_depth: Any = IntRange(0, 3, step=1)
    mlp_head_width: Any = IntRange(128, 512, step=128)
    batch_size: Any = Choices((16, 32))

    # Tuning Execution Constraints
    sampler: Literal["tpe", "grid"] = "tpe"
    n_trials: int = 15 # Only used by "tpe"; "grid" always tries every combination
    tune_epochs: int = 15 # Maximum epochs per trial
    tune_patience: int = 5 # Early-stopping patience per trial
    use_pruner: bool = False # Abort trials that are worse than the median of earlier ones
    tuning_dir: Optional[str] = None
    study_name: str = "transformer_tuning"

    def get_search_space(self, fine_tune=None):
        """Extracts the active hyperparameter search space for the given fine-tuning mode.

        Args:
            fine_tune: Optional fine-tuning mode; omits backbone_lr when set to 'fullfreeze'.

        Returns:
            Dictionary mapping active hyperparameter names to their FloatRange, IntRange or Choices.
        """
        space = {
            "head_lr": self.head_lr,
            "backbone_lr": self.backbone_lr,
            "weight_decay": self.weight_decay,
            "dropout_prob": self.dropout_prob,
            "mlp_head_depth": self.mlp_head_depth, # Before mlp_head_width, which is only sampled for depth > 0
            "mlp_head_width": self.mlp_head_width,
            "batch_size": self.batch_size,
        }
        if fine_tune == "fullfreeze":
            space.pop("backbone_lr")
        return space