from dataclasses import dataclass, asdict
from typing import Optional

@dataclass
class ModelConfig:
    """Immutable properties fixed by the specific dataset and task."""
    # Model Context
    model_name: str = "microsoft/codebert-base"
    max_length: int = 512 # Sequence length
    num_classes: int = 7
    
    # Execution Context
    seed: int = 42
    run_dir: Optional[str] = None
    resume_path: Optional[str] = None

@dataclass
class TrainingConfig:
    """All tunable hyperparameters and execution configurations."""
    # Structural Hyperparameters
    pooling: str = "self-attentive"
    mlp_head_width: int = 256
    activation_fn: str = "gelu"
    dropout_prob: float = 0.2
    
    # Optimization Hyperparameters
    batch_size: int = 16
    epochs: int = 20
    patience: int = 8
    freeze_epochs: int = 1
    warmup_ratio: float = 0.1
    backbone_lr: float = 3e-5
    head_lr: float = 1e-3
    llrd_factor: float = 0.9
    weight_decay: float = 0.01
    
    # Freezing Strategy Hyperparameters
    strategy: str = "fullfreeze"
    unfreeze_layers_from: int = 8
    
