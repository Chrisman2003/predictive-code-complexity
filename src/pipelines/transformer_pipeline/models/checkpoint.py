import os
from dataclasses import asdict
from typing import Optional, Tuple
import torch
from transformers import PretrainedConfig
from src.pipelines.transformer_pipeline.config import ModelConfig, TrainingConfig
from src.pipelines.transformer_pipeline.models.adapters import is_adapter_fine_tune
from src.pipelines.transformer_pipeline.models.architecture import TransformerArchitecture


CHECKPOINT_VERSION = 3  # 1 = old Linear(K-1) head; 2 = CORAL head + config-carrying checkpoint; 3 = composed SequencePooler
LEGACY_HEAD_DEPTH = 1  # Checkpoints saved before mlp_head_depth existed always have one hidden layer


def save_weights(
    model: TransformerArchitecture,
    save_path: str,
    model_cfg: ModelConfig,
    train_cfg: TrainingConfig,
    state_dict=None,
) -> None:
    """Serializes the trained model weights and architectural configuration to disk.

    Saves a self-contained PyTorch checkpoint containing the model's state dictionary, structural
    initialization configs, base Hugging Face identifier, sorted ordinal point scaling array,
    and maximum sequence length constraints. This ensures the complete neural network and text
    pipeline can be reconstructed for inference without relying on external configuration files.
    LoRA / QLoRA runs store only adapters, pooler and head; the frozen backbone is reloaded from
    Hugging Face on restore.

    Args:
        model (TransformerArchitecture): Trained model instance whose weights will be serialized.
        save_path (str): Destination file path where the PyTorch checkpoint will be saved
            (e.g., 'binaries/story_point_model.pt').
        model_cfg (ModelConfig): Model configuration dataclass used during training.
        train_cfg (TrainingConfig): Training hyperparameter configuration dataclass used during training.
        state_dict: Optional pre-gathered CPU state dictionary (used for distributed FSDP2/DDP saves).

    Raises:
        ValueError: If `model` is None and no `state_dict` is supplied.
    """
    if model is None and state_dict is None:
        raise ValueError("No model trained to save.")
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    weights = state_dict if state_dict is not None else model.trim_state_dict(model.state_dict())
    checkpoint = {
        "version": CHECKPOINT_VERSION,
        "model_state_dict": weights,
        "model_cfg": asdict(model_cfg),
        "train_cfg": asdict(train_cfg),
        "model_name": model_cfg.model_name,
        "scale": sorted(model_cfg.scale),
        "max_length": model_cfg.max_length,
    }
    torch.save(checkpoint, save_path)
    print(f"[+] Model weights saved successfully to {save_path}")


def _upgrade_train_cfg(saved_train_cfg):
    """Translates a training configuration saved by an older version to the current field names.

    Args:
        saved_train_cfg: Dictionary read from a checkpoint, empty if none was stored.

    Returns:
        New dictionary that is accepted by TrainingConfig.
    """
    train_cfg = dict(saved_train_cfg)
    for legacy_key in ("strategy", "fine_tuning"): # Checkpoints saved before the fine_tune rename
        if legacy_key in train_cfg:
            train_cfg.setdefault("fine_tune", train_cfg.pop(legacy_key))
    if train_cfg:
        train_cfg.setdefault("mlp_head_depth", LEGACY_HEAD_DEPTH)
    return train_cfg


def load_resume_config(path):
    """Reads the configurations stored in a rolling resume checkpoint or a saved best model.

    Lets another run reuse the exact hyperparameters of the original one, including tuned ones.

    Args:
        path: Filesystem path to a checkpoint_latest or best_model file.

    Returns:
        Tuple of (model_cfg, train_cfg) dictionaries. Both are empty for checkpoints written before
        configurations were stored. Run-specific paths are left out.
    """
    checkpoint = torch.load(path, map_location="cpu", mmap=True) # mmap: only the configs are read, not the weights
    model_cfg = {k: v for k, v in checkpoint.get("model_cfg", {}).items() if k not in ("run_dir", "resume_path")}
    return model_cfg, _upgrade_train_cfg(checkpoint.get("train_cfg", {}))


def load_weights(
    load_path: str,
    device: Optional[str] = None,
    model_config: Optional[PretrainedConfig] = None,
) -> Tuple[TransformerArchitecture, ModelConfig, TrainingConfig]:
    """Restores the trained model architecture, learned weights, and configurations from disk.

    Reads the specified PyTorch checkpoint and validates its version to ensure compatibility with
    the current True CORAL codebase. Reconstructs the `ModelConfig`, `TrainingConfig`, and
    `TransformerArchitecture`, loads the parameter state dictionary, moves the model to `device`,
    and puts it in evaluation mode. Adapter checkpoints (LoRA / QLoRA) first reload the pretrained
    (and for QLoRA re-quantized) backbone, then apply the saved adapters and head on top.

    Args:
        load_path (str): File path to the saved PyTorch checkpoint.
        device (Optional[str], optional): Target hardware device ('cpu', 'cuda', etc.). Defaults
            to 'cuda' if available, otherwise 'cpu'.
        model_config (Optional[PretrainedConfig], optional): Optional Hugging Face backbone config
            to bypass network lookup (useful for offline tests). Defaults to None.

    Returns:
        Tuple[TransformerArchitecture, ModelConfig, TrainingConfig]: The restored model in eval mode,
            along with the reconstructed `ModelConfig` and `TrainingConfig`.

    Raises:
        FileNotFoundError: If the specified checkpoint file does not exist at `load_path`.
        ValueError: If the checkpoint version does not match `CHECKPOINT_VERSION`.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if not os.path.exists(load_path):
        raise FileNotFoundError(f"Weight file not found at {load_path}")

    checkpoint = torch.load(load_path, map_location=device)
    if checkpoint.get("version") != CHECKPOINT_VERSION:
        raise ValueError(
            f"{load_path} was saved by an older incompatible version (checkpoint version "
            f"{checkpoint.get('version', 1)}) and cannot be loaded. Retrain to produce a version "
            f"{CHECKPOINT_VERSION} checkpoint."
        )

    saved_model_cfg_dict = dict(checkpoint.get("model_cfg", {}))
    saved_train_cfg_dict = _upgrade_train_cfg(checkpoint.get("train_cfg", {}))

    if "model_name" in checkpoint:
        saved_model_cfg_dict["model_name"] = checkpoint["model_name"]
    if "scale" in checkpoint:
        saved_model_cfg_dict["scale"] = sorted(checkpoint["scale"])
    if "max_length" in checkpoint:
        saved_model_cfg_dict["max_length"] = checkpoint["max_length"]

    loaded_model_cfg = ModelConfig(**saved_model_cfg_dict)
    loaded_train_cfg = TrainingConfig(**saved_train_cfg_dict)

    adapters = is_adapter_fine_tune(loaded_train_cfg.fine_tune) # Adapter checkpoints lack the backbone weights
    model = TransformerArchitecture(
        model_cfg=loaded_model_cfg,
        train_cfg=loaded_train_cfg,
        pretrained=adapters,
        config=model_config,
    )
    result = model.load_state_dict(checkpoint["model_state_dict"], strict=not adapters)
    if result.unexpected_keys: # Non-strict adapter loads must still match every saved weight
        raise ValueError(f"{load_path} holds {len(result.unexpected_keys)} weights this model does not have, e.g. {result.unexpected_keys[0]}")
    model.to(device)
    model.eval()
    print(f"[+] Model weights loaded successfully from {load_path}")
    return model, loaded_model_cfg, loaded_train_cfg


def save_calibration(path, calibration_scores):
    """Adds the validation scores needed for prediction intervals to a saved checkpoint.

    Args:
        path: Filesystem path to a best_model file, which is replaced atomically.
        calibration_scores: List with one score per validation story.
    """
    checkpoint = torch.load(path, map_location="cpu")
    checkpoint["calibration_scores"] = calibration_scores
    torch.save(checkpoint, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_calibration(path):
    """Reads the validation scores for prediction intervals, or None if the checkpoint has none."""
    return torch.load(path, map_location="cpu", mmap=True).get("calibration_scores")
