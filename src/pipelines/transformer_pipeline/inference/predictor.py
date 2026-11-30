from typing import Dict, List, Optional
import torch
from torch.utils.data import DataLoader
from transformers import PretrainedConfig, PreTrainedTokenizerBase
from src.pipelines.transformer_pipeline.config import ModelConfig, TrainingConfig
from src.pipelines.transformer_pipeline.dataset.collation import OrdinalDataCollator
from src.pipelines.transformer_pipeline.dataset.dataset import build_tokenizer, make_dataset
from src.pipelines.transformer_pipeline.models.architecture import TransformerArchitecture
from src.pipelines.transformer_pipeline.models.checkpoint import load_weights
from src.pipelines.transformer_pipeline.models.heads import invert_targets
from src.validation.metrics import compute_metrics


def predict_logits(
    model: TransformerArchitecture,
    user_stories: List[str],
    model_cfg: ModelConfig,
    tokenizer: Optional[PreTrainedTokenizerBase] = None,
    batch_size: int = 32,
) -> torch.Tensor:
    """Executes a forward pass over the provided stories to generate raw CORAL logits.

    Args:
        model (TransformerArchitecture): Trained or loaded transformer model.
        user_stories (List[str]): Raw text strings representing user stories.
        model_cfg (ModelConfig): Model configuration supplying model_name, scale, and max_length.
        tokenizer (Optional[PreTrainedTokenizerBase], optional): Pre-built tokenizer to reuse.
            Built from `model_cfg.model_name` when omitted.
        batch_size (int, optional): Number of stories processed per batch. Defaults to 32.

    Returns:
        torch.Tensor: 2D tensor of shape `(len(user_stories), len(scale) - 1)` containing raw
            unnormalized True CORAL logits across the ordinal thresholds.

    Raises:
        ValueError: If `model` is None.
    """
    if model is None:
        raise ValueError("Model is not loaded or trained. Train a model or load weights first.")
    model.eval()
    scale = sorted(model_cfg.scale)
    tok = tokenizer if tokenizer is not None else build_tokenizer(model_cfg.model_name)
    ds = make_dataset(user_stories, None, model_cfg, tokenizer=tok)

    collate = OrdinalDataCollator(tokenizer=tok)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)

    device = next(model.parameters()).device
    chunks = []
    with torch.no_grad():
        for batch in loader:
            logits = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
            )
            chunks.append(logits.cpu())

    out_dim = 1 if getattr(model, "head_type", "coral") == "regression" else len(scale) - 1
    return torch.cat(chunks) if chunks else torch.empty(0, out_dim)


def predict(
    model: TransformerArchitecture,
    user_stories: List[str],
    model_cfg: ModelConfig,
    tokenizer: Optional[PreTrainedTokenizerBase] = None,
    batch_size: int = 32,
) -> List[float]:
    """Predicts story point values for a list of user stories.

    Applies a sigmoid activation to raw CORAL logits, counts binary threshold crossings (> 0.5)
    to determine each story's ordinal rank, and maps ranks back to the sorted story point scale
    (e.g., Fibonacci).

    Args:
        model (TransformerArchitecture): Trained or loaded transformer model.
        user_stories (List[str]): Raw user story or Jira ticket descriptions.
        model_cfg (ModelConfig): Model configuration supplying model_name, scale, and max_length.
        tokenizer (Optional[PreTrainedTokenizerBase], optional): Pre-built tokenizer to reuse.
        batch_size (int, optional): Batch size for inference. Defaults to 32.

    Returns:
        List[float]: Predicted story point values corresponding to `user_stories`.
    """
    outputs = predict_logits(model, user_stories, model_cfg, tokenizer=tokenizer, batch_size=batch_size)
    if getattr(model, "head_type", "coral") == "regression":
        return invert_targets(outputs.squeeze(-1), getattr(model, "target_transform", "none")).tolist()
    scale = sorted(model_cfg.scale)
    ranks = (torch.sigmoid(outputs) > 0.5).sum(dim=1).tolist()
    return [scale[min(r, len(scale) - 1)] for r in ranks]


def predict_proba(
    model: TransformerArchitecture,
    user_stories: List[str],
    model_cfg: ModelConfig,
    tokenizer: Optional[PreTrainedTokenizerBase] = None,
    batch_size: int = 32,
) -> List[List[float]]:
    """Computes cumulative threshold probabilities P(y > scale[k]) for k = 0..K-2 per story.

    Args:
        model (TransformerArchitecture): Trained or loaded transformer model.
        user_stories (List[str]): Raw user story descriptions.
        model_cfg (ModelConfig): Model configuration supplying model_name, scale, and max_length.
        tokenizer (Optional[PreTrainedTokenizerBase], optional): Pre-built tokenizer to reuse.
        batch_size (int, optional): Batch size for inference. Defaults to 32.

    Returns:
        List[List[float]]: Per-story cumulative probabilities for uncertainty and interpretability.
    """
    if getattr(model, "head_type", "coral") == "regression":
        raise ValueError("predict_proba() is only supported for ordinal ('coral') heads, not 'regression'.")
    logits = predict_logits(model, user_stories, model_cfg, tokenizer=tokenizer, batch_size=batch_size)
    return torch.sigmoid(logits).tolist()


def evaluate(
    model: TransformerArchitecture,
    stories: List[str],
    points: List[float],
    model_cfg: ModelConfig,
    tokenizer: Optional[PreTrainedTokenizerBase] = None,
    train_points: Optional[List[float]] = None,
    batch_size: int = 32,
) -> Dict[str, float]:
    """Computes evaluation metrics in raw story points.

    Pass `train_points` to additionally compute median/mean baselines, Standardized Accuracy (SA),
    and percentage improvement over the median baseline.
    """
    preds = predict(model, stories, model_cfg, tokenizer=tokenizer, batch_size=batch_size)
    return compute_metrics(points, preds, reference_points=train_points)


class TransformerPredictor:
    """Plug-and-play inference and evaluation wrapper for a trained TransformerArchitecture.

    Can be constructed either from an in-memory trained model (`TransformerPredictor(model, model_cfg)`)
    or directly from a versioned checkpoint on disk (`TransformerPredictor.from_checkpoint(path)`).
    """

    def __init__(
        self,
        model: TransformerArchitecture,
        model_cfg: ModelConfig,
        tokenizer: Optional[PreTrainedTokenizerBase] = None,
        train_cfg: Optional[TrainingConfig] = None,
    ):
        self.model = model
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.model_name = model_cfg.model_name
        self.scale = sorted(model_cfg.scale)
        self.max_length = model_cfg.max_length
        self.tokenizer = tokenizer if tokenizer is not None else build_tokenizer(self.model_name)

    @classmethod
    def from_checkpoint(
        cls,
        load_path: str,
        device: Optional[str] = None,
        tokenizer: Optional[PreTrainedTokenizerBase] = None,
        model_config: Optional[PretrainedConfig] = None,
    ) -> "TransformerPredictor":
        """Restores a predictor directly from a saved versioned checkpoint.

        The tokenizer automatically follows the checkpoint's saved `model_name` unless an explicit
        `tokenizer` is injected.

        Args:
            load_path (str): File path to the saved PyTorch checkpoint.
            device (Optional[str], optional): Target device ('cuda', 'cpu', etc.). Defaults to auto.
            tokenizer (Optional[PreTrainedTokenizerBase], optional): Optional pre-built tokenizer.
            model_config (Optional[PretrainedConfig], optional): Optional backbone config override.

        Returns:
            TransformerPredictor: Ready-to-use predictor with restored weights and tokenizer.
        """
        model, loaded_model_cfg, loaded_train_cfg = load_weights(
            load_path=load_path,
            device=device,
            model_config=model_config,
        )
        tok = tokenizer if tokenizer is not None else build_tokenizer(loaded_model_cfg.model_name)
        return cls(
            model=model,
            model_cfg=loaded_model_cfg,
            tokenizer=tok,
            train_cfg=loaded_train_cfg,
        )

    def predict_logits(self, user_stories: List[str], batch_size: int = 32) -> torch.Tensor:
        """Generates raw True CORAL logits for the provided stories."""
        return predict_logits(
            model=self.model,
            user_stories=user_stories,
            model_cfg=self.model_cfg,
            tokenizer=self.tokenizer,
            batch_size=batch_size,
        )

    def predict(self, user_stories: List[str], batch_size: int = 32) -> List[float]:
        """Predicts discrete story points on the configured scale."""
        return predict(
            model=self.model,
            user_stories=user_stories,
            model_cfg=self.model_cfg,
            tokenizer=self.tokenizer,
            batch_size=batch_size,
        )

    def predict_proba(self, user_stories: List[str], batch_size: int = 32) -> List[List[float]]:
        """Computes cumulative ordinal probabilities P(y > scale[k]) per story."""
        return predict_proba(
            model=self.model,
            user_stories=user_stories,
            model_cfg=self.model_cfg,
            tokenizer=self.tokenizer,
            batch_size=batch_size,
        )

    def evaluate(
        self,
        stories: List[str],
        points: List[float],
        train_points: Optional[List[float]] = None,
        batch_size: int = 32,
    ) -> Dict[str, float]:
        """Computes evaluation metrics in raw story points; pass `train_points` for baselines/SA."""
        return evaluate(
            model=self.model,
            stories=stories,
            points=points,
            model_cfg=self.model_cfg,
            tokenizer=self.tokenizer,
            train_points=train_points,
            batch_size=batch_size,
        )
