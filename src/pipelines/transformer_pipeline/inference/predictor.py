from typing import Dict, List, Optional
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import PretrainedConfig, PreTrainedTokenizerBase
from src.pipelines.transformer_pipeline.config import INTERVAL_COVERAGE, ModelConfig, TrainingConfig
from src.pipelines.transformer_pipeline.dataset.collation import OrdinalDataCollator
from src.pipelines.transformer_pipeline.dataset.dataset import build_tokenizer, make_dataset
from src.pipelines.transformer_pipeline.inference.intervals import calibrated_margin, fixed_interval, interval_scores
from src.pipelines.transformer_pipeline.models.architecture import TransformerArchitecture
from src.pipelines.transformer_pipeline.models.checkpoint import load_calibration, load_weights
from src.pipelines.transformer_pipeline.models.heads import invert_targets
from src.validation.metrics import bootstrap_interval, compute_metrics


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


def snap_to_scale(value, scale):
    """Snaps a continuous prediction to the nearest value on a sorted story-point scale.

    Ties resolve to the lower scale value because `scale` is sorted in ascending order.

    Args:
        value (float): Continuous predicted story-point value.
        scale (List[float]): Sorted list of allowed story-point scale values.

    Returns:
        float: The closest value from `scale`.
    """
    return min(scale, key=lambda x: abs(x - value))


def predict(
    model: TransformerArchitecture,
    user_stories: List[str],
    model_cfg: ModelConfig,
    tokenizer: Optional[PreTrainedTokenizerBase] = None,
    batch_size: int = 32,
    return_raw: bool = False,
):
    """Predicts story point values on the configured scale for a list of user stories.

    For ordinal ('coral') heads, converts threshold logits into ranks and maps them onto the
    sorted scale. For continuous ('regression') heads, inverts any target transform and snaps
    each raw float prediction to the nearest value on the sorted scale.

    Args:
        model (TransformerArchitecture): Trained or loaded transformer model.
        user_stories (List[str]): Raw user story or Jira ticket descriptions.
        model_cfg (ModelConfig): Model configuration supplying model_name, scale, and max_length.
        tokenizer (Optional[PreTrainedTokenizerBase], optional): Pre-built tokenizer to reuse.
        batch_size (int, optional): Batch size for inference. Defaults to 32.
        return_raw (bool, optional): When True, returns `(raw_preds, snapped_preds)` where
            `raw_preds` is the unsnapped float list for regression heads (or None for CORAL).

    Returns:
        List[float] or Tuple[Optional[List[float]], List[float]]: Snapped story point predictions,
            or `(raw_preds, snapped_preds)` when `return_raw=True`.
    """
    outputs = predict_logits(model, user_stories, model_cfg, tokenizer=tokenizer, batch_size=batch_size)
    scale = sorted(model_cfg.scale)
    if getattr(model, "head_type", "coral") == "regression":
        raw_preds = invert_targets(outputs.squeeze(-1), getattr(model, "target_transform", "none")).tolist()
        snapped = [snap_to_scale(v, scale) for v in raw_preds]
        return (raw_preds, snapped) if return_raw else snapped
    ranks = (torch.sigmoid(outputs) > 0.5).sum(dim=1).tolist()
    snapped = [scale[min(r, len(scale) - 1)] for r in ranks]
    return (None, snapped) if return_raw else snapped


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
        self.calibration_scores = None # Set by calibrate() or from_checkpoint(); needed for prediction intervals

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
        predictor = cls(
            model=model,
            model_cfg=loaded_model_cfg,
            tokenizer=tok,
            train_cfg=loaded_train_cfg,
        )
        predictor.calibration_scores = load_calibration(load_path)
        return predictor

    def predict_logits(self, user_stories: List[str], batch_size: int = 32) -> torch.Tensor:
        """Generates raw True CORAL logits for the provided stories."""
        return predict_logits(
            model=self.model,
            user_stories=user_stories,
            model_cfg=self.model_cfg,
            tokenizer=self.tokenizer,
            batch_size=batch_size,
        )

    def predict(self, user_stories: List[str], batch_size: int = 32, return_raw: bool = False):
        """Predicts discrete story points on the configured scale."""
        return predict(
            model=self.model,
            user_stories=user_stories,
            model_cfg=self.model_cfg,
            tokenizer=self.tokenizer,
            batch_size=batch_size,
            return_raw=return_raw,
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

    def _score_scale(self, stories):
        """Scores how poorly every scale value fits each story, see interval_scores()."""
        return interval_scores(self.predict_logits(stories), self.scale, self.model.head_type, self.model.target_transform)

    def _to_ranks(self, points):
        """Maps story points to the position of the nearest value on the scale."""
        return [self.scale.index(snap_to_scale(p, self.scale)) for p in points]

    def calibrate(self, stories, points):
        """Measures the model's errors on held-out stories, which determines the width of its prediction intervals.

        Args:
            stories: Story texts the model was not trained on, normally the validation set.
            points: True story points.
        """
        scores = self._score_scale(stories)
        self.calibration_scores = scores[torch.arange(len(stories)), self._to_ranks(points)].tolist()

    def predict_interval(self, stories, coverage=INTERVAL_COVERAGE):
        """Predicts the range of plausible story points for every story.

        On average over many stories similar to the calibration set, the range contains the true points (rounded
        to the scale) with the requested probability. This does not hold for every story size separately.

        Args:
            stories: Story texts.
            coverage: Probability that the range contains the true points.

        Returns:
            List of (lowest, highest) scale values. The predicted value always lies inside.
        """
        plausible = self._score_scale(stories) <= calibrated_margin(self.calibration_scores, coverage)
        intervals = []
        for row, rank in zip(plausible.tolist(), self._to_ranks(self.predict(stories))):
            ranks = [i for i, inside in enumerate(row) if inside] + [rank]
            intervals.append((self.scale[min(ranks)], self.scale[max(ranks)]))
        return intervals

    def evaluate_intervals(self, stories, points, train_points=None, coverage=INTERVAL_COVERAGE):
        """Checks on labelled stories how often the prediction intervals are right and how wide they are.

        Args:
            stories: Story texts used neither for training nor for calibration.
            points: True story points.
            train_points: Optional training labels. Adds the narrowest fixed range that ignores the text as a reference.
            coverage: Requested coverage of the intervals.

        Returns:
            Dictionary with the coverage in percent, its 95% confidence interval and the mean width in scale values.
        """
        true_ranks = np.array(self._to_ranks(points))

        def measure(low, high):
            covered = 100.0 * ((low <= true_ranks) & (true_ranks <= high))
            return covered, float(np.mean(high - low + 1))

        intervals = self.predict_interval(stories, coverage)
        covered, width = measure(np.array(self._to_ranks([low for low, _ in intervals])), np.array(self._to_ranks([high for _, high in intervals])))
        out = {
            "interval_target_pct": 100.0 * coverage,
            "interval_coverage_pct": float(covered.mean()),
            "interval_coverage_ci": bootstrap_interval(np.mean, covered),
            "interval_width": width,
            "interval_max_width": len(self.scale),
        }
        if train_points:
            low, high = fixed_interval(self._to_ranks(train_points), coverage)
            covered, width = measure(low, high)
            out.update({"fixed_interval": [self.scale[low], self.scale[high]], "fixed_interval_coverage_pct": float(covered.mean()), "fixed_interval_width": width})
        return out
