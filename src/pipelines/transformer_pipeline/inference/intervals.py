import math
import torch
from src.pipelines.transformer_pipeline.models.heads import transform_targets


def interval_scores(outputs, scale, head_type, target_transform):
    """Scores how poorly every value of the story-point scale fits the model output (0 = best fit).

    Regression heads use the distance between output and scale value in the space the model was trained in, so
    with log1p larger estimates get wider intervals. CORAL heads use how far the value lies in the tail of the
    predicted distribution, so uncertain stories get wider intervals.

    Args:
        outputs: Head outputs of shape (stories, 1) for regression or (stories, scale values - 1) for CORAL.
        scale: Sorted list of story-point values.
        head_type: Output head variant ('coral' or 'regression').
        target_transform: Target transform of the regression head.

    Returns:
        Tensor of shape (stories, scale values).
    """
    outputs = outputs.float()
    if head_type == "regression":
        return (outputs - transform_targets(torch.tensor(scale), target_transform)).abs()
    cumulative = 1.0 - torch.sigmoid(outputs) # P(points <= value) for all but the largest value
    edge = torch.ones(len(outputs), 1)
    below, up_to = torch.cat([0.0 * edge, cumulative], dim=1), torch.cat([cumulative, edge], dim=1)
    return torch.maximum(below - 0.5, 0.5 - up_to).clamp(min=0.0)


def calibrated_margin(calibration_scores, coverage):
    """Largest score a scale value may have to be part of the interval (split conformal prediction).

    Args:
        calibration_scores: Scores of the true story points on stories the model was not trained on.
        coverage: Share of new stories whose true points the interval should contain.

    Returns:
        Score threshold, infinite if there are too few calibration stories for the coverage.
    """
    position = math.ceil((len(calibration_scores) + 1) * coverage)
    return sorted(calibration_scores)[position - 1] if position <= len(calibration_scores) else math.inf


def fixed_interval(ranks, coverage):
    """Narrowest range of neighbouring scale values that contains the requested share of the given stories.

    It ignores the text of a story and is the reference that prediction intervals have to beat.

    Args:
        ranks: Positions of the true story points on the scale, one per story.
        coverage: Share of the stories the range has to contain.

    Returns:
        Tuple with the first and last position on the scale.
    """
    candidates = [(low, high) for low in set(ranks) for high in set(ranks) if low <= high]
    share = {(low, high): sum(low <= r <= high for r in ranks) / len(ranks) for low, high in candidates}
    valid = [c for c in candidates if share[c] >= coverage]
    return min(valid, key=lambda c: (c[1] - c[0], -share[c]))
