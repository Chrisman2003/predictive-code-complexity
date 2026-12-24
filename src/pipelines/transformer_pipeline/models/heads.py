import torch
import torch.nn as nn


class CoralHead(nn.Module):
    """
    Implements the Consistent Rank Logits (CORAL) classification head for ordinal classification. Utilizes a single shared weight vector to produce a scalar score for each 
    sample, which is then added to K-1 independent, monotonically decreasing bias thresholds.
    """
    def __init__(self, in_dim: int, num_classes: int):
        super().__init__()
        self.score = nn.Linear(in_dim, 1, bias=False)
        self.bias = nn.Parameter(torch.linspace(1.0, -1.0, num_classes - 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Executes the forward pass to compute ordinal logits.

        Adds the shared scalar score for each sample to the sequence of learnable threshold biases. 

        Args:
            x (torch.Tensor): The input feature tensor of shape (batch_size, in_dim).

        Returns:
            torch.Tensor: The rank-consistent logits of shape (batch_size, num_classes - 1). These are typically passed through a sigmoid activation downstream to represent 
                cumulative probabilities.
        """
        return self.score(x) + self.bias  # (batch, K-1)


class RegressionHead(nn.Module):
    """Linear projection head producing a single continuous scalar prediction per sample."""
    def __init__(self, in_dim):
        super().__init__()
        self.proj = nn.Linear(in_dim, 1)

    def forward(self, x):
        """Projects pooled sequence features to a continuous scalar prediction.

        Args:
            x: Pooled feature tensor of shape (batch_size, in_dim).

        Returns:
            Continuous prediction tensor of shape (batch_size, 1).
        """
        return self.proj(x)


def transform_targets(targets, mode):
    """Applies an optional mathematical transform to continuous regression targets.

    Args:
        targets: Tensor of raw ground-truth target values.
        mode: Target transform mode ('none' or 'log1p').

    Returns:
        Transformed target tensor matching the input shape.

    Raises:
        ValueError: If 'log1p' is requested with negative values or the mode is unsupported.
    """
    if mode == "none":
        return targets
    if mode == "log1p":
        if (targets < 0).any():
            raise ValueError("log1p target transform requires non-negative targets.")
        return torch.log1p(targets)
    raise ValueError(f"Unsupported target_transform: {mode}")


def invert_targets(preds, mode):
    """Inverts the configured regression target transform back to raw point scale.

    Args:
        preds: Tensor of predicted values in transformed target space.
        mode: Target transform mode ('none' or 'log1p').

    Returns:
        Predictions mapped back to the original target scale.

    Raises:
        ValueError: If the transform mode is unsupported.
    """
    if mode == "none":
        return preds
    if mode == "log1p":
        return torch.expm1(preds.clamp(max=20.0))  # Cap exponent input to prevent float32 overflow
    raise ValueError(f"Unsupported target_transform: {mode}")


def build_mlp_head(in_dim, width, activation_fn, dropout_prob, num_classes, head_type="coral", depth=0):
    """Constructs the prediction head with a configurable number of hidden layers.

    Every hidden layer consists of a linear projection, layer normalization, activation and dropout. They are followed by either a rank-consistent CORAL classification layer
    or a continuous linear regression layer. Without hidden layers, only dropout is applied to the pooled embedding before the output layer.

    Args:
        in_dim: Dimensionality of the pooled sequence embedding.
        width: Width of every hidden layer (unused when depth is 0).
        activation_fn: Name of the activation function ('relu', 'gelu', or 'silu').
        dropout_prob: Dropout probability applied after every hidden layer.
        num_classes: Total number of discrete ordinal classes (used when head_type='coral').
        head_type: Output head variant ('coral' or 'regression'). Defaults to 'coral'.
        depth: Number of hidden layers. Defaults to 0.

    Returns:
        A sequential PyTorch module mapping pooled embeddings to head outputs.

    Raises:
        ValueError: If `head_type` is not supported or `depth` is negative.
    """
    if depth < 0:
        raise ValueError(f"mlp_head_depth must be 0 or larger, got {depth}")
    activations = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}

    out_dim = width if depth > 0 else in_dim
    if head_type == "coral":
        output_layer = CoralHead(out_dim, num_classes)
    elif head_type == "regression":
        output_layer = RegressionHead(out_dim)
    else:
        raise ValueError(f"Unsupported head_type: {head_type}")

    if depth == 0:
        return nn.Sequential(nn.Dropout(dropout_prob), output_layer)
    layers = []
    for i in range(depth):
        layers += [nn.Linear(in_dim if i == 0 else width, width), nn.LayerNorm(width), activations[activation_fn](), nn.Dropout(dropout_prob)]
    return nn.Sequential(*layers, output_layer)
