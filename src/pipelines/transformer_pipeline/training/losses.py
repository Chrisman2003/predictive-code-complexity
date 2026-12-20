import torch
import torch.nn as nn
import torch.nn.functional as F


class CoralOrdinalLoss(nn.Module):
    """
    Computes the loss for the CORAL ordinal regression framework. This loss function treats ordinal classification as a series of K-1 independent binary classification tasks.
    It computes the binary cross-entropy (BCE) between the rank-consistent logits and the extended binary ordinal labels, summing the errors across the K-1 thresholds for 
    each sample, and then averaging that total error across the batch.
    """
    def __init__(self):
        super().__init__()

    def forward(self, logits: torch.Tensor, ordinal_labels: torch.Tensor) -> torch.Tensor:
        """Calculates the batch-averaged CORAL loss.

        Args:
            logits (torch.Tensor): The raw, unnormalized predictions from the CORAL head of shape (batch_size, num_classes - 1).
            ordinal_labels (torch.Tensor): The extended binary representation of the true ranks, matching the shape (batch_size, num_classes - 1). 
                For example, a true rank of 2 in a 5-class system should be represented as [1, 1, 0, 0].

        Returns:
            torch.Tensor: A scalar tensor representing the computed loss for the batch.
        """
        loss = F.binary_cross_entropy_with_logits(logits, ordinal_labels, reduction="sum")
        return loss / logits.size(0)


class RegressionLoss(nn.Module):
    """Computes configurable continuous regression loss (Huber, MSE, or MAE)."""
    def __init__(self, loss_type="huber", huber_delta=1.0):
        super().__init__()
        loss_map = {
            "huber": nn.HuberLoss(delta=huber_delta),
            "mse": nn.MSELoss(),
            "mae": nn.L1Loss(),
        }
        if loss_type not in loss_map:
            raise ValueError(f"Unsupported regression loss: {loss_type}")
        self.loss_type = loss_type
        self.loss_fn = loss_map[loss_type]

    def forward(self, preds, targets):
        """Calculates the batch regression loss between scalar predictions and targets.

        Args:
            preds: Predicted scalar tensor of shape (batch_size, 1) or (batch_size,).
            targets: Ground-truth scalar target tensor of shape (batch_size,).

        Returns:
            Scalar tensor representing the batch-averaged regression loss.
        """
        preds = preds.squeeze(-1)  # Align (B, 1) to (B,) to prevent silent (B, B) broadcasting
        targets = targets.to(dtype=preds.dtype)
        return self.loss_fn(preds, targets)


def build_loss_fn(train_cfg):
    """Instantiates the loss module matching the configured output head.

    Args:
        train_cfg: Training configuration specifying head type and regression loss options.

    Returns:
        Instantiated PyTorch loss module for ordinal or regression training.

    Raises:
        ValueError: If `train_cfg.head_type` is not supported.
    """
    if train_cfg.head_type == "coral":
        return CoralOrdinalLoss()
    if train_cfg.head_type == "regression":
        return RegressionLoss(
            loss_type=train_cfg.regression_loss,
            huber_delta=train_cfg.huber_delta,
        )
    raise ValueError(f"Unsupported head_type: {train_cfg.head_type}")
