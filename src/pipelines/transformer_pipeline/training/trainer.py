import glob
import math
import os
import random
import time
from dataclasses import asdict
import numpy as np
import torch
from typing import Any, Dict, List, Optional, Tuple
from torch.utils.data import DataLoader
from transformers import PretrainedConfig, PreTrainedTokenizerBase
from tqdm.auto import tqdm
from src.pipelines.transformer_pipeline.analytics.plotting import save_training_plots
from src.pipelines.transformer_pipeline.analytics.reporting import default_run_dir, write_run_config, write_test_tables
from src.pipelines.transformer_pipeline.dataset.collation import OrdinalDataCollator
from src.pipelines.transformer_pipeline.dataset.dataset import build_tokenizer, make_dataset
from src.pipelines.transformer_pipeline.inference.predictor import TransformerPredictor
from src.pipelines.transformer_pipeline.models.architecture import TransformerArchitecture
from src.pipelines.transformer_pipeline.models.checkpoint import save_calibration, save_weights
from src.pipelines.transformer_pipeline.models.heads import transform_targets, invert_targets
from src.pipelines.transformer_pipeline.training.losses import build_loss_fn
from src.pipelines.transformer_pipeline.training.distributed import DistributedContext, setup_distributed, barrier, all_reduce_sum, gather_tensor, gather_objects, broadcast_object, wrap_model, unwrap_model, build_distributed_samplers, get_full_model_state_dict, get_full_state_dicts, load_full_model_state_dict, load_full_checkpoint
from src.pipelines.transformer_pipeline.config import ModelConfig, TrainingConfig, DistributedConfig


def _remove_latest_checkpoints(checkpoint_dir, keep_path=None):
    """Deletes rolling timestamped latest checkpoints in the checkpoint directory.

    Args:
        checkpoint_dir: Directory containing checkpoint files.
        keep_path: Optional path to preserve when replacing an older rolling checkpoint.
    """
    if not checkpoint_dir:
        return
    for path in glob.glob(os.path.join(checkpoint_dir, "checkpoint_latest*.pt")):
        if keep_path is not None and os.path.abspath(path) == os.path.abspath(keep_path):
            continue
        if os.path.exists(path):
            os.remove(path)


def _resolve_run_dir(model_cfg):
    """Determines the run output directory from explicit config, resume checkpoint, or default naming.

    Args:
        model_cfg: Model configuration carrying optional run_dir and resume_path fields.

    Returns:
        Filesystem path for the run's root output directory.
    """
    if model_cfg.run_dir:
        return model_cfg.run_dir
    if model_cfg.resume_path:
        parent = os.path.dirname(os.path.abspath(model_cfg.resume_path))
        return os.path.dirname(parent) if os.path.basename(parent) == "checkpoints" else parent
    return default_run_dir(model_cfg.model_name, model_cfg.seed)


class EarlyStopping:
    """Monitors validation loss to halt training when the model stops improving.

    Prevents overfitting by tracking the validation loss at each epoch. If the loss fails to decrease by a specified minimum amount over a defined number 
    of consecutive epochs, it triggers a flag to terminate training early.

    Attributes:
        patience (int): The number of consecutive epochs to wait for an improvement before stopping training.
        delta (float): The minimum absolute decrease in validation loss required to qualify as a valid improvement.
        counter (int): The current number of consecutive epochs without improvement.
        best_loss (float): The lowest validation loss observed so far.
        early_stop (bool): A flag indicating whether training should be halted.
    """
    def __init__(self, patience: int = 12, delta: float = 1e-4):
        self.patience = patience
        self.delta = delta
        self.counter = 0
        self.best_loss = float("inf")
        self.early_stop = False

    def check(self, val_loss: float) -> bool:
        """Evaluates the current validation loss against the historical best.

        If the current validation loss is lower than the best recorded loss (by at least `delta`), the best loss is updated and the patience counter resets. 
        Otherwise, the counter increments. If the counter reaches or exceeds `patience`, the early_stop flag is set to True.

        Args:
            val_loss (float): The calculated validation loss from the current epoch.

        Returns:
            bool: True if training should be halted immediately, False otherwise.
        """
        if val_loss < self.best_loss - self.delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop


class TransformerTrainer:
    """
    Two-phase trainer.
      Phase A (epochs < freeze_epochs): backbone frozen (and in eval mode), only the head trains.
      Phase B (epochs >= freeze_epochs): everything POTENTIALLY trains with LLRD param groups.
    
    The LR schedule is phase-aware: each phase gets its own warmup (warmup_ratio of the phase's steps); phase B then decays with a cosine over the steps that are actually 
    left. The best epoch (lowest validation MAE in story points) is restored into the model when training ends.
    IMPORTANT: Phase B is only relevant given that one does not select: fully freezing the backbone
    """
    def __init__(
        self, 
        model: torch.nn.Module, 
        train_loader: DataLoader, 
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        model_cfg: ModelConfig,
        train_cfg: TrainingConfig,
        device=None,
        dist_ctx=None,
        is_tuning_trial=False,
    ):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu") # Not a default argument: it would initialize CUDA on import, before the GPU selection
        self.dist_ctx = dist_ctx if dist_ctx is not None else DistributedContext(device=device)
        self.device = self.dist_ctx.device
        self.model = model if self.dist_ctx.is_distributed else model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.is_tuning_trial = is_tuning_trial
        self.run_dir = model_cfg.run_dir
        self.checkpoint_dir = os.path.join(model_cfg.run_dir, "checkpoints") if model_cfg.run_dir else None
        # Hyperparameters mapped from TrainingConfig
        self.epochs = train_cfg.epochs
        self.head_type = train_cfg.head_type
        self.target_transform = train_cfg.target_transform
        self.criterion = build_loss_fn(train_cfg)
        self.early_stopping = EarlyStopping(patience=train_cfg.patience)
        self.warmup_ratio = train_cfg.warmup_ratio
        self.freeze_epochs = train_cfg.freeze_epochs

        if self.checkpoint_dir and self.dist_ctx.is_main:
            os.makedirs(self.checkpoint_dir, exist_ok=True)
        barrier(self.dist_ctx)

        # For reporting MAE in story points, not ranks
        self.scale = list(getattr(val_loader.dataset, "scale", []) or [])
        # Defining Warmup steps: Transformers uniquely fragile at initialization
        self.steps_per_epoch = len(train_loader) # No. batches per epoch
        self.total_steps = self.steps_per_epoch * self.epochs
        self.frozen_steps = self.steps_per_epoch * min(self.freeze_epochs, self.epochs)
        self.current_step = 0

        for group in self.optimizer.param_groups:
            group.setdefault("initial_lr", group["lr"]) 

        # Best-epoch bookkeeping (attributes, so they survive resume_from_checkpoint)
        self.best_val_loss = float("inf")
        self.best_val_mae_points = float("inf")
        self.best_val_mae_rank = float("inf")
        self.best_epoch = -1
        self.history = []

    # -------------------------------------------------------------- schedule
    def _is_frozen_epoch(self, epoch: int) -> bool:
        """Determines whether the model's backbone should remain frozen for the given epoch.

        Args:
            epoch (int): The current 0-indexed training epoch.

        Returns:
            bool: True if the epoch falls within the initial freezing window, False otherwise.
        """
        return epoch < self.freeze_epochs # Boolean Flag: current epoch in window of temporarily frozen backbone

    def _lr_factor(self, step: int) -> float:
        """Calculates the learning rate multiplier for the specified training step.

        Computes a scaling factor between 0.0 and 1.0 based on a two-phase schedule. Phase A applies a linear warmup followed by a constant hold while the backbone is frozen. 
        Phase B initiates a secondary linear warmup upon unfreezing, followed by a cosine decay to 0.0 for the remainder of training.

        Args:
            step (int): The current 0-indexed global training step.

        Returns:
            float: The computed learning rate multiplier.
        """
        if step < self.frozen_steps:  # phase A: warmup, then hold
            warmup = max(1, int(self.warmup_ratio * self.frozen_steps))
            return min(1.0, (step + 1) / warmup)
        s = step - self.frozen_steps  # phase B: re-warmup, then cosine to 0
        phase_steps = max(1, self.total_steps - self.frozen_steps)
        warmup = max(1, int(self.warmup_ratio * phase_steps))
        if s < warmup:
            return (s + 1) / warmup
        progress = min(1.0, (s - warmup) / max(1, phase_steps - warmup))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    def _set_lr(self, step: int) -> None:
        """Applies the calculated learning rate multiplier to all optimizer parameter groups.

        Modifies the learning rate in-place for each parameter group by scaling its configured base rate. This must be called prior to the optimizer step to ensure the 
        initial update incorporates the exact warmup factor.

        Args:
            step (int): The current 0-indexed global training step.
        """        
        factor = self._lr_factor(step)
        for group in self.optimizer.param_groups:
            # Scale initial LR of every parameter in Network by "factor"
            group["lr"] = group["initial_lr"] * factor 

    def _lr_summary(self) -> Dict[str, float]:
        """Generates a snapshot of the current learning rates for telemetry logging.

        Extracts the active learning rate for the classification head and the highest active learning rate across all backbone parameter groups at the current time step.

        Returns:
            Dict[str, float]: A dictionary containing:
                - 'lr_head' (float): The current learning rate of the True CORAL classification head.
                - 'lr_bb' (float): The maximum current learning rate applied within the backbone layers.
        """
        head = [g["lr"] for g in self.optimizer.param_groups if str(g.get("name", "")).startswith("head")]
        backbone = [g["lr"] for g in self.optimizer.param_groups if not str(g.get("name", "")).startswith("head")]
        return {
            "lr_head": head[0] if head else self.optimizer.param_groups[0]["lr"],
            "lr_bb": max(backbone) if backbone else 0.0,
        }

    # ------------------------------------------------------------ evaluation
    def _compute_loss(self, outputs, batch):
        """Computes the training or validation loss for the active head type.

        Selects raw regression targets (applying any configured target transform) or binary
        ordinal labels depending on the configured head architecture.

        Args:
            outputs: Raw model output tensor for the current batch.
            batch: Collated batch dictionary containing target tensors.

        Returns:
            Scalar loss tensor for the batch.
        """
        if self.head_type == "regression":
            targets = transform_targets(batch["raw_point"].to(self.device), self.target_transform)
            return self.criterion(outputs, targets)
        labels = batch["ordinal_labels"].to(self.device)
        return self.criterion(outputs, labels)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        """Evaluates the model on a given dataset to compute loss and accuracy metrics.

        Executes a full forward pass over the provided DataLoader with gradient tracking disabled. It computes the True CORAL loss, converts predicted logits into ordinal 
        ranks, and calculates the Mean Absolute Error (MAE) for both the internal rank scale and the actual story points. It also computes the standard deviation of 
        predictions to detect potential mode collapse.

        Args:
            loader (DataLoader): The PyTorch DataLoader containing the evaluation 
                or test dataset batches.

        Returns:
            Dict[str, float]: A dictionary containing the evaluation metrics:
                - 'loss' (float): The average True CORAL loss across all samples.
                - 'mae_points' (float): The Mean Absolute Error in actual story points 
                  (or NaN if no scale is provided).
                - 'mae_rank' (float): The Mean Absolute Error in ordinal scale ranks.
                - 'pred_std' (float): The standard deviation of all predicted ranks 
                  (useful for identifying mode collapse where it approaches 0.0).
        """
        self.model.eval()
        if self.head_type == "regression":
            loss_sum, ae_pts, count = 0.0, 0.0, 0
            all_preds = []
            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                mask = batch["attention_mask"].to(self.device)
                raw = batch["raw_point"].to(self.device)

                outputs = self.model(input_ids, mask)
                loss = self._compute_loss(outputs, batch)
                pred_pts = invert_targets(outputs.squeeze(-1), self.target_transform)

                bs = input_ids.size(0)
                loss_sum += loss.item() * bs
                ae_pts += torch.abs(pred_pts - raw).sum().item()
                all_preds.append(pred_pts.cpu())
                count += bs

            total_loss = all_reduce_sum(loss_sum, self.dist_ctx)
            total_ae_pts = all_reduce_sum(ae_pts, self.dist_ctx)
            total_count = all_reduce_sum(count, self.dist_ctx)
            local_pred = torch.cat(all_preds).float() if all_preds else torch.empty(0)
            pred = gather_tensor(local_pred, self.dist_ctx)
            return {
                "loss": total_loss / max(1.0, total_count),
                "mae_points": total_ae_pts / max(1.0, total_count),
                "mae_rank": float("nan"),
                "pred_rank_std": float("nan"),
                "pred_pts_std": pred.std().item() if pred.numel() > 1 else 0.0,
            }

        scale_t = torch.tensor(self.scale, device=self.device) if self.scale else None
        scale_cpu = torch.tensor(self.scale) if self.scale else None

        loss_sum, ae_rank, ae_pts, count = 0.0, 0.0, 0.0, 0 # Accumulate data over running loop
        all_ranks = []
        for batch in loader:
            input_ids = batch["input_ids"].to(self.device)
            mask = batch["attention_mask"].to(self.device)
            labels = batch["ordinal_labels"].to(self.device)
            ranks = batch["target_rank"].to(self.device)

            logits = self.model(input_ids, mask)
            loss = self.criterion(logits, labels)
            pred_ranks = (torch.sigmoid(logits) > 0.5).sum(dim=1)

            bs = input_ids.size(0)
            loss_sum += loss.item() * bs
            ae_rank += torch.abs(pred_ranks - ranks).sum().item()
            if scale_t is not None:
                raw = batch["raw_point"].to(self.device)
                ae_pts += torch.abs(scale_t[pred_ranks] - raw).sum().item()
            all_ranks.append(pred_ranks.cpu())
            count += bs

        total_loss = all_reduce_sum(loss_sum, self.dist_ctx)
        total_ae_rank = all_reduce_sum(ae_rank, self.dist_ctx)
        total_ae_pts = all_reduce_sum(ae_pts, self.dist_ctx)
        total_count = all_reduce_sum(count, self.dist_ctx)
        local_pred = torch.cat(all_ranks).float() if all_ranks else torch.empty(0)
        pred = gather_tensor(local_pred, self.dist_ctx) # Global vector of predictions across ranks
        # Map predictions to real points for business variance tracking
        pred_pts_std = float("nan")
        if scale_cpu is not None and pred.numel() > 1:
            # .long() converts the floats back to integer indices for the lookup
            pred_pts = scale_cpu[pred.long()]
            pred_pts_std = pred_pts.std().item()

        return {
            "loss": total_loss / max(1.0, total_count),
            "mae_points": total_ae_pts / max(1.0, total_count) if scale_t is not None else float("nan"),
            "mae_rank": total_ae_rank / max(1.0, total_count),
            "pred_rank_std": pred.std().item() if pred.numel() > 1 else 0.0,
            "pred_pts_std": pred_pts_std
        }

    # ----------------------------------------------------------- checkpoints
    def _get_rng_state(self):
        """Captures this rank's random state (dropout and batch shuffling).

        Returns:
            Dictionary of generator states, consumed by _set_rng_state.
        """
        return {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
            "loader": self.train_loader.generator.get_state() if self.train_loader.generator is not None else None,
        }

    def _set_rng_state(self, state):
        """Restores this rank's random state so a resumed run continues like an uninterrupted one.

        Args:
            state: Dictionary produced by _get_rng_state.
        """
        torch.set_rng_state(state["torch"].cpu()) # Generators only accept CPU tensors
        if state["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(state["cuda"].cpu())
        if state["loader"] is not None and self.train_loader.generator is not None:
            self.train_loader.generator.set_state(state["loader"].cpu())

    def resume_from_checkpoint(self, checkpoint_path: str) -> int:
        """Restores model, optimizer, and early-stopping state from a saved checkpoint.

        Reads the serialized training snapshot if present, loads parameter and optimizer states onto the configured device, and restores best-epoch tracking metrics.

        Args:
            checkpoint_path (str): Filesystem path to the checkpoint file to resume from.

        Returns:
            int: The 0-based epoch index at which training should resume, or 0 if no checkpoint exists at the given path.
        """
        meta = load_full_checkpoint(self.model, self.optimizer, checkpoint_path, self.dist_ctx)
        if meta is None:
            if self.dist_ctx.is_main:
                print(f"[!] Checkpoint not found at {checkpoint_path}")
            return 0

        if self.dist_ctx.is_main:
            print(f"[*] Resuming training from {checkpoint_path}...")

        for group in self.optimizer.param_groups:
            group.setdefault("initial_lr", group["lr"])
        self.current_step = meta["current_step"]
        self.best_val_loss = meta["best_val_loss"]
        self.best_val_mae_points = meta.get("best_val_mae_points", float("inf"))
        self.best_val_mae_rank = meta.get("best_val_mae_rank", float("inf"))
        self.best_epoch = meta.get("best_epoch", -1)
        self.early_stopping.best_loss = meta.get("early_stopping_best_loss", self.best_val_loss)
        self.early_stopping.counter = meta.get("early_stopping_counter", 0)
        self.history = list(meta.get("history", []))
        rng_states = meta.get("rng_states", [])
        if len(rng_states) == self.dist_ctx.world_size:
            self._set_rng_state(rng_states[self.dist_ctx.rank])
        elif self.dist_ctx.is_main:
            print("[!] Checkpoint has no random state for this number of GPUs; shuffling and dropout will differ from an uninterrupted run.")

        resumed_epoch = meta["epoch"] + 1
        if self.dist_ctx.is_main:
            print(f"[+] Successfully restored. Resuming at epoch {resumed_epoch}.")
        return resumed_epoch

    def _save_latest(self, epoch: int, val: Dict[str, float]) -> None:
        """Saves the latest training checkpoint to enable mid-run resumption.

        Serializes the current epoch, model weights, optimizer state, step counter, best validation metrics, early-stopping counter, random states, and the full 
        model and training configuration. The file is written atomically, so an interrupted save never leaves a broken checkpoint.

        Args:
            epoch (int): The 0-based index of the epoch that just completed.
            val (Dict[str, float]): Validation metric dictionary from the completed epoch.
        """
        model_sd, optim_sd = get_full_state_dicts(self.model, self.optimizer, self.dist_ctx)
        rng_states = gather_objects(self._get_rng_state(), self.dist_ctx)
        if self.dist_ctx.is_main:
            get_cfg = getattr(unwrap_model(self.model), "get_init_config", None)
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model_sd,
                "optimizer_state_dict": optim_sd,
                "current_step": self.current_step,
                "val_loss": val["loss"],
                "best_val_loss": self.best_val_loss,
                "best_val_mae_points": self.best_val_mae_points,
                "best_val_mae_rank": self.best_val_mae_rank,
                "best_epoch": self.best_epoch,
                "early_stopping_counter": self.early_stopping.counter,
                "early_stopping_best_loss": self.early_stopping.best_loss,
                "history": list(self.history),
                "model_config": get_cfg() if get_cfg else None,
                "model_cfg": asdict(self.model_cfg),
                "train_cfg": asdict(self.train_cfg),
                "rng_states": rng_states,
            }
            timestamp = time.strftime("%Y-%m-%d_%H.%M.%S")
            latest_path = os.path.join(self.checkpoint_dir, f"checkpoint_latest_{timestamp}.pt")
            tmp_path = os.path.join(self.checkpoint_dir, "checkpoint_latest.tmp")
            torch.save(checkpoint, tmp_path)
            os.replace(tmp_path, latest_path) # Atomic: the previous checkpoint stays valid until this succeeds
            _remove_latest_checkpoints(self.checkpoint_dir, keep_path=latest_path)
        barrier(self.dist_ctx)

    def _is_new_best(self, val):
        """Checks whether an epoch beats the best one so far by validation MAE in story points.

        Equal MAEs are common with the ordinal head, so ties are decided by the lower validation loss.

        Args:
            val: Validation metric dictionary of the epoch.

        Returns:
            True if the epoch is the new best.
        """
        return (val["mae_points"], val["loss"]) < (self.best_val_mae_points, self.best_val_loss)

    # ----------------------------------------------------------------- train
    def train(self, resume_path: Optional[str] = None, epoch_callback=None) -> Dict[str, Any]:
        """Executes the complete training loop for the True CORAL model.

        Manages the two-phase training protocol (freezing and unfreezing the transformer backbone), dynamic step-wise learning rate scheduling, batch processing, gradient 
        clipping, and evaluation. Tracks validation metrics to save the optimal model state, triggers early stopping if criteria are met, and restores the best weights into 
        memory upon completion.

        Args:
            resume_path (Optional[str], optional): Absolute or relative file path to a previously saved checkpoint file to resume training states, epoch count, 
                and optimizer parameters. Defaults to None.

        Returns:
            Dict[str, Any]: A telemetry dictionary summarizing the best epoch's performance, 
                containing:
                - 'val_loss' (float): Validation loss of the best epoch.
                - 'val_mae' (float): Mean Absolute Error in actual story points for the best epoch.
                - 'val_mae_rank' (float): Mean Absolute Error in ordinal scale steps for the best epoch.
                - 'best_epoch' (int): The 1-based index of the epoch with the lowest validation MAE in story points.
        """
        start_epoch = 0
        if resume_path:
            start_epoch = self.resume_from_checkpoint(resume_path)

        for epoch in range(start_epoch, self.epochs):
            if hasattr(self.train_loader.sampler, "set_epoch"):
                self.train_loader.sampler.set_epoch(epoch)

            # Two-phase protocol, derived from the epoch number every epoch so that
            # a resumed run always gets the right freeze state.
            frozen = self._is_frozen_epoch(epoch) # Checks whether in frozen state
            base_model = unwrap_model(self.model)
            base_model.freeze_backbone(frozen=frozen)
            self.model.train()
            if frozen:
                base_model.backbone.eval()  # Only Transformer head is trained

            train_loss = 0.0
            local_samples = 0
            progress_bar = tqdm(
                self.train_loader,
                desc=f"Epoch {epoch + 1}/{self.epochs}" + (" [frozen]" if frozen else ""),
                leave=True,
                unit="batch",
                disable=not self.dist_ctx.is_main,
            )

            for batch in progress_bar:
                input_ids = batch["input_ids"].to(self.device)
                mask = batch["attention_mask"].to(self.device)

                self._set_lr(self.current_step) # Throttle learning rate based on factor defined by warm-up state
                self.optimizer.zero_grad() # Old Gradients are cleared
                outputs = self.model(input_ids, mask)
                loss = self._compute_loss(outputs, batch)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

                self.optimizer.step()
                self.current_step += 1

                batch_loss = loss.item()
                bs = input_ids.size(0)
                train_loss += batch_loss * bs
                local_samples += bs

                lrs = self._lr_summary()
                progress_bar.set_postfix({
                    "batch_loss": f"{batch_loss:.4f}",
                    "lr_head": f"{lrs['lr_head']:.2e}",
                    "lr_bb": f"{lrs['lr_bb']:.2e}",
                })

            train_loss = all_reduce_sum(train_loss, self.dist_ctx) / max(1.0, all_reduce_sum(local_samples, self.dist_ctx))
            val = self.evaluate(self.val_loader)
            self.history.append({
                "epoch": epoch + 1,
                "train_loss": float(train_loss),
                "val_loss": float(val["loss"]),
                "val_mae_points": float(val["mae_points"]),
                "val_mae_rank": float(val["mae_rank"]) if self.head_type == "coral" else None,
                "val_pred_pts_std": float(val["pred_pts_std"]),
                "val_pred_rank_std": float(val["pred_rank_std"]) if self.head_type == "coral" else None,
            })
            if self.dist_ctx.is_main:
                if self.head_type == "coral":
                    tqdm.write(
                        f"    └─ [Summary] Train Loss: {train_loss:.4f} | Val Loss: {val['loss']:.4f}\n"
                        f"    └─ [Points]  Val MAE: {val['mae_points']:.4f} | Pred std dev: {val['pred_pts_std']:.3f}\n"
                        f"    └─ [Rank]    Val MAE: {val['mae_rank']:.4f} | Pred std dev: {val['pred_rank_std']:.3f}"
                    )
                else:
                    tqdm.write(
                        f"    └─ [Summary] Train Loss: {train_loss:.4f} | Val Loss: {val['loss']:.4f}\n"
                        f"    └─ [Points]  Val MAE: {val['mae_points']:.4f} | Pred std dev: {val['pred_pts_std']:.3f}"
                    )

            if epoch_callback is not None:
                epoch_callback(epoch, val["mae_points"])

            if self._is_new_best(val):
                self.best_val_loss = val["loss"] # Loss of the best epoch, not necessarily the lowest loss
                self.best_val_mae_points = val["mae_points"]
                self.best_val_mae_rank = val["mae_rank"]
                self.best_epoch = epoch
                if not self.is_tuning_trial:
                    best_sd = get_full_model_state_dict(self.model, self.dist_ctx)
                    if self.dist_ctx.is_main:
                        best_path = os.path.join(self.checkpoint_dir, "best_model.pt")
                        save_weights(unwrap_model(self.model), best_path, self.model_cfg, self.train_cfg, state_dict=best_sd)
                        tqdm.write("    └─ [*] New best model saved!")
                    barrier(self.dist_ctx)

            stop = self.early_stopping.check(val["loss"])
            if not self.is_tuning_trial: # Interrupted trials restart from scratch, so they need no resume checkpoint
                self._save_latest(epoch, val)  # after early_stopping.check so the counter is current

            if stop:
                if self.dist_ctx.is_main:
                    print(f"Early stopping triggered at Epoch {epoch + 1}")
                break

        # Ship the BEST epoch, not the last one, and remove the rolling resume checkpoint on clean finish.
        if not self.is_tuning_trial:
            best_path = os.path.join(self.checkpoint_dir, "best_model.pt")
            best_exists = broadcast_object(os.path.exists(best_path), self.dist_ctx, src=0)
            if not best_exists:
                fallback_sd = get_full_model_state_dict(self.model, self.dist_ctx)
                if self.dist_ctx.is_main:
                    save_weights(unwrap_model(self.model), best_path, self.model_cfg, self.train_cfg, state_dict=fallback_sd)
                barrier(self.dist_ctx)
            load_full_model_state_dict(self.model, best_path, self.dist_ctx)
            if self.dist_ctx.is_main:
                print(f"[+] Restored best weights (epoch {self.best_epoch + 1}) from {best_path}")

        if self.dist_ctx.is_main and not self.is_tuning_trial:
            _remove_latest_checkpoints(self.checkpoint_dir)
        barrier(self.dist_ctx)

        return {
            "val_loss": self.best_val_loss,
            "val_mae": self.best_val_mae_points,   # NOTE: now story points, was ranks
            "val_mae_rank": self.best_val_mae_rank,
            "best_epoch": self.best_epoch + 1,     # 1-based
            "history": list(self.history),
        }

    # ----------------------------------------------------------------- runner  
    @staticmethod
    def set_seed(seed: int) -> None:
        """Locks all pseudo-random number generators to ensure reproducible execution.

        Synchronizes the random seeds across Python's built-in random module, Numpy, and PyTorch (both CPU and CUDA operations). 
        It also disables Python's standard hash randomization.

        Args:
            seed (int): The integer value to use as the global random seed.
        """
        random.seed(seed)
        np.random.seed(seed)
        os.environ["PYTHONHASHSEED"] = str(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    @staticmethod
    def run_training(
        model_cfg: ModelConfig,
        train_cfg: TrainingConfig,
        train_ds,
        val_ds,
        pretrained: bool = True,
        model_config: Optional[PretrainedConfig] = None,
        dist_cfg=None,
        dist_ctx=None,
        epoch_callback=None,
        is_tuning_trial=False,
    ) -> Tuple[TransformerArchitecture, Dict[str, Any]]:
        """Orchestrates the complete initialization and execution of the training pipeline.

        Constructs the data loaders with dynamic padding, instantiates the model architecture, configures the AdamW optimizer with Layer-wise Learning Rate 
        Decay (LLRD), and executes the training loop via the TransformerTrainer.

        Args:
            Configuration
            Hyperparameters
        Returns:
            Tuple[TransformerArchitecture, Dict[str, Any]]: A tuple containing:
                - The fully trained model architecture with the best-performing weights loaded.
                - A dictionary of validation metrics from the best epoch.
        """
        active_dist_cfg = dist_cfg if dist_cfg is not None else DistributedConfig()
        active_ctx = dist_ctx if dist_ctx is not None else setup_distributed(active_dist_cfg)

        TransformerTrainer.set_seed(model_cfg.seed)
        model_cfg.run_dir = broadcast_object(_resolve_run_dir(model_cfg), active_ctx, src=0)  # Sync run dir across ranks

        collate = OrdinalDataCollator(tokenizer=train_ds.tokenizer) # Reproducibility
        generator = torch.Generator() # Random Number Generator
        generator.manual_seed(model_cfg.seed) # Generator Parametrized with seed
        pin = active_ctx.device.startswith("cuda") # Automatic Device Detection for NVIDIA-CUDA Cluster

        train_sampler, val_sampler = build_distributed_samplers(train_ds, val_ds, active_ctx, model_cfg.seed)
        train_loader = DataLoader( # Shuffling only for training
            train_ds,
            batch_size=train_cfg.batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            collate_fn=collate,
            generator=generator,
            pin_memory=pin,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=train_cfg.batch_size,
            shuffle=False,
            sampler=val_sampler,
            collate_fn=collate,
            pin_memory=pin,
        )

        model = TransformerArchitecture(model_cfg, train_cfg, pretrained, model_config)
        model = wrap_model(model, active_ctx, active_dist_cfg)  # Wrap before optimizer so FSDP2 shards params first

        param_groups = unwrap_model(model).build_llrd_param_groups()
        opt_type = train_cfg.optimizer_type.lower()
        if opt_type == "adamw":
            optimizer = torch.optim.AdamW(param_groups)
        elif opt_type == "adam":
            optimizer = torch.optim.Adam(param_groups)
        else:
            raise ValueError(f"Unsupported optimizer type: {opt_type}")

        trainer = TransformerTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            model_cfg=model_cfg,
            train_cfg=train_cfg,
            device=active_ctx.device,
            dist_ctx=active_ctx,
            is_tuning_trial=is_tuning_trial,
        )

        metrics = trainer.train(resume_path=model_cfg.resume_path, epoch_callback=epoch_callback)
        return model, metrics


def fit(
    train_stories: List[str],
    train_points: List[float],
    val_stories: List[str],
    val_points: List[float],
    model_cfg: ModelConfig,
    train_cfg: TrainingConfig,
    tokenizer: Optional[PreTrainedTokenizerBase] = None,
    pretrained: bool = True,
    model_config: Optional[PretrainedConfig] = None,
    dist_cfg=None,
    dist_ctx=None,
    test_stories=None,
    test_points=None,
    test_data_path=None,
) -> Tuple[TransformerArchitecture, Dict[str, Any]]:
    """Executes the direct training process and writes all run artifacts under results/.

    Converts raw text and point lists into PyTorch datasets, resolves the run directory, runs
    training keeping only the best self-contained checkpoint on completion, generates epoch
    curves, writes validation metrics and configs to run_config.json, and writes test pass
    metrics to tables.md when test data is supplied.

    Args:
        train_stories (List[str]): Training user story texts.
        train_points (List[float]): Training story point labels.
        val_stories (List[str]): Validation user story texts.
        val_points (List[float]): Validation story point labels.
        model_cfg (ModelConfig): Model and execution configuration.
        train_cfg (TrainingConfig): Training hyperparameters.
        tokenizer (Optional[PreTrainedTokenizerBase], optional): Pre-built tokenizer to reuse.
            Built from `model_cfg.model_name` when omitted.
        pretrained (bool, optional): Whether to load pretrained backbone weights. Defaults to True.
        model_config (Optional[PretrainedConfig], optional): Optional backbone config override.
        dist_cfg: Optional DistributedConfig for DDP or FSDP2 execution.
        dist_ctx: Optional pre-initialized DistributedContext.
        test_stories: Optional held-out test story texts for tables.md reporting.
        test_points: Optional held-out test story point labels for tables.md reporting.
        test_data_path: Optional path string recorded in tables.md.

    Returns:
        Tuple[TransformerArchitecture, Dict[str, Any]]: Trained model in eval mode and best-epoch
            validation metrics including `run_dir`, `best_model_path`, and evaluation summaries.
    """
    active_dist_cfg = dist_cfg if dist_cfg is not None else DistributedConfig()
    active_ctx = dist_ctx if dist_ctx is not None else setup_distributed(active_dist_cfg)

    tok = tokenizer if tokenizer is not None else build_tokenizer(model_cfg.model_name)
    train_ds = make_dataset(train_stories, train_points, model_cfg, tokenizer=tok)
    val_ds = make_dataset(val_stories, val_points, model_cfg, tokenizer=tok)
    model_cfg.run_dir = broadcast_object(_resolve_run_dir(model_cfg), active_ctx, src=0)

    model, metrics = TransformerTrainer.run_training(
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        train_ds=train_ds,
        val_ds=val_ds,
        pretrained=pretrained,
        model_config=model_config,
        dist_cfg=active_dist_cfg,
        dist_ctx=active_ctx,
    )
    model.eval()
    best_model_path = os.path.join(model_cfg.run_dir, "checkpoints", "best_model.pt")
    metrics["run_dir"] = model_cfg.run_dir
    metrics["best_model_path"] = best_model_path

    if active_ctx.is_main:
        base_model = unwrap_model(model)
        history = metrics.get("history", [])
        save_training_plots(
            history=history,
            head_type=base_model.head_type,
            best_epoch=metrics.get("best_epoch", 1),
            plots_dir=os.path.join(model_cfg.run_dir, "plots"),
        )

        predictor = TransformerPredictor.from_checkpoint(
            load_path=best_model_path,
            device=active_ctx.device,
            tokenizer=tok,
            model_config=model_config,
        )
        val_eval = predictor.evaluate(val_stories, val_points, train_points)
        metrics["validation_metrics"] = val_eval
        predictor.calibrate(val_stories, val_points)
        save_calibration(best_model_path, predictor.calibration_scores)

        trainer_summary = {
            k: v for k, v in metrics.items()
            if k not in ("history", "validation_metrics", "test_metrics")
        }
        write_run_config(
            run_dir=model_cfg.run_dir,
            model_cfg=model_cfg,
            train_cfg=train_cfg,
            head_type=base_model.head_type,
            pooling=base_model.pooling,
            trainer_metrics=trainer_summary,
            val_metrics=val_eval,
            history=history,
            dist_cfg=active_dist_cfg,
        )

        if test_stories is not None and test_points is not None:
            test_eval = predictor.evaluate(test_stories, test_points, train_points)
            test_eval.update(predictor.evaluate_intervals(test_stories, test_points, train_points))
            metrics["test_metrics"] = test_eval
            write_test_tables(
                run_dir=model_cfg.run_dir,
                test_metrics=test_eval,
                model_cfg=model_cfg,
                train_cfg=train_cfg,
                test_data_path=test_data_path,
            )

    barrier(active_ctx)
    return model, metrics


TransformerTrainer.fit = staticmethod(fit)

