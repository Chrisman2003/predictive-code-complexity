import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler
from src.pipelines.transformer_pipeline.analytics.plotting import save_probing_plots
from src.pipelines.transformer_pipeline.analytics.reporting import default_run_dir, write_probing_json, write_probing_tables
from src.pipelines.transformer_pipeline.config import ModelConfig, TrainingConfig
from src.pipelines.transformer_pipeline.validation.config import ProbingConfig
from src.pipelines.transformer_pipeline.dataset.collation import OrdinalDataCollator
from src.pipelines.transformer_pipeline.dataset.dataset import build_tokenizer, make_dataset
from src.pipelines.transformer_pipeline.models.architecture import TransformerArchitecture
from src.pipelines.transformer_pipeline.models.checkpoint import load_weights
from src.pipelines.transformer_pipeline.models.heads import CoralHead, RegressionHead, transform_targets, invert_targets
from src.pipelines.transformer_pipeline.models.pooling import SequencePooler
from src.pipelines.transformer_pipeline.training.losses import CoralOrdinalLoss, RegressionLoss
from src.validation.metrics import compute_metrics


VALID_PROBING_POOLINGS = ("cls", "eos", "mean", "max")


def _resolve_num_hidden_layers(backbone_cfg):
    """Computes total hidden-state layer count including the embedding output layer.

    Args:
        backbone_cfg: Loaded Hugging Face backbone configuration object.

    Returns:
        Integer count equal to 1 embedding layer plus the number of transformer blocks.

    Raises:
        ValueError: If the configuration does not expose a recognized layer-count attribute.
    """
    for attr in ("num_hidden_layers", "n_layer", "num_layers"):
        value = getattr(backbone_cfg, attr, None)
        if value is not None:
            return int(value) + 1
    raise ValueError(f"Could not determine number of hidden layers from {type(backbone_cfg).__name__}.")


class LayerWiseProbeModule(nn.Module):
    """Runs a frozen backbone once and routes each detached layer into an independent linear head."""
    def __init__(self, backbone, d_model, num_layers, pooling="mean", task_type="coral", num_classes=7):
        super().__init__()
        if pooling not in VALID_PROBING_POOLINGS:
            raise ValueError(f"Unsupported probing pooling '{pooling}'; choose from {VALID_PROBING_POOLINGS}.")
        if task_type not in ("coral", "regression"):
            raise ValueError(f"Unsupported probing task_type '{task_type}'; choose 'coral' or 'regression'.")

        self.backbone = backbone
        self.d_model = d_model
        self.num_layers = num_layers
        self.pooling = pooling
        self.task_type = task_type
        self.num_classes = num_classes

        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()

        self.pooler = SequencePooler(pooling, d_model)
        if task_type == "coral":
            self.heads = nn.ModuleList([CoralHead(d_model, num_classes) for _ in range(num_layers)])
        else:
            self.heads = nn.ModuleList([RegressionHead(d_model) for _ in range(num_layers)])

    def extract_layer_features(self, input_ids, attention_mask):
        """Extracts detached pooled representations from every layer in a single forward pass.

        Args:
            input_ids: Token index tensor of shape (batch_size, seq_length).
            attention_mask: Binary mask tensor of shape (batch_size, seq_length).

        Returns:
            List of detached float32 tensors of shape (batch_size, d_model), one per layer 0..L.

        Raises:
            ValueError: If the backbone returns an unexpected number of hidden states.
        """
        self.backbone.eval()
        with torch.no_grad():
            outputs = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True,
            )
            hidden_states = outputs.hidden_states
        if hidden_states is None or len(hidden_states) != self.num_layers:
            got = None if hidden_states is None else len(hidden_states)
            raise ValueError(f"Expected {self.num_layers} hidden states, got {got}.")

        features = []
        for hidden in hidden_states:
            pooled = self.pooler(hidden.detach().float(), attention_mask)
            features.append(pooled.detach()) # Disconnect graph between backbone and probe heads
        return features

    def forward_from_features(self, layer_features):
        """Passes pre-extracted detached layer representations through each corresponding probe head.

        Args:
            layer_features: Sequence of pooled feature tensors, one per layer 0..L.

        Returns:
            List of output tensors produced independently by each layer's probe head.
        """
        return [self.heads[i](layer_features[i].detach()) for i in range(self.num_layers)]

    def forward(self, input_ids, attention_mask):
        """Executes a single backbone forward pass and evaluates all detached linear probe heads.

        Args:
            input_ids: Token index tensor of shape (batch_size, seq_length).
            attention_mask: Binary mask tensor of shape (batch_size, seq_length).

        Returns:
            List of output tensors, one per layer from embeddings (0) through top block (L).
        """
        return self.forward_from_features(self.extract_layer_features(input_ids, attention_mask))


class LayerWiseProber:
    """Orchestrates single-pass layer-wise representation probing with PyTorch or scikit-learn heads."""
    def __init__(self, backbone, d_model, num_layers, model_cfg, probe_cfg, device=None, source_weights=None):
        seed = model_cfg.seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        self.model_cfg = model_cfg
        self.probe_cfg = probe_cfg
        self.source_weights = source_weights
        self.scale = sorted(model_cfg.scale)
        self.num_classes = len(self.scale)
        self.num_layers = num_layers
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        if getattr(backbone, "hf_quantizer", None) is None: # Quantized backbones are already pinned to GPU
            backbone = backbone.to(self.device)

        self.probe_module = LayerWiseProbeModule(
            backbone=backbone,
            d_model=d_model,
            num_layers=num_layers,
            pooling=probe_cfg.pooling,
            task_type=probe_cfg.task_type,
            num_classes=self.num_classes,
        )

    @classmethod
    def from_pretrained(cls, model_cfg, probe_cfg, pretrained=True, model_config=None, device=None):
        """Constructs a prober directly from a pretrained Hugging Face backbone configuration.

        Args:
            model_cfg: Model configuration specifying backbone name, scale, and seed.
            probe_cfg: Probing configuration specifying backend, task, and pooling.
            pretrained: Whether to load pretrained weights instead of random init. Defaults to True.
            model_config: Optional Hugging Face config override for offline usage.
            device: Optional target device string ('cpu', 'cuda', etc.).

        Returns:
            Initialized LayerWiseProber bound to the frozen backbone.
        """
        dummy_train_cfg = TrainingConfig(fine_tune="fullfreeze", head_type=probe_cfg.task_type)
        arch = TransformerArchitecture(
            model_cfg=model_cfg,
            train_cfg=dummy_train_cfg,
            pretrained=pretrained,
            config=model_config,
        )
        return cls(
            backbone=arch.backbone,
            d_model=arch.config.hidden_size,
            num_layers=_resolve_num_hidden_layers(arch.config),
            model_cfg=model_cfg,
            probe_cfg=probe_cfg,
            device=device,
        )

    @classmethod
    def from_checkpoint(cls, weights_path, probe_cfg=None, model_config=None, device=None):
        """Constructs a prober from a saved fine-tuned or adapter checkpoint.

        Args:
            weights_path: Filesystem path to the saved versioned checkpoint.
            probe_cfg: Optional probing configuration; inferred from checkpoint task settings when omitted.
            model_config: Optional Hugging Face config override for offline usage.
            device: Optional target device string ('cpu', 'cuda', etc.).

        Returns:
            Initialized LayerWiseProber bound to the restored frozen backbone.
        """
        arch, loaded_model_cfg, loaded_train_cfg = load_weights(
            load_path=weights_path,
            device=device,
            model_config=model_config,
        )
        active_probe_cfg = probe_cfg if probe_cfg is not None else ProbingConfig(
            task_type=loaded_train_cfg.head_type,
            regression_loss=loaded_train_cfg.regression_loss,
            huber_delta=loaded_train_cfg.huber_delta,
            target_transform=loaded_train_cfg.target_transform,
        )
        return cls(
            backbone=arch.backbone,
            d_model=arch.config.hidden_size,
            num_layers=_resolve_num_hidden_layers(arch.config),
            model_cfg=loaded_model_cfg,
            probe_cfg=active_probe_cfg,
            device=device,
            source_weights=weights_path,
        )

    def _collect_split(self, dataset):
        """Runs one pass over a dataset split to cache detached pooled features for every layer on CPU.

        Args:
            dataset: Tokenized dataset containing input sequences and story-point targets.

        Returns:
            Dictionary holding cached features of shape (num_layers, N, d_model) and target tensors.
        """
        collate = OrdinalDataCollator(tokenizer=dataset.tokenizer)
        loader = DataLoader(dataset, batch_size=self.probe_cfg.batch_size, shuffle=False, collate_fn=collate)
        layer_chunks = [[] for _ in range(self.num_layers)]
        ordinal_chunks, rank_chunks, raw_chunks = [], [], []

        for batch in loader:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            layer_feats = self.probe_module.extract_layer_features(input_ids, attention_mask)
            for idx, feat in enumerate(layer_feats):
                layer_chunks[idx].append(feat.cpu())
            ordinal_chunks.append(batch["ordinal_labels"].cpu())
            rank_chunks.append(batch["target_rank"].cpu())
            raw_chunks.append(batch["raw_point"].cpu())

        features = torch.stack([torch.cat(chunks, dim=0) for chunks in layer_chunks], dim=0)
        return {
            "features": features,
            "ordinal_labels": torch.cat(ordinal_chunks, dim=0),
            "target_ranks": torch.cat(rank_chunks, dim=0),
            "raw_points": torch.cat(raw_chunks, dim=0),
        }

    def _eval_pytorch_heads(self, split, criterion):
        """Evaluates all attached PyTorch linear probe heads on a cached dataset split.

        Args:
            split: Cached dictionary of per-layer features and target tensors.
            criterion: Loss module corresponding to the active probing task.

        Returns:
            Tuple of (losses, predictions) lists indexed by layer 0..L.
        """
        losses = []
        predictions = []
        self.probe_module.heads.eval()
        with torch.no_grad():
            for idx in range(self.num_layers):
                feats = split["features"][idx].to(self.device)
                outputs = self.probe_module.heads[idx](feats)
                if self.probe_cfg.task_type == "coral":
                    labels = split["ordinal_labels"].to(self.device)
                    loss = criterion(outputs, labels).item()
                    ranks = (torch.sigmoid(outputs) > 0.5).sum(dim=1).cpu().tolist()
                    preds = [self.scale[min(r, self.num_classes - 1)] for r in ranks]
                else:
                    targets = transform_targets(split["raw_points"].to(self.device), self.probe_cfg.target_transform)
                    loss = criterion(outputs, targets).item()
                    preds = invert_targets(outputs.squeeze(-1), self.probe_cfg.target_transform).cpu().tolist()
                losses.append(float(loss))
                predictions.append(preds)
        return losses, predictions

    def _run_pytorch_backend(self, train_split, val_split, test_split):
        """Trains all detached PyTorch linear probe heads simultaneously with per-layer early stopping.

        Args:
            train_split: Cached training split features and targets.
            val_split: Cached validation split features and targets.
            test_split: Optional cached test split features and targets.

        Returns:
            Tuple of (val_losses, val_preds, test_losses, test_preds, metadata) indexed by layer.
        """
        heads = self.probe_module.heads.to(self.device)
        if self.probe_cfg.task_type == "coral":
            criterion = CoralOrdinalLoss()
        else:
            criterion = RegressionLoss(
                loss_type=self.probe_cfg.regression_loss,
                huber_delta=self.probe_cfg.huber_delta,
            )

        optimizer = torch.optim.AdamW(
            heads.parameters(),
            lr=self.probe_cfg.lr,
            weight_decay=self.probe_cfg.weight_decay,
        )
        n_train = train_split["features"].size(1)
        batch_size = max(1, self.probe_cfg.batch_size)
        generator = torch.Generator()
        generator.manual_seed(self.model_cfg.seed)

        best_val_loss = [float("inf")] * self.num_layers
        best_epoch = [0] * self.num_layers
        bad_epochs = [0] * self.num_layers
        active = [True] * self.num_layers
        best_states = [None] * self.num_layers

        for epoch in range(self.probe_cfg.epochs):
            if not any(active):
                break
            heads.train()
            perm = torch.randperm(n_train, generator=generator)

            for start in range(0, n_train, batch_size):
                batch_idx = perm[start:start + batch_size]
                optimizer.zero_grad()
                losses = []
                for idx in range(self.num_layers):
                    if not active[idx]:
                        continue
                    feats_b = train_split["features"][idx][batch_idx].to(self.device)
                    outputs = heads[idx](feats_b)
                    if self.probe_cfg.task_type == "coral":
                        labels_b = train_split["ordinal_labels"][batch_idx].to(self.device)
                        losses.append(criterion(outputs, labels_b))
                    else:
                        targets_b = transform_targets(
                            train_split["raw_points"][batch_idx].to(self.device),
                            self.probe_cfg.target_transform,
                        )
                        losses.append(criterion(outputs, targets_b))
                sum(losses).backward() # Independent gradients: features are detached and heads share no params
                optimizer.step()

            val_losses_ep, _ = self._eval_pytorch_heads(val_split, criterion)
            for idx in range(self.num_layers):
                if not active[idx]:
                    continue
                if val_losses_ep[idx] < best_val_loss[idx] - 1e-4:
                    best_val_loss[idx] = val_losses_ep[idx]
                    best_epoch[idx] = epoch + 1
                    bad_epochs[idx] = 0
                    best_states[idx] = {k: v.detach().cpu().clone() for k, v in heads[idx].state_dict().items()}
                else:
                    bad_epochs[idx] += 1
                    if bad_epochs[idx] >= self.probe_cfg.patience:
                        active[idx] = False
                        for p in heads[idx].parameters():
                            p.requires_grad = False # Prevent AdamW decoupled weight decay on stopped heads
                            p.grad = None

        for idx in range(self.num_layers):
            if best_states[idx] is not None:
                heads[idx].load_state_dict(best_states[idx])
        heads.to(self.device)

        val_losses, val_preds = self._eval_pytorch_heads(val_split, criterion)
        test_losses, test_preds = (None, None)
        if test_split is not None:
            test_losses, test_preds = self._eval_pytorch_heads(test_split, criterion)
        meta = [{"best_epoch": best_epoch[i], "solver": "pytorch_linear"} for i in range(self.num_layers)]
        return val_losses, val_preds, test_losses, test_preds, meta

    def _run_sklearn_backend(self, train_split, val_split, test_split):
        """Fits standardized logistic or linear/ridge regression probes independently per layer.

        Args:
            train_split: Cached training split features and targets.
            val_split: Cached validation split features and targets.
            test_split: Optional cached test split features and targets.

        Returns:
            Tuple of (val_losses, val_preds, test_losses, test_preds, metadata) indexed by layer.
        """
        val_losses, val_preds = [], []
        test_losses = [] if test_split is not None else None
        test_preds = [] if test_split is not None else None
        meta = []

        y_tr_ranks = train_split["target_ranks"].numpy()
        y_va_ranks = val_split["target_ranks"].numpy()
        y_te_ranks = test_split["target_ranks"].numpy() if test_split is not None else None
        reg_criterion = RegressionLoss(
            loss_type=self.probe_cfg.regression_loss,
            huber_delta=self.probe_cfg.huber_delta,
        )
        all_labels = list(range(self.num_classes))

        for idx in range(self.num_layers):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(train_split["features"][idx].numpy())
            X_va = scaler.transform(val_split["features"][idx].numpy())
            X_te = scaler.transform(test_split["features"][idx].numpy()) if test_split is not None else None

            if self.probe_cfg.task_type == "coral":
                unique_classes = np.unique(y_tr_ranks)
                if len(unique_classes) < 2:
                    const_cls = int(unique_classes[0])

                    def eval_const(X_arr, y_ranks):
                        probs = np.zeros((len(X_arr), self.num_classes), dtype=np.float64)
                        probs[:, const_cls] = 1.0
                        loss_val = float(log_loss(y_ranks, probs, labels=all_labels))
                        preds_val = [self.scale[const_cls]] * len(X_arr)
                        return loss_val, preds_val

                    v_loss, v_pred = eval_const(X_va, y_va_ranks)
                    val_losses.append(v_loss)
                    val_preds.append(v_pred)
                    if test_split is not None:
                        t_loss, t_pred = eval_const(X_te, y_te_ranks)
                        test_losses.append(t_loss)
                        test_preds.append(t_pred)
                    meta.append({"solver": "constant_single_class"})
                else:
                    clf = LogisticRegression(max_iter=self.probe_cfg.max_iter, random_state=self.model_cfg.seed)
                    clf.fit(X_tr, y_tr_ranks)

                    def eval_clf(X_arr, y_ranks):
                        raw_probs = clf.predict_proba(X_arr)
                        full_probs = np.zeros((len(X_arr), self.num_classes), dtype=np.float64)
                        full_probs[:, clf.classes_.astype(int)] = raw_probs # Align seen classes to full rank axis
                        loss_val = float(log_loss(y_ranks, full_probs, labels=all_labels))
                        pred_ranks = clf.predict(X_arr)
                        preds_val = [self.scale[min(int(r), self.num_classes - 1)] for r in pred_ranks]
                        return loss_val, preds_val

                    v_loss, v_pred = eval_clf(X_va, y_va_ranks)
                    val_losses.append(v_loss)
                    val_preds.append(v_pred)
                    if test_split is not None:
                        t_loss, t_pred = eval_clf(X_te, y_te_ranks)
                        test_losses.append(t_loss)
                        test_preds.append(t_pred)
                    meta.append({"solver": "logistic_regression"})
            else:
                y_tr_t = transform_targets(train_split["raw_points"], self.probe_cfg.target_transform).numpy()
                is_rank_deficient = (X_tr.shape[0] <= X_tr.shape[1]) or (np.linalg.matrix_rank(X_tr) < X_tr.shape[1])
                if is_rank_deficient and self.probe_cfg.ridge_alpha > 0.0:
                    reg = Ridge(alpha=self.probe_cfg.ridge_alpha)
                    solver_name = "ridge"
                else:
                    reg = LinearRegression()
                    solver_name = "ols"
                reg.fit(X_tr, y_tr_t)

                def eval_reg(X_arr, raw_targets):
                    pred_t = torch.tensor(reg.predict(X_arr), dtype=torch.float32)
                    targ_t = transform_targets(raw_targets, self.probe_cfg.target_transform)
                    loss_val = float(reg_criterion(pred_t, targ_t).item())
                    preds_val = invert_targets(pred_t, self.probe_cfg.target_transform).tolist()
                    return loss_val, preds_val

                v_loss, v_pred = eval_reg(X_va, val_split["raw_points"])
                val_losses.append(v_loss)
                val_preds.append(v_pred)
                if test_split is not None:
                    t_loss, t_pred = eval_reg(X_te, test_split["raw_points"])
                    test_losses.append(t_loss)
                    test_preds.append(t_pred)
                meta.append({"solver": solver_name})

        return val_losses, val_preds, test_losses, test_preds, meta

    def probe(self, train_ds, val_ds, test_ds=None):
        """Extracts single-pass layer features, fits all probes, and computes per-layer metrics.

        Args:
            train_ds: Tokenized training dataset split.
            val_ds: Tokenized validation dataset split.
            test_ds: Optional tokenized test dataset split.

        Returns:
            Dictionary containing best layer indices, validation_layers, and optional test_layers.

        Raises:
            ValueError: If the configured backend is not 'pytorch' or 'sklearn'.
        """
        train_split = self._collect_split(train_ds)
        val_split = self._collect_split(val_ds)
        test_split = self._collect_split(test_ds) if test_ds is not None else None

        if self.probe_cfg.backend == "pytorch":
            val_losses, val_preds, test_losses, test_preds, meta = self._run_pytorch_backend(
                train_split, val_split, test_split,
            )
        elif self.probe_cfg.backend == "sklearn":
            val_losses, val_preds, test_losses, test_preds, meta = self._run_sklearn_backend(
                train_split, val_split, test_split,
            )
        else:
            raise ValueError(f"Unsupported probing backend: {self.probe_cfg.backend}")

        train_ref = train_split["raw_points"].tolist()
        val_true = val_split["raw_points"].tolist()
        val_layers = []
        for idx in range(self.num_layers):
            stage = "embeddings" if idx == 0 else f"block_{idx}"
            metrics = compute_metrics(val_true, val_preds[idx], reference_points=train_ref)
            row = {"layer": idx, "stage": stage, "loss": val_losses[idx], **meta[idx], **metrics}
            val_layers.append(row)

        test_layers = None
        if test_split is not None:
            test_true = test_split["raw_points"].tolist()
            test_layers = []
            for idx in range(self.num_layers):
                stage = "embeddings" if idx == 0 else f"block_{idx}"
                metrics = compute_metrics(test_true, test_preds[idx], reference_points=train_ref)
                row = {"layer": idx, "stage": stage, "loss": test_losses[idx], **meta[idx], **metrics}
                test_layers.append(row)

        best_loss_layer = min(val_layers, key=lambda r: r["loss"])["layer"]
        best_mae_layer = min(val_layers, key=lambda r: r["mae"])["layer"]
        return {
            "best_layer_by_val_loss": best_loss_layer,
            "best_layer_by_val_mae": best_mae_layer,
            "validation_layers": val_layers,
            "test_layers": test_layers,
        }


def run_probing(
    train_stories,
    train_points,
    val_stories,
    val_points,
    model_cfg=None,
    probe_cfg=None,
    test_stories=None,
    test_points=None,
    weights_path=None,
    tokenizer=None,
    pretrained=True,
    model_config=None,
    test_data_path=None,
    device=None,
):
    """Runs end-to-end layer-wise probing and saves plots, JSON, and test tables under probing/.

    Supports probing either a fresh pretrained backbone or a saved fine-tuned/adapter checkpoint.

    Args:
        train_stories: Training user story texts.
        train_points: Training story point labels.
        val_stories: Validation user story texts.
        val_points: Validation story point labels.
        model_cfg: Model configuration (used when probing a pretrained backbone).
        probe_cfg: Probing configuration controlling backend, task, pooling, and optimization.
        test_stories: Optional held-out test story texts for tables.md reporting.
        test_points: Optional held-out test story point labels for tables.md reporting.
        weights_path: Optional path to a saved checkpoint to probe instead of a fresh backbone.
        tokenizer: Optional pre-built tokenizer to reuse.
        pretrained: Whether to load pretrained weights when probing without a checkpoint.
        model_config: Optional Hugging Face config override for offline usage.
        test_data_path: Optional dataset path recorded in tables.md.
        device: Optional target hardware device string.

    Returns:
        Dictionary with best layer indices, per-layer validation/test metrics, and probing_dir.
    """
    active_probe_cfg = probe_cfg if probe_cfg is not None else ProbingConfig()
    if weights_path:
        prober = LayerWiseProber.from_checkpoint(
            weights_path=weights_path,
            probe_cfg=probe_cfg,
            model_config=model_config,
            device=device,
        )
    else:
        active_model_cfg = model_cfg if model_cfg is not None else ModelConfig()
        prober = LayerWiseProber.from_pretrained(
            model_cfg=active_model_cfg,
            probe_cfg=active_probe_cfg,
            pretrained=pretrained,
            model_config=model_config,
            device=device,
        )

    if model_cfg is not None and model_cfg.run_dir:
        run_dir = model_cfg.run_dir
    elif weights_path:
        parent = os.path.dirname(os.path.abspath(weights_path))
        run_dir = os.path.dirname(parent) if os.path.basename(parent) == "checkpoints" else parent
    elif prober.model_cfg.run_dir:
        run_dir = prober.model_cfg.run_dir
    else:
        run_dir = default_run_dir(prober.model_cfg.model_name)

    probing_dir = os.path.join(run_dir, "probing")
    tok = tokenizer if tokenizer is not None else build_tokenizer(prober.model_cfg.model_name)
    train_ds = make_dataset(train_stories, train_points, prober.model_cfg, tokenizer=tok)
    val_ds = make_dataset(val_stories, val_points, prober.model_cfg, tokenizer=tok)
    test_ds = None
    if test_stories is not None and test_points is not None:
        test_ds = make_dataset(test_stories, test_points, prober.model_cfg, tokenizer=tok)

    result = prober.probe(train_ds, val_ds, test_ds=test_ds)
    save_probing_plots(
        val_layers=result["validation_layers"],
        best_loss_layer=result["best_layer_by_val_loss"],
        best_mae_layer=result["best_layer_by_val_mae"],
        plots_dir=os.path.join(probing_dir, "plots"),
        test_layers=result["test_layers"],
    )
    write_probing_json(
        probing_dir=probing_dir,
        model_cfg=prober.model_cfg,
        probe_cfg=prober.probe_cfg,
        val_layers=result["validation_layers"],
        best_loss_layer=result["best_layer_by_val_loss"],
        best_mae_layer=result["best_layer_by_val_mae"],
        source_weights=weights_path,
    )
    if result["test_layers"] is not None:
        write_probing_tables(
            probing_dir=probing_dir,
            test_layers=result["test_layers"],
            best_mae_layer=result["best_layer_by_val_mae"],
            model_cfg=prober.model_cfg,
            probe_cfg=prober.probe_cfg,
            test_data_path=test_data_path,
            source_weights=weights_path,
        )

    result["probing_dir"] = probing_dir
    return result
