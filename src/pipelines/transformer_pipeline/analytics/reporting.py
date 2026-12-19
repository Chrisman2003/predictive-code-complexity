import json
import math
import os
import re
from dataclasses import asdict
from src.pipelines.transformer_pipeline.config import DistributedConfig


def _clean_value(val):
    """Recursively replaces non-finite floats with None for strict JSON serialization.

    Args:
        val: Arbitrary nested Python object (dict, list, tuple, float, or primitive).

    Returns:
        Sanitized copy safe for RFC-8259 JSON encoding.
    """
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return None
    if isinstance(val, dict):
        return {k: _clean_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_clean_value(v) for v in val]
    if isinstance(val, tuple):
        return [_clean_value(v) for v in val]
    return val


def default_run_dir(model_name, seed=None):
    """Generates a filesystem-safe run directory path under results/ for the given model.

    Args:
        model_name: Hugging Face model identifier (e.g., 'microsoft/codebert-base').
        seed: Optional unused argument retained for caller compatibility.

    Returns:
        Formatted relative path such as 'results/microsoft-codebert-base'.
    """
    slug = re.sub(r"[^A-Za-z0-9]+", "-", model_name).strip("-")
    return os.path.join("results", slug)


def write_run_config(
    run_dir,
    model_cfg,
    train_cfg,
    head_type,
    pooling,
    trainer_metrics,
    val_metrics=None,
    history=None,
    dist_cfg=None,
):
    """Writes run hyperparameters, validation pass metrics, and epoch history to run_config.json.

    Args:
        run_dir: Root directory of the training run.
        model_cfg: Model configuration dataclass.
        train_cfg: Training hyperparameter configuration dataclass.
        head_type: Active model head variant ('coral' or 'regression').
        pooling: Active sequence pooling strategy name.
        trainer_metrics: Summary dictionary returned by the training loop.
        val_metrics: Optional full validation evaluation metric dictionary.
        history: Optional list of per-epoch training and validation metric dictionaries.
        dist_cfg: Optional distributed training configuration dataclass.

    Returns:
        Path to the written run_config.json file.
    """
    os.makedirs(run_dir, exist_ok=True)
    validation = {
        "best_epoch": trainer_metrics.get("best_epoch"),
        "best_val_loss": trainer_metrics.get("best_val_loss"),
        "best_epoch_val_mae": trainer_metrics.get("val_mae"),
        "best_epoch_val_mae_rank": trainer_metrics.get("val_mae_rank"),
    }
    if val_metrics is not None:
        validation.update(val_metrics)

    record = {
        "model_name": model_cfg.model_name,
        "head_type": head_type,
        "pooling": pooling,
        "max_length": model_cfg.max_length,
        "scale": sorted(model_cfg.scale),
        "hyperparameters": {**asdict(model_cfg), **asdict(train_cfg)},
        "distributed": asdict(dist_cfg) if dist_cfg is not None else asdict(DistributedConfig()),
        "validation": validation,
        "epoch_history": history if history is not None else [],
    }
    config_path = os.path.join(run_dir, "run_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(_clean_value(record), f, indent=2)
    return config_path


def write_test_tables(run_dir, test_metrics, model_cfg=None, train_cfg=None, test_data_path=None):
    """Formats held-out test set evaluation metrics as Markdown tables in tables.md.

    Args:
        run_dir: Root directory of the run where tables.md will be written.
        test_metrics: Dictionary of test evaluation metrics in raw story points.
        model_cfg: Optional model configuration for context metadata.
        train_cfg: Optional training configuration for context metadata.
        test_data_path: Optional path to the evaluated test dataset file.

    Returns:
        Path to the written tables.md file.
    """
    os.makedirs(run_dir, exist_ok=True)
    lines = ["# Test Set Evaluation Results", ""]

    context = []
    if model_cfg is not None:
        context.append(f"- **Model:** `{model_cfg.model_name}`")
        context.append(f"- **Seed:** `{model_cfg.seed}`")
    if train_cfg is not None:
        context.append(f"- **Head:** `{train_cfg.head_type}`")
        context.append(f"- **Pooling:** `{train_cfg.pooling}`")
        context.append(f"- **Fine-Tuning:** `{train_cfg.fine_tuning}`")
    if test_data_path:
        context.append(f"- **Test Dataset:** `{test_data_path}`")
    if context:
        lines.extend(context)
        lines.append("")

    lines.extend([
        "## Prediction Metrics",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Samples (n) | {test_metrics['n']} |",
        f"| MAE | {test_metrics['mae']:.4f} |",
        f"| MdAE | {test_metrics['mdae']:.4f} |",
        f"| Macro-MAE | {test_metrics['macro_mae']:.4f} |",
        f"| Prediction Std Dev | {test_metrics['pred_std']:.4f} |",
    ])

    if "baseline_median_mae" in test_metrics:
        lines.extend([
            "",
            "## Baseline Comparison",
            "",
            "| Metric | Value |",
            "| --- | --- |",
            f"| Median Baseline MAE | {test_metrics['baseline_median_mae']:.4f} |",
            f"| Mean Baseline MAE | {test_metrics['baseline_mean_mae']:.4f} |",
            f"| Improvement vs. Median (%) | {test_metrics['improvement_vs_median_pct']:+.2f}% |",
            f"| Standardized Accuracy (SA %) | {test_metrics['sa']:.2f}% |",
        ])

    tables_path = os.path.join(run_dir, "tables.md")
    with open(tables_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return tables_path


def write_probing_json(probing_dir, model_cfg, probe_cfg, val_layers, best_loss_layer, best_mae_layer, source_weights=None):
    """Writes probing configuration, best-layer indices, and validation metrics to JSON.

    Args:
        probing_dir: Directory where probing_results.json will be written.
        model_cfg: Model configuration dataclass used for probing.
        probe_cfg: Probing configuration dataclass.
        val_layers: List of per-layer validation metric dictionaries for layers 0..L.
        best_loss_layer: Layer index achieving the lowest validation loss.
        best_mae_layer: Layer index achieving the lowest validation MAE.
        source_weights: Optional checkpoint path when probing a fine-tuned model.

    Returns:
        Path to the written probing_results.json file.
    """
    os.makedirs(probing_dir, exist_ok=True)
    record = {
        "model_name": model_cfg.model_name,
        "source_weights": source_weights,
        "probing_config": asdict(probe_cfg),
        "model_config": asdict(model_cfg),
        "best_layer_by_val_loss": best_loss_layer,
        "best_layer_by_val_mae": best_mae_layer,
        "validation_layers": val_layers,
    }
    output_path = os.path.join(probing_dir, "probing_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(_clean_value(record), f, indent=2)
    return output_path


def write_probing_tables(probing_dir, test_layers, best_mae_layer, model_cfg=None, probe_cfg=None, test_data_path=None, source_weights=None):
    """Formats per-layer held-out test probing metrics as Markdown tables in tables.md.

    Highlights the layer selected by best validation MAE and appends dataset reference baselines
    when available.

    Args:
        probing_dir: Directory where tables.md will be written.
        test_layers: List of per-layer test metric dictionaries for layers 0..L.
        best_mae_layer: Layer index achieving the lowest validation MAE.
        model_cfg: Optional model configuration for metadata context.
        probe_cfg: Optional probing configuration for metadata context.
        test_data_path: Optional path string to the evaluated test dataset.
        source_weights: Optional checkpoint path when probing a saved model.

    Returns:
        Path to the written tables.md file.
    """
    os.makedirs(probing_dir, exist_ok=True)
    lines = ["# Layer-Wise Probing — Test Set Results", ""]

    context = []
    if model_cfg is not None:
        context.append(f"- **Model:** `{model_cfg.model_name}`")
        context.append(f"- **Seed:** `{model_cfg.seed}`")
    if source_weights:
        context.append(f"- **Source:** `{source_weights}`")
    if probe_cfg is not None:
        context.append(f"- **Backend:** `{probe_cfg.backend}`")
        context.append(f"- **Task:** `{probe_cfg.task_type}`")
        context.append(f"- **Pooling:** `{probe_cfg.pooling}`")
    if best_mae_layer is not None:
        context.append(f"- **Best Val-MAE Layer:** `{best_mae_layer}`")
    if test_data_path:
        context.append(f"- **Test Dataset:** `{test_data_path}`")
    if context:
        lines.extend(context)
        lines.append("")

    has_baselines = bool(test_layers) and "baseline_median_mae" in test_layers[0]
    lines.append("## Per-Layer Test Performance")
    lines.append("")
    if has_baselines:
        lines.append("| Layer | Stage | Test Loss | MAE | MdAE | Macro-MAE | Pred Std | vs. Median (%) | SA (%) |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    else:
        lines.append("| Layer | Stage | Test Loss | MAE | MdAE | Macro-MAE | Pred Std |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")

    for row in test_layers:
        is_best = row["layer"] == best_mae_layer
        layer_lbl = f"**{row['layer']}**" if is_best else str(row["layer"])
        stage_lbl = f"**{row['stage']}**" if is_best else row["stage"]
        base_cols = (
            f"| {layer_lbl} | {stage_lbl} | {row['loss']:.4f} | {row['mae']:.4f} "
            f"| {row['mdae']:.4f} | {row['macro_mae']:.4f} | {row['pred_std']:.4f} |"
        )
        if has_baselines:
            base_cols += f" {row['improvement_vs_median_pct']:+.2f}% | {row['sa']:.2f}% |"
        lines.append(base_cols)

    if has_baselines:
        ref = test_layers[0]
        lines.extend([
            "",
            "## Reference Baselines",
            "",
            "| Metric | Value |",
            "| --- | --- |",
            f"| Samples (n) | {ref['n']} |",
            f"| Median Baseline MAE | {ref['baseline_median_mae']:.4f} |",
            f"| Mean Baseline MAE | {ref['baseline_mean_mae']:.4f} |",
        ])

    tables_path = os.path.join(probing_dir, "tables.md")
    with open(tables_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return tables_path
