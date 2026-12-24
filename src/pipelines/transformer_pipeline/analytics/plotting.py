import math
import os
import matplotlib
matplotlib.use("Agg") # Headless backend for SSH / cluster nodes without a display
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def plot_loss_curve(history, best_epoch, save_path):
    """Plots training and validation loss curves across epochs and saves the figure as PNG.

    Marks the best-performing validation epoch with a vertical dashed line when provided.

    Args:
        history: List of per-epoch metric dictionaries containing 'epoch', 'train_loss', and 'val_loss'.
        best_epoch: 1-based epoch index achieving the lowest validation MAE.
        save_path: Destination filesystem path for the output PNG file.

    Returns:
        Path to the saved PNG file.
    """
    epochs = [row["epoch"] for row in history]
    train_losses = [row["train_loss"] for row in history]
    val_losses = [row["val_loss"] for row in history]
    marker = "o" if len(epochs) <= 30 else None

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_losses, label="Train Loss", marker=marker, linewidth=2)
    ax.plot(epochs, val_losses, label="Val Loss", marker=marker, linewidth=2)
    if best_epoch and best_epoch >= 1:
        ax.axvline(best_epoch, color="gray", linestyle="--", linewidth=1.2, label=f"Best Epoch ({best_epoch})")

    ax.set_title("Training and Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, alpha=0.3)
    ax.legend()

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_val_mae_curve(history, head_type, best_epoch, save_path):
    """Plots validation MAE across epochs and saves the figure as PNG.

    Plots story-point MAE on the primary y-axis and, for ordinal heads with valid rank metrics,
    overlays rank MAE on a secondary right y-axis.

    Args:
        history: List of per-epoch metric dictionaries containing validation MAE series.
        head_type: Active model head variant ('coral' or 'regression').
        best_epoch: 1-based epoch index achieving the lowest validation MAE.
        save_path: Destination filesystem path for the output PNG file.

    Returns:
        Path to the saved PNG file.
    """
    epochs = [row["epoch"] for row in history]
    point_maes = [row["val_mae_points"] for row in history]
    marker = "o" if len(epochs) <= 30 else None

    fig, ax1 = plt.subplots(figsize=(8, 5))
    line_pts = ax1.plot(epochs, point_maes, color="tab:blue", marker=marker, linewidth=2, label="Val MAE (Points)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("MAE (Story Points)", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.grid(True, alpha=0.3)

    lines = list(line_pts)
    rank_values = [row.get("val_mae_rank") for row in history]
    has_ranks = head_type == "coral" and any(v is not None and not math.isnan(v) for v in rank_values)
    if has_ranks:
        ax2 = ax1.twinx()
        line_rank = ax2.plot(epochs, rank_values, color="tab:orange", marker=marker, linewidth=2, label="Val MAE (Rank)")
        ax2.set_ylabel("MAE (Ordinal Rank)", color="tab:orange")
        ax2.tick_params(axis="y", labelcolor="tab:orange")
        lines.extend(line_rank)

    if best_epoch and best_epoch >= 1:
        line_best = ax1.axvline(best_epoch, color="gray", linestyle="--", linewidth=1.2, label=f"Best Epoch ({best_epoch})")
        lines.append(line_best)

    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="best")
    ax1.set_title("Validation MAE Over Epochs")

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def save_training_plots(history, head_type, best_epoch, plots_dir):
    """Generates and saves all standard training curve PNGs into the run plots directory.

    Args:
        history: List of per-epoch training and validation metric dictionaries.
        head_type: Active model head variant ('coral' or 'regression').
        best_epoch: 1-based epoch index achieving the lowest validation MAE.
        plots_dir: Output directory where PNG plot files are saved.

    Returns:
        Dictionary mapping plot keys ('loss_curve', 'val_mae_curve') to output file paths,
        or an empty dictionary when history is empty.
    """
    if not history:
        return {}
    os.makedirs(plots_dir, exist_ok=True)
    loss_path = plot_loss_curve(history, best_epoch, os.path.join(plots_dir, "loss_curve.png"))
    mae_path = plot_val_mae_curve(history, head_type, best_epoch, os.path.join(plots_dir, "val_mae_curve.png"))
    return {"loss_curve": loss_path, "val_mae_curve": mae_path}


def plot_probing_curve(layer_rows, val_key, test_key, ylabel, title, best_layer, save_path):
    """Plots a probing metric across backbone layers and saves the figure as PNG.

    Overlays the validation curve with an optional test curve and marks the best layer with a
    vertical dashed line.

    Args:
        layer_rows: List of per-layer metric dictionaries ordered by integer layer index.
        val_key: Dictionary key for the validation metric series.
        test_key: Optional dictionary key for the test metric series.
        ylabel: Label for the vertical axis.
        title: Chart title string.
        best_layer: Optional integer layer index highlighted with a vertical marker.
        save_path: Destination filesystem path for the output PNG file.

    Returns:
        Path to the saved PNG file.
    """
    layers = [row["layer"] for row in layer_rows]
    val_vals = [row[val_key] for row in layer_rows]
    marker = "o" if len(layers) <= 50 else None

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(layers, val_vals, label="Validation", marker=marker, linewidth=2)
    if test_key and any(row.get(test_key) is not None for row in layer_rows):
        test_vals = [row.get(test_key) for row in layer_rows]
        ax.plot(layers, test_vals, label="Test", marker=marker, linewidth=2)
    if best_layer is not None:
        ax.axvline(best_layer, color="gray", linestyle="--", linewidth=1.2, label=f"Best Layer ({best_layer})")

    ax.set_title(title)
    ax.set_xlabel("Layer (0 = Embeddings, 1..L = Transformer Blocks)")
    ax.set_ylabel(ylabel)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, alpha=0.3)
    ax.legend()

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def save_probing_plots(val_layers, best_loss_layer, best_mae_layer, plots_dir, test_layers=None):
    """Generates and saves layer-wise MAE and loss curve PNGs for a probing run.

    Args:
        val_layers: List of per-layer validation metric dictionaries.
        best_loss_layer: Layer index achieving the lowest validation loss.
        best_mae_layer: Layer index achieving the lowest validation story-point MAE.
        plots_dir: Output directory where probing PNG plots are saved.
        test_layers: Optional list of per-layer test metric dictionaries.

    Returns:
        Dictionary mapping plot keys ('layer_mae_curve', 'layer_loss_curve') to output file paths,
        or an empty dictionary when validation rows are empty.
    """
    if not val_layers:
        return {}
    test_by_layer = {row["layer"]: row for row in (test_layers or [])}
    merged = []
    for row in val_layers:
        t_row = test_by_layer.get(row["layer"], {})
        merged.append({
            "layer": row["layer"],
            "val_mae": row["mae"],
            "test_mae": t_row.get("mae"),
            "val_loss": row["loss"],
            "test_loss": t_row.get("loss"),
        })

    os.makedirs(plots_dir, exist_ok=True)
    mae_path = plot_probing_curve(
        merged,
        "val_mae",
        "test_mae",
        "MAE (Story Points)",
        "Layer-Wise Probing MAE",
        best_mae_layer,
        os.path.join(plots_dir, "layer_mae_curve.png"),
    )
    loss_path = plot_probing_curve(
        merged,
        "val_loss",
        "test_loss",
        "Loss",
        "Layer-Wise Probing Loss",
        best_loss_layer,
        os.path.join(plots_dir, "layer_loss_curve.png"),
    )
    return {"layer_mae_curve": mae_path, "layer_loss_curve": loss_path}


def plot_ablation_mae(rows, mode, save_path):
    """Plots how much the test MAE changes without each component and saves the figure as PNG.

    The zero line is the baseline. Bars to the right mean that the error rises without the component, so it
    contributes. Whiskers show the 95% confidence interval; if one crosses zero, the effect is unclear.

    Args:
        rows: List of summary rows, starting with the baseline.
        mode: Ablation mode ('training' or 'inference').
        save_path: Destination filesystem path for the output PNG file.

    Returns:
        Path to the saved PNG file.
    """
    baseline, ablations = rows[0], rows[1:]
    deltas = [row["test"]["delta_mae"] for row in ablations]
    intervals = [row["test"]["delta_mae_ci"] or [delta, delta] for row, delta in zip(ablations, deltas)] # A single run has no interval
    colors = ["#257de0" if delta >= 0 else "#ec4647" for delta in deltas]

    fig, ax = plt.subplots(figsize=(9, 1.8 + 0.35 * len(ablations)))
    ax.barh(range(len(ablations)), deltas, height=0.6, color=colors, zorder=2)
    for i, (delta, (low, high)) in enumerate(zip(deltas, intervals)):
        if high > low:
            ax.plot([low, high], [i, i], color="#666666", linewidth=1.2, marker="|", markersize=7, zorder=4)
        tip = max(high, delta) if delta >= 0 else min(low, delta)
        ax.annotate(f"{delta:+.3f}", (tip, i), xytext=(5 if delta >= 0 else -5, 0), textcoords="offset points", ha="left" if delta >= 0 else "right", va="center", fontsize=9)
    ax.axvline(0, color="#666666", linewidth=1.2, zorder=3)

    ax.set_yticks(range(len(ablations)), [row["name"] for row in ablations])
    ax.invert_yaxis() # Largest contribution on top
    ax.margins(x=0.15)
    ax.set_title(f"{mode.capitalize()} Ablation (Baseline Test MAE: {baseline['test']['mae']:.3f})")
    ax.set_xlabel("Change in Test MAE Without the Component (Story Points)")
    ax.grid(True, axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color="#257de0"), plt.Rectangle((0, 0), 1, 1, color="#ec4647"), plt.Line2D([], [], color="#666666", linewidth=1.2, marker="|", markersize=7)]
    ax.legend(handles, ["Worse without it", "Better without it", "95% confidence interval"], loc="upper center", bbox_to_anchor=(0.5, -0.9 / fig.get_figheight()), ncol=3, frameon=False)

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path
