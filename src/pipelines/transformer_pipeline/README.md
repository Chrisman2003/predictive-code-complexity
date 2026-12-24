# TRANSFORMER PIPELINE
Estimate Agile **story points** from the text of an issue by fine-tuning a pretrained transformer.
- **Input:** issue text (title and description as one string).
- **Output:** story points on a Fibonacci-style scale, by default `1, 2, 3, 5, 8, 13, 20`.
- **Backbones:** any Hugging Face encoder or decoder. The defaults target `microsoft/codebert-base`; decoder-only models such as `gpt2` are supported.
- **Two output heads:** an ordinal classification head (CORAL, the default) or a scalar regression head.
- **Built for small datasets** (hundreds to a few thousand labelled issues): two-phase fine-tuning, layer-wise learning-rate decay, early stopping, and restoring the best epoch.
This package is the training and inference engine behind the `predict-complexity predict` command.


## Package structure
```
src/pipelines/transformer_pipeline/
  __init__.py               Top-level plug-and-play exports
  config.py                 Dataclasses for model, training, and tuning search spaces
  dataset/
    __init__.py
    ingestion.py            External ETL, repo fetching, static analysis, mining, and file loading
    dataset.py              StoryPointDataset, build_tokenizer, and make_dataset helpers
    collation.py            OrdinalDataCollator for dynamic batch padding
    augmentations.py        Placeholder for text/story augmentations
  models/
    __init__.py
    architecture.py         TransformerArchitecture with freezing and LLRD parameter grouping
    pooling.py              SequencePooler (cls, eos, mean, max, self-attentive)
    heads.py                CoralHead and MLP head builder
    checkpoint.py           Versioned checkpoint persistence (save_weights, load_weights)
  training/
    __init__.py
    losses.py               CoralOrdinalLoss
    trainer.py              EarlyStopping, TransformerTrainer, fit, and run artifact helpers
    tuner.py                Optuna HyperparameterTuner (TPE / Grid Search) and tune_and_fit entrypoint
  inference/
    __init__.py
    predictor.py            TransformerPredictor and standalone predict/predict_proba/evaluate helpers
  analytics/
    __init__.py
    plotting.py             Headless Matplotlib epoch & probing curves (loss_curve.png, val_mae_curve.png, layer_*.png)
    reporting.py            Run directory naming, run_config.json, probing_results.json, and Markdown tables.md
  validation/
    __init__.py
    probing.py              Single-forward-pass layer-wise prober (PyTorch linear or sklearn logistic/linear/ridge)
```


## Data format
Training, validation and test files are JSON (or JSONL / CSV) with one record per issue:
```json
[
  {"story": "Add retry logic to the scheduler when an agent disconnects", "points": 3.0},
  {"story": "Fix NPE in the log rotation path", "points": 1.0}
]
```
- Records with a missing story or a missing/NaN `points` value are skipped, and the count is printed.
- **Ordinal head:** each point value is snapped to the nearest scale value (ties go to the lower one, for example 4 → 3, 6 → 5, 40 → 21) to form the training label. Metrics are still computed against the original, unsnapped points.
- **Regression head:** the original point value is the target, so it is not limited to the scale.


## Training protocol
1. **Phase A, frozen backbone.** For the first `--freeze-epochs` epochs only the randomly initialised head trains. The backbone runs in eval mode, so dropout does not add noise to its features.
2. **Phase B, full fine-tuning.** The backbone is unfrozen. Learning rates use **layer-wise decay (LLRD)**: the head has its own rate, the top transformer block gets the backbone rate, and each lower block gets a smaller one, with the embeddings lowest. This protects the pretrained lower layers. Biases and normalisation weights get no weight decay.
3. **Schedule.** Each phase has its own linear warmup (a fraction of that phase's steps). Phase B then follows a cosine decay to zero over the remaining steps. The freeze state is derived from the epoch number, so a resumed run is always correct. `--resume-path` reuses the hyperparameters saved in the checkpoint; explicitly passed flags override them.
4. **Early stopping and model selection.** Training stops when validation loss has not improved for `--patience` epochs. The weights of the **best epoch** (lowest validation loss) are restored before saving, not the last epoch's.
5. **Diagnostics.** Each epoch prints train/validation loss, validation MAE in story points and in ranks, and the spread of the predictions. A warning appears if predictions collapse to a single value.


## Evaluation
After training, the CLI prints metrics on the validation set (and the test set with `--test-data`). All are in **raw story points**, so they are comparable with the effort-estimation literature:
- **MAE** and **MdAE** (mean and median absolute error)
- **macro-MAE**, the mean of the per-true-value MAEs, which a constant predictor scores badly on
- **SA**, standardized accuracy against random guessing
- **Median and mean baselines** (a predictor that always outputs the training median or mean) and the percentage improvement over the median baseline

Always read the model's MAE next to the baseline line. On small, noisy datasets, always predicting the median is a strong baseline that is easy to match without learning anything.


## Outputs
Every training or tuning run writes its artifacts into a single directory under `results/` (or `--run-dir`):

| Path | Content |
|---|---|
| `results/<model>/` | one folder per model (or `--run-dir`) |
| `.../checkpoints/best_model.pt` | single final self-contained checkpoint (stores architecture, configs, scale, tokenizer name, max length) |
| `.../checkpoints/checkpoint_latest_<timestamp>.pt` | rolling resume checkpoint written after every training epoch (weights, optimizer, random state, configuration); **deleted automatically** when training completes cleanly |
| `.../plots/loss_curve.png` | train vs. validation loss across epochs with best-epoch marker |
| `.../plots/val_mae_curve.png` | validation story-point MAE (plus rank MAE for `coral`) across epochs with best-epoch marker |
| `.../run_config.json` | hyperparameters, distributed settings, validation pass metrics, and per-epoch history |
| `.../tuning_summary.json` | Optuna study summary and per-trial validation losses (when `--tune` is enabled) |
| `.../tables.md` | held-out test set evaluation metrics and baseline comparisons formatted as Markdown tables |

Checkpoints written before version 3 use an incompatible structure and cannot be loaded. Retrain to produce a new one.


## Hyperparameter tuning
`--tune` runs **Optuna** hyperparameter optimization before final training, configured through `TuningSearchSpace` in `config.py` and CLI flags:
- **Sampler (`--tune-sampler {tpe,grid}`, default `tpe`):**
  - `tpe`: Bayesian search (`TPESampler`) over continuous `[min, max]` ranges for float hyperparameters (log-scale for learning rates and weight decay, linear for dropout) and categorical choices for integer parameters (`mlp_head_width`, `batch_size`), running for `--n-trials` trials.
  - `grid`: Exhaustive Cartesian search (`GridSampler`) over all discrete candidate lists (`--n-trials` is ignored).
- **Fine-tuning-aware space:** `backbone_lr` is automatically omitted when `--fine-tune fullfreeze` is active.
- **Pruning (`--tune-pruner`):** Enables Optuna's `MedianPruner` to report validation loss after each epoch and terminate unpromising trials early.
- **Resumable SQLite storage (`--tune-sqlite`):** Persists trials to a temporary SQLite database under `<run_dir>/checkpoints/` so rerunning the same command resumes after the last finished trial. If the final training is interrupted, rerunning the same command skips tuning and continues that training from its checkpoint. The database is deleted automatically once the final training completes.

Tuning trials write no checkpoints; an interrupted trial restarts from its first epoch. After tuning completes, the winning configuration is retrained with the full epoch and patience settings and only the final `checkpoints/best_model.pt` is kept.


## Layer-wise probing
`predict-complexity probe` evaluates how much complexity signal is linearly decodable at every layer (embedding layer `0` through top transformer block `L`) in a **single frozen forward pass**, detaching each hidden state before attaching independent linear probes:
- **`--backend pytorch` (default):** Strictly linear `CoralHead` (ordinal) or `RegressionHead` (regression) trained jointly across all detached layers with independent per-layer early stopping.
- **`--backend sklearn`:** `StandardScaler` + `LogisticRegression` (classification) or `StandardScaler` + `LinearRegression` (with automatic `Ridge` fallback when features are rank-deficient).
- Works on both pretrained backbones (`--model`) and saved checkpoints (`--weights`).
- Writes artifacts under `results/<model>/probing/` (`probing_results.json` with validation pass metrics, `tables.md` with per-layer test pass metrics, and `plots/layer_mae_curve.png` / `plots/layer_loss_curve.png`).



=================================================================================================================================
     TENSOR PROCESSING THROUGHOUT ARCHITECTURE (TRANSFORMER BACKBONE) + (OUTPUT HEAD) (Assuming Batch=32, Seq=512, Dim=768)
=================================================================================================================================
# General Transformer Computation Chain:  INPUT TENSOR -> Embedding -> Encoder/Decoder Blocks -> Pooling -> Head -> OUTPUT TENSOR
**Encoder-Only Transformer Block Outline** : NORMAL Self-Attention -> Residual -> LayerNorm -> Feedforward -> Residual -> LayerNorm
**Decoder-Only Transformer Block Outline** : MASKED Self-Attention -> Residual -> LayerNorm -> Feedforward -> Residual -> LayerNorm

# Tensor ProcessFlow
STAGE A: Tokenization (The Input)
- Format : 2D matrix of integers
- Shape  : (B, S) 
- Example: [[101, 4532, 883, 102, 0, 0, ...]]

STAGE B: The Embedding Layer (The Dictionary Lookup)
  - Action : Replaces integer IDs with 768-dim vectors + positional vectors.
  - Format : 3D floating-point tensor
  - Shape  : (B, S, D) -> (32, 512, 768)

STAGE C: The 12 Transformer Blocks (The Engine)
  - Action : Attention & feed-forward math. Dimensionality is preserved. Output of Layer N is the exact input shape of Layer N+1.
  - Format : 3D floating-point tensor (Hidden States)
  - Shape  : (B, S, D) -> (32, 512, 768) 

STAGE D: The Pooler (The Bottleneck)
  - Action : [CLS] extraction or a different pooling Version. Collapses the 512 words into a single 768-dimensional summary vector.
  - Format : 2D floating-point tensor
  - Shape  : (B, D) -> (32, 768)

STAGE E: The True CORAL Head (The Output)
  - Action : Pooled tensor multiplied by shared weight vector (compressing 
             768 to 1). K-1 biases are then broadcasted to create thresholds.
  - Format : 2D floating-point tensor (Logits)
  - Shape  : (B, K-1) -> (32, 6)
