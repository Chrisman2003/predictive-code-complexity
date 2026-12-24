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
    pooling.py              SequencePooler (cls, eos, mean, max, self-attentive, qformer)
    heads.py                CoralHead and MLP head builder
    checkpoint.py           Versioned checkpoint persistence (save_weights, load_weights)
  training/
    __init__.py
    losses.py               CoralOrdinalLoss
    trainer.py              EarlyStopping, TransformerTrainer, fit, and run artifact helpers
    tuner.py                Optuna HyperparameterTuner (TPE / Grid Search) and tune_and_fit entrypoint
  inference/
    __init__.py
    intervals.py            Conformal prediction intervals for single stories
    predictor.py            TransformerPredictor and standalone predict/predict_proba/evaluate helpers
  analytics/
    __init__.py
    plotting.py             Headless Matplotlib epoch & probing curves and the ablation bar chart
    reporting.py            Run directory naming, run_config.json, probing_results.json, ablation_summary.json, and Markdown tables
  validation/
    __init__.py
    config.py               ProbingConfig and AblationConfig
    ablation.py             TrainingAblator (retrain without a component) and InferenceAblator (remove it from a trained model)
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
4. **Early stopping and model selection.** Training stops when validation loss has not improved for `--patience` epochs. The weights of the **best epoch** (lowest validation MAE in story points, ties decided by the lower loss) are restored before saving, not the last epoch's.
5. **Diagnostics.** Each epoch prints train/validation loss, validation MAE in story points and in ranks, and the spread of the predictions. A warning appears if predictions collapse to a single value.


## Evaluation
After training, the CLI prints metrics on the validation set (and the test set with `--test-data`). All are in **raw story points**, so they are comparable with the effort-estimation literature:
- **MAE** and **MdAE** (mean and median absolute error)
- **macro-MAE**, the mean of the per-true-value MAEs, which a constant predictor scores badly on
- **SA**, standardized accuracy against random guessing
- **Median and mean baselines** (a predictor that always outputs the training median or mean) and the percentage improvement over the median baseline

The MAE and the improvement over the median baseline come with a **95% confidence interval** in brackets, also written to `tables.md`. It shows where the value would plausibly fall with other test stories (10,000 bootstrap resamples). If the interval of the improvement includes 0%, the model is not shown to beat the median baseline. The interval does not cover the randomness of training; that needs several seeds.

Always read the model's MAE next to the baseline line. On small, noisy datasets, always predicting the median is a strong baseline that is easy to match without learning anything.


### Prediction intervals
`predict --story` prints a range of plausible story points next to the prediction, e.g. `90% Prediction Interval: 1 to 5`. The range comes from **split conformal prediction**: after training, the errors on the validation set are stored in `best_model.pt`, and the range is made just wide enough to cover 90% of them. It works with both heads: regression ranges have a constant width in the training space (with `log1p`, larger estimates get wider ranges), CORAL ranges follow the predicted probabilities.

The test evaluation reports how many stories the ranges really cover and how wide they are. Compare them with the printed fixed range, which is the same for every story: a model is only informative if its ranges are narrower at a similar coverage.
- **Coverage level:** `INTERVAL_COVERAGE` in `config.py`. Changing it needs no retraining.
- **Average, not per size:** rare large stories are usually covered less often than 90%.
- **Similar data only:** the coverage holds for stories like those in the validation set. For another project, call `TransformerPredictor.calibrate()` with labelled stories from it.
- **Rounded points:** coverage refers to the true points rounded to the scale. Checkpoints trained before this feature have no intervals.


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
| `.../tuning_summary.json` | Optuna study summary and per-trial validation MAEs (when `--tune` is enabled) |
| `.../tables.md` | held-out test set evaluation metrics and baseline comparisons formatted as Markdown tables |

Checkpoints written before version 3 use an incompatible structure and cannot be loaded. Retrain to produce a new one.


## Hyperparameter tuning
`--tune` runs **Optuna** hyperparameter optimization (lowest validation MAE wins) before final training, configured entirely through `TuningSearchSpace` in `config.py`:
- **Sampler (`sampler`, `"tpe"` or `"grid"`, default `"tpe"`):**
  - `tpe`: Bayesian search (`TPESampler`) over the full ranges below, running for `n_trials` trials.
  - `grid`: Exhaustive Cartesian search (`GridSampler`) over all combinations (`n_trials` is ignored). Continuous ranges are reduced to `grid_points` values. With the default space this is thousands of trials, so narrow it first.
- **Search space:** every hyperparameter is one of three kinds:
  - `FloatRange(low, high, log=False, grid_points=3)`: continuous, e.g. learning rates, weight decay and dropout.
  - `IntRange(low, high, step=1)`: discrete, e.g. `mlp_head_depth` (0 to 3 hidden layers) and `mlp_head_width` (128 to 512 in steps of 128).
  - `Choices((a, b, ...))`: unordered options, e.g. `batch_size`.
- **Head size:** without tuning, `mlp_head_depth` is 0: the output layer sits directly on the pooled embedding. `mlp_head_width` applies to every hidden layer, and `tpe` skips it when it samples a depth of 0.
- **Fine-tuning-aware space:** `backbone_lr` is automatically omitted when `--fine-tune fullfreeze` is active.
- **Pruning (`use_pruner`):** Enables Optuna's `MedianPruner` to compare validation MAE after each epoch and terminate unpromising trials early.
- **Always resumable:** Trials are saved to a temporary SQLite database under `<run_dir>/checkpoints/`, so rerunning the same command resumes after the last finished trial. If the final training is interrupted, rerunning the same command skips tuning and continues that training from its checkpoint. The database is deleted automatically once the final training completes. Changing the settings, search space or data starts a new study; raising `n_trials` extends the existing one.

Tuning trials write no checkpoints; an interrupted trial restarts from its first epoch. After tuning completes, the winning configuration is retrained with the full epoch and patience settings and only the final `checkpoints/best_model.pt` is kept.


## Layer-wise probing
`predict-complexity probe` evaluates how much complexity signal is linearly decodable at every layer (embedding layer `0` through top transformer block `L`) in a **single frozen forward pass**, detaching each hidden state before attaching independent linear probes:
- **`--backend pytorch` (default):** Strictly linear `CoralHead` (ordinal) or `RegressionHead` (regression) trained jointly across all detached layers with independent per-layer early stopping.
- **`--backend sklearn`:** `StandardScaler` + `LogisticRegression` (classification) or `StandardScaler` + `LinearRegression` (with automatic `Ridge` fallback when features are rank-deficient).
- Works on both pretrained backbones (`--model`) and saved checkpoints (`--checkpoints`).
- Writes artifacts under `results/<model>/probing/` (`probing_results.json` with validation pass metrics, `tables.md` with per-layer test pass metrics, and `plots/layer_mae_curve.png` / `plots/layer_loss_curve.png`).


## Ablation
Tuning searches for the best configuration. `predict-complexity ablate` takes that finished configuration from a checkpoint, removes one component at a time and measures how much the MAE changes:

| | `--mode training` | `--mode inference` |
|---|---|---|
| Question | Does this design choice help the model learn better? | Does this trained model rely on this input or component? |
| Method | retrains the configuration without the component | evaluates the trained weights without the component |
| Examples | no LLRD, mean pooling, no `log1p`, no dropout, no fine-tuning | title only, no code, shuffled words, skipped transformer blocks, uniform pooling, LoRA off |
| Cost | (applicable ablations + baseline) × seeds full trainings | one evaluation per ablation and random seed, one per block for `skip_blocks`; no training |

- **Configuration:** `AblationConfig` in `validation/config.py` lists the ablations and sets the number of seeds (`num_seeds`). Add a training ablation as `"name": {"<TrainingConfig field>": value}`. Entries that cannot affect the baseline are skipped, e.g. `no_llrd` with `fullfreeze` or `no_target_transform` with the CORAL head.
- **Fair comparison (training):** the baseline is retrained with the same seeds, and each Δ is computed per seed. Use the same `--gpus` as in the original training, because it changes the effective batch size.
- **Confidence intervals:** every Δ MAE has a 95% interval, and a component is only marked **helps** or **hurts** if the interval of the test Δ excludes 0. In training mode it covers the seeds (t-interval, use at least 5 seeds), in inference mode the choice of stories (paired bootstrap).
- **Resumable (training):** rerun the same command after an interruption. Finished runs are reused from `ablation_summary.json` and the interrupted run continues from its last epoch. Delete that file to start over, e.g. after changing the training code.
- **Reference point (inference):** `mismatched_stories` gives every issue the text of another one. An ablation that comes close to its MAE has removed most of what the model uses.

Artifacts are written to `<run_dir>/ablation/<mode>/`:
- `ablation_summary.json`: baseline configuration, metrics and Δ MAE of every ablation
- `ablation_table.md`: comparison table with each component's contribution
- `plots/ablation_mae.png`: change in test MAE against the baseline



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

STAGE E: The True CORAL Head (The Output, with the default mlp_head_depth = 0)
  - Action : Pooled tensor multiplied by shared weight vector (compressing 
             768 to 1). K-1 biases are then broadcasted to create thresholds.
  - Format : 2D floating-point tensor (Logits)
  - Shape  : (B, K-1) -> (32, 6)
