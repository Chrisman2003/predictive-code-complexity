"""
Global Command Line Interface for Predictive Code Complexity.
Routes commands to the ranking, prediction, and generative pipelines.
"""
import argparse
import os
import sys
from typing import Dict
from src.pipelines.transformer_pipeline.dataset import (
    build_tokenizer,
    load_dataset_file,
    run_extraction_pipeline,
    run_mining_pipeline,
)
from src.pipelines.transformer_pipeline.analytics import write_test_tables
from src.pipelines.transformer_pipeline.inference import TransformerPredictor
from src.pipelines.transformer_pipeline.models import load_resume_config
from src.pipelines.transformer_pipeline.training import tune_and_fit, setup_distributed, cleanup_distributed
from src.pipelines.transformer_pipeline.training.distributed import select_gpus
from src.pipelines.transformer_pipeline.validation import run_ablation, run_probing
from src.pipelines.ranking_pipeline.pipeline import run_ranking_pipeline
from src.pipelines.transformer_pipeline.config import INTERVAL_COVERAGE, ModelConfig, TrainingConfig, TuningSearchSpace, DistributedConfig
from src.pipelines.transformer_pipeline.validation.config import ProbingConfig


def print_metrics(title: str, m: Dict[str, float]) -> None:
    """Pretty-print the dict returned by TransformerPredictor.evaluate(). Brackets are 95% confidence intervals."""
    print(f"--- {title} (n={m['n']}) ---")
    print(f"MAE {m['mae']:.3f} [{m['mae_ci'][0]:.3f}, {m['mae_ci'][1]:.3f}] | MdAE {m['mdae']:.3f} | macro-MAE {m['macro_mae']:.3f} | pred std {m['pred_std']:.3f}")
    if "baseline_median_mae" in m:
        ci = m.get("improvement_vs_median_ci")
        print(f"Median baseline MAE {m['baseline_median_mae']:.3f} | Mean baseline MAE {m['baseline_mean_mae']:.3f} "
              f"| improvement vs median {m['improvement_vs_median_pct']:+.1f}%{f' [{ci[0]:+.1f}%, {ci[1]:+.1f}%]' if ci else ''} | SA {m['sa']:.1f}%")
    if "interval_coverage_pct" in m:
        ci = m["interval_coverage_ci"]
        print(f"{m['interval_target_pct']:.0f}% prediction intervals: contain the true points for {m['interval_coverage_pct']:.1f}% [{ci[0]:.1f}%, {ci[1]:.1f}%] of stories "
              f"| mean width {m['interval_width']:.1f} of {m['interval_max_width']} scale values")
    if "fixed_interval" in m:
        low, high = m["fixed_interval"]
        print(f"Same range for every story ({low:g} to {high:g}): {m['fixed_interval_coverage_pct']:.1f}% of stories | width {m['fixed_interval_width']:.1f}")


def _in_torchrun_worker() -> bool:
    """True when this process was spawned by torchrun (prevents recursive relaunching)."""
    return "LOCAL_RANK" in os.environ


def prepare_gpus(args, training):
    """Selects idle GPUs for this run, validates --gpus, and defaults the strategy to DDP for multi-GPU training.

    Must run before CUDA is initialized. Inference paths always use a single GPU.

    Args:
        args: Parsed CLI arguments with gpus and distributed (updated in place).
        training: Whether this run trains a model.
    """
    import torch

    if args.gpus < 1:
        print("[!] Error: --gpus must be >= 1.")
        sys.exit(1)
    if not training:
        args.gpus = 1

    try:
        select_gpus(args.gpus)
    except RuntimeError as e:
        print(f"[!] Error: {e}")
        sys.exit(1)

    if args.gpus == 1:
        return
    if not torch.cuda.is_available():
        print("[!] Error: --gpus > 1 requires CUDA (NCCL backend).")
        sys.exit(1)
    available = torch.cuda.device_count()
    if args.gpus > available:
        print(f"[!] Error: --gpus {args.gpus} requested but only {available} CUDA device(s) are visible.")
        sys.exit(1)
    if args.distributed == "none":
        print("[!] Error: --distributed none conflicts with --gpus > 1.")
        sys.exit(1)
    if args.distributed is None:
        args.distributed = "ddp"


def launch_torchrun(nproc, strategy):
    """Re-launches the current CLI invocation under torchrun with one worker per GPU.

    Args:
        nproc: Number of worker processes to start.
        strategy: Resolved distributed strategy, passed on so that defaults also reach the workers.
    """
    from torch.distributed.run import main as torchrun_main

    print(f"[*] Launching {nproc} NCCL worker processes via torchrun")
    torchrun_main(["--standalone", f"--nproc-per-node={nproc}", "-m", "src", *sys.argv[1:], "--distributed", strategy])


def setup_parser() -> argparse.ArgumentParser:
    """Sets up the CLI argument parser with sub-commands for each pipeline."""
    parser = argparse.ArgumentParser(
        prog="predict-complexity",
        description="CLI for mapping Problem Descriptions to Code Complexity metrics."
    )
    
    subparsers = parser.add_subparsers(
        title="Pipelines",
        dest="command",
        help="Choose which pipeline to run"
    )

    # ==========================================
    # 1. RANKING PIPELINE SUBCOMMAND
    # ==========================================
    rank_parser = subparsers.add_parser(
        "rank", 
        help="Predict relative complexity ranking of GPU paradigms"
    )
    rank_parser.add_argument(
        "--repo", 
        type=str, 
        required=False,
        help="URL or path to GitHub repository to analyze (Future Integration)"
    )
    rank_parser.add_argument(
        "--model", 
        type=str, 
        default="qwen2.5-coder",
        help="Local Ollama model to use for inference"
    )
    rank_parser.add_argument(
        "--use-few-shot", 
        action="store_true",
        help="Enable few-shot examples in the prompt"
    )

    # ==========================================
    # 2. PREDICTION PIPELINE SUBCOMMAND
    # ==========================================
    predict_parser = subparsers.add_parser(
        "predict", 
        help="Train or predict absolute story point complexity from User Stories"
    )
    
    # Core Pipeline Flags
    predict_parser.add_argument("--train", action="store_true", help="Trigger the training pipeline")
    predict_parser.add_argument("--train-data", type=str, help="Path to training dataset (.json, .jsonl or .csv)")
    predict_parser.add_argument("--val-data", type=str, help="Path to validation dataset (.json, .jsonl or .csv)")
    predict_parser.add_argument("--test-data", type=str, help="Held-out test dataset (.json, .jsonl or .csv); required for --train and written to tables.md")
    predict_parser.add_argument("--tune", action="store_true", help="Run Optuna hyperparameter tuning before training (configured by TuningSearchSpace in config.py). Rerun the same command to resume after an interruption")
    predict_parser.add_argument("--checkpoints", type=str, default=None, help="Path to a trained checkpoint (e.g., results/<run>/checkpoints/best_model.pt) for --story or standalone --test-data")
    predict_parser.add_argument("--story", type=str, help="Single User Story text string to run inference on")

    # ---------------------------------------------------------
    # MODEL CONFIGURATION (Maps directly to ModelConfig)
    # ---------------------------------------------------------
    predict_parser.add_argument("--model", type=str, help="Pre-trained Transformer backbone (default: microsoft/codebert-base, or the checkpoint's model with --resume-path)")
    predict_parser.add_argument("--num-classes", type=int, help="Number of ordinal classes (story points)")
    predict_parser.add_argument("--max-length", type=int, help="Max tokens per story")

    # Execution Context
    predict_parser.add_argument("--seed", type=int, help="Random seed for reproducibility")
    predict_parser.add_argument("--run-dir", type=str, help="Directory for checkpoints and artifacts")
    predict_parser.add_argument("--resume-path", type=str, help="Path to a checkpoint_latest_<timestamp>.pt to resume training from (reuses its saved configuration; explicit flags override it)")

    # ---------------------------------------------------------
    # TRAINING CONFIGURATION (Maps directly to TrainingConfig)
    # ---------------------------------------------------------
    # Structural Hyperparameters
    predict_parser.add_argument("--pooling", type=str, choices=["cls", "eos", "mean", "max", "self-attentive", "qformer"], help="Pooling over backbone outputs")
    predict_parser.add_argument("--head-type", type=str, choices=["coral", "regression"], help="Output head type (ordinal CORAL or continuous regression)")
    predict_parser.add_argument("--regression-loss", type=str, choices=["huber", "mse", "mae"], help="Loss function for the regression head")
    predict_parser.add_argument("--huber-delta", type=float, help="Delta threshold for Huber regression loss")
    predict_parser.add_argument("--target-transform", type=str, choices=["none", "log1p"], help="Target transform applied during regression training")
    predict_parser.add_argument("--mlp-head-depth", type=int, help="Number of hidden layers in the head (default: 0, the output layer sits directly on the pooled embedding)")
    predict_parser.add_argument("--mlp-head-width", type=int, help="Width of every hidden layer in the head (needs --mlp-head-depth of at least 1)")
    predict_parser.add_argument("--activation-fn", type=str, choices=["gelu", "relu", "silu"], help="Activation function in the head")
    predict_parser.add_argument("--dropout-prob", type=float, help="Head dropout probability")
    
    # Optimization Hyperparameters
    predict_parser.add_argument("--batch-size", type=int, help="Training batch size")
    predict_parser.add_argument("--epochs", type=int, help="Total number of training epochs")
    predict_parser.add_argument("--patience", type=int, help="Early-stopping patience (epochs)")
    predict_parser.add_argument("--freeze-epochs", type=int, help="Epochs with a frozen backbone")
    predict_parser.add_argument("--warmup-ratio", type=float, help="Warmup fraction of each phase's steps")
    predict_parser.add_argument("--backbone-lr", type=float, help="Backbone learning rate")
    predict_parser.add_argument("--head-lr", type=float, help="Learning rate of the ordinal head")
    predict_parser.add_argument("--llrd-factor", type=float, help="Per-layer LR decay factor")
    predict_parser.add_argument("--weight-decay", type=float, help="Weight decay for optimizer")
    
    # Freezing Strategy
    predict_parser.add_argument("--fine-tune", type=str, choices=["fullfreeze", "partialfreeze", "unfreeze", "lora", "qlora"], help="Fine-tuning mode (lora/qlora: frozen backbone + trainable low-rank adapters; qlora loads the backbone in 4-bit)")
    predict_parser.add_argument("--unfreeze-layers-from", type=int, help="Layer index to unfreeze from (for partialfreeze)")

    # LoRA / QLoRA (only used with --fine-tune lora/qlora; adapters train with --backbone-lr, typically 1e-4 to 2e-4)
    predict_parser.add_argument("--lora-r", type=int, help="Rank of the LoRA update matrices")
    predict_parser.add_argument("--lora-alpha", type=int, help="LoRA scaling factor (effective scale = alpha / r)")
    predict_parser.add_argument("--lora-dropout", type=float, help="Dropout applied to the LoRA adapter inputs")
    predict_parser.add_argument("--lora-target-modules", type=str, nargs="+", help="Modules receiving adapters: 'all-linear' or names such as query value")

    # Memory / Speed
    predict_parser.add_argument("--gradient-checkpointing", action="store_true", default=None, help="Recompute backbone activations during backward (large models / long sequences)")
    predict_parser.add_argument("--bf16", action="store_true", default=None, help="Run the backbone in bfloat16 mixed precision (Ampere+ GPUs)")

    # Distributed Training (NCCL). --gpus > 1 launches torchrun internally.
    predict_parser.add_argument("--gpus", type=int, default=1, help="Number of GPUs to train on (>1 spawns one worker process per GPU)")
    predict_parser.add_argument("--distributed", type=str, choices=["none", "ddp", "fsdp"], help="Multi-GPU strategy (default: ddp when --gpus > 1)")
    
    # ==========================================
    # 3. GENERATIVE PIPELINE SUBCOMMAND (Placeholder)
    # ==========================================
    generate_parser = subparsers.add_parser(
        "generate", 
        help="Generate synthetic problem descriptions or implementation code"
    )
    generate_parser.add_argument("--repo", type=str, help="GitHub repository")

    # ==========================================
    # 4. DATA EXTRACTION PIPELINE SUBCOMMAND
    # ==========================================
    extract_parser = subparsers.add_parser(
        "extract", 
        help="Extract User Stories and Story Points from Jira or GitHub"
    )
    extract_parser.add_argument(
        "--source", 
        type=str, 
        choices=["github", "jira"], 
        required=True, 
        help="Source platform to extract data from"
    )
    extract_parser.add_argument(
        "--target", 
        type=str, 
        required=True, 
        help="GitHub repo (e.g., 'owner/repo') or Jira Project Key (e.g., 'PROJ')"
    )
    extract_parser.add_argument(
        "--out", 
        type=str, 
        default="data/raw_dataset.json", 
        help="Path to save the extracted JSON dataset"
    )
    extract_parser.add_argument(
        "--split", 
        type=int, 
        nargs=3, 
        metavar=("TRAIN", "VAL", "TEST"),
        help="Space-separated percentages for Train/Val/Test splits (e.g., --split 80 10 10). If provided, it overrides --out."
    )
    # Platform specific arguments
    extract_parser.add_argument("--domain", type=str, help="Jira domain (e.g., yourcompany.atlassian.net)")
    extract_parser.add_argument("--email", type=str, help="Jira account email (or set JIRA_EMAIL env var)")
    extract_parser.add_argument("--token", type=str, help="API token (or set GITHUB_TOKEN / JIRA_API_TOKEN env vars)")

    # ==========================================
    # 5. REPOSITORY MINING SUBCOMMAND
    # ==========================================
    mine_parser = subparsers.add_parser(
        "mine", 
        help="Mine a local git repository to append LOC to an existing dataset"
    )
    mine_parser.add_argument(
        "--data", 
        required=True, 
        help="Path to the extracted JSON dataset (e.g., data/processed/MESOS/mesos_dataset_train.json)"
    )
    mine_parser.add_argument(
        "--repo", 
        required=True, 
        help="Path to the local cloned git repository (e.g., ../mesos)"
    )
    mine_parser.add_argument(
        "--out", 
        help="Optional: Path to save the updated dataset (defaults to overwriting --data)"
    )

    # ==========================================
    # 6. LAYER-WISE PROBING SUBCOMMAND
    # ==========================================
    probe_parser = subparsers.add_parser(
        "probe",
        help="Run single-pass layer-wise representation probing across all backbone layers",
    )
    probe_parser.add_argument("--train-data", type=str, required=True, help="Path to training dataset (.json, .jsonl or .csv)")
    probe_parser.add_argument("--val-data", type=str, required=True, help="Path to validation dataset (.json, .jsonl or .csv)")
    probe_parser.add_argument("--test-data", type=str, required=True, help="Path to test dataset (.json, .jsonl or .csv)")
    probe_parser.add_argument("--model", type=str, default="microsoft/codebert-base", help="Pre-trained Transformer backbone (used when --checkpoints is omitted)")
    probe_parser.add_argument("--checkpoints", type=str, default=None, help="Optional trained checkpoint path to probe instead of a fresh backbone")
    probe_parser.add_argument("--backend", type=str, choices=["pytorch", "sklearn"], help="Probe head backend ('pytorch' linear heads or 'sklearn' logistic/linear regression)")
    probe_parser.add_argument("--task-type", type=str, choices=["coral", "regression"], help="Probing task type (ordinal classification or continuous regression)")
    probe_parser.add_argument("--pooling", type=str, choices=["cls", "eos", "mean", "max"], help="Parameter-free pooling over each layer's token representations")
    probe_parser.add_argument("--regression-loss", type=str, choices=["huber", "mse", "mae"], help="Loss function used when --task-type regression")
    probe_parser.add_argument("--huber-delta", type=float, help="Delta threshold for Huber regression loss")
    probe_parser.add_argument("--target-transform", type=str, choices=["none", "log1p"], help="Target transform applied during regression probing")
    probe_parser.add_argument("--batch-size", type=int, help="Batch size for single-pass feature extraction and PyTorch probing")
    probe_parser.add_argument("--epochs", type=int, help="Maximum epochs per layer when --backend pytorch")
    probe_parser.add_argument("--patience", type=int, help="Per-layer early-stopping patience when --backend pytorch")
    probe_parser.add_argument("--lr", type=float, help="Learning rate for PyTorch linear probe heads")
    probe_parser.add_argument("--weight-decay", type=float, help="Weight decay for PyTorch linear probe heads")
    probe_parser.add_argument("--ridge-alpha", type=float, help="Ridge regularization alpha used when sklearn regression features are rank-deficient")
    probe_parser.add_argument("--max-iter", type=int, help="Maximum solver iterations for sklearn LogisticRegression")
    probe_parser.add_argument("--num-classes", type=int, help="Number of ordinal classes (story points)")
    probe_parser.add_argument("--max-length", type=int, help="Max tokens per story")
    probe_parser.add_argument("--seed", type=int, help="Random seed for reproducibility")
    probe_parser.add_argument("--run-dir", type=str, help="Root output directory (artifacts saved under <run-dir>/probing/)")

    # ==========================================
    # 7. ABLATION SUBCOMMAND
    # ==========================================
    ablate_parser = subparsers.add_parser(
        "ablate",
        help="Measure the contribution of single components by removing them (configured by AblationConfig in validation/config.py)",
    )
    ablate_parser.add_argument("--mode", type=str, choices=["training", "inference"], required=True, help="training: retrain the checkpoint's configuration without a component. inference: remove an input or component from the trained model")
    ablate_parser.add_argument("--checkpoints", type=str, required=True, help="Trained checkpoint used as the baseline (e.g., results/<run>/checkpoints/best_model.pt)")
    ablate_parser.add_argument("--train-data", type=str, help="Path to training dataset (.json, .jsonl or .csv); required for --mode training")
    ablate_parser.add_argument("--val-data", type=str, required=True, help="Path to validation dataset (.json, .jsonl or .csv)")
    ablate_parser.add_argument("--test-data", type=str, required=True, help="Path to test dataset (.json, .jsonl or .csv)")
    ablate_parser.add_argument("--run-dir", type=str, help="Root output directory (default: the checkpoint's run directory; artifacts saved under <run-dir>/ablation/<mode>/)")
    ablate_parser.add_argument("--gpus", type=int, default=1, help="Number of GPUs per training run (--mode training only)")
    ablate_parser.add_argument("--distributed", type=str, choices=["none", "ddp", "fsdp"], help="Multi-GPU strategy (default: ddp when --gpus > 1)")
    return parser


def main():
    """Main entry point for the CLI routing."""
    parser = setup_parser()
    args = parser.parse_args()

    if args.command == "rank":
        print(f"[*] Initializing Ranking Pipeline with model: {args.model}")
        # Note: Eventually, you will pass args.repo to a dataloader here
        run_ranking_pipeline(
            model_name=args.model,
            use_few_shot=args.use_few_shot,
            repo_url=args.repo  # Pass the repo flag down to the pipeline
        )
    elif args.command == "predict":
        weights_path = args.checkpoints

        # torchrun workers inherit the parent's GPU selection via CUDA_VISIBLE_DEVICES
        if not _in_torchrun_worker():
            prepare_gpus(args, training=args.train)

        if args.train:
            if not args.train_data or not args.val_data or not args.test_data:
                print("[!] Error: --train-data, --val-data, and --test-data paths are required for training.")
                sys.exit(1)
                
            # FIXED: Change args.resume to args.resume_path
            if args.resume_path and args.tune:
                print("[!] Error: --resume-path cannot be combined with --tune.")
                sys.exit(1)
            if args.resume_path and not os.path.exists(args.resume_path):
                print(f"[!] Error: Checkpoint not found at {args.resume_path}")
                sys.exit(1)

            if args.fine_tune == "qlora" and args.distributed == "fsdp":
                print("[!] Error: --fine-tune qlora cannot be combined with --distributed fsdp; use --distributed ddp.")
                sys.exit(1)

            if args.gpus > 1 and not _in_torchrun_worker():
                launch_torchrun(args.gpus, args.distributed)
                return

            dist_kwargs = {k: v for k, v in {
                "strategy": args.distributed,
            }.items() if v is not None}
            dist_cfg = DistributedConfig(**dist_kwargs)
            dist_ctx = setup_distributed(dist_cfg)

            try:
                if dist_ctx.is_main:
                    print(f"[*] Loading training data from: {args.train_data}")
                train_stories, train_points = load_dataset_file(args.train_data)

                if dist_ctx.is_main:
                    print(f"[*] Loading validation data from: {args.val_data}")
                val_stories, val_points = load_dataset_file(args.val_data)

                if dist_ctx.is_main:
                    print(f"[*] Loading test data from: {args.test_data}")
                test_stories, test_points = load_dataset_file(args.test_data)

                # Create configs, using argparse values only if explicitly provided. A resumed run starts from its checkpoint's configs.
                saved_model_cfg, saved_train_cfg = load_resume_config(args.resume_path) if args.resume_path else ({}, {})
                model_kwargs = {**saved_model_cfg, **{k: v for k, v in {
                    "model_name": args.model, 
                    "max_length": args.max_length,
                    "num_classes": args.num_classes,
                    "seed": args.seed,
                    "run_dir": args.run_dir, 
                    "resume_path": args.resume_path,
                }.items() if v is not None}}
                model_cfg = ModelConfig(**model_kwargs)
                tokenizer = build_tokenizer(model_cfg.model_name)

                train_kwargs = {**saved_train_cfg, **{k: v for k, v in {
                    "pooling": args.pooling,
                    "head_type": args.head_type,
                    "regression_loss": args.regression_loss,
                    "huber_delta": args.huber_delta,
                    "target_transform": args.target_transform,
                    "mlp_head_depth": args.mlp_head_depth,
                    "mlp_head_width": args.mlp_head_width,
                    "activation_fn": args.activation_fn,
                    "dropout_prob": args.dropout_prob,
                    "batch_size": args.batch_size, 
                    "epochs": args.epochs, 
                    "patience": args.patience, 
                    "freeze_epochs": args.freeze_epochs, 
                    "warmup_ratio": args.warmup_ratio,
                    "backbone_lr": args.backbone_lr, 
                    "head_lr": args.head_lr, 
                    "llrd_factor": args.llrd_factor,
                    "weight_decay": args.weight_decay, 
                    "fine_tune": args.fine_tune,
                    "unfreeze_layers_from": args.unfreeze_layers_from,
                    "lora_r": args.lora_r,
                    "lora_alpha": args.lora_alpha,
                    "lora_dropout": args.lora_dropout,
                    "lora_target_modules": args.lora_target_modules,
                    "gradient_checkpointing": args.gradient_checkpointing,
                    "bf16": args.bf16,
                }.items() if v is not None}}
                train_cfg = TrainingConfig(**train_kwargs)

                tune_cfg = TuningSearchSpace()

                if dist_ctx.is_main:
                    if train_cfg.head_type == "coral" and (
                        args.target_transform not in (None, "none")
                        or args.regression_loss is not None
                        or args.huber_delta is not None
                    ):
                        print("[!] --target-transform / --regression-loss / --huber-delta only apply to "
                              "--head-type regression and are ignored.")
                    if args.mlp_head_width is not None and train_cfg.mlp_head_depth == 0 and not args.tune:
                        print("[!] --mlp-head-width is ignored because the head has no hidden layers. Set --mlp-head-depth to 1 or more.")

                    print(f"[*] Initializing Prediction Pipeline Backbone: {model_cfg.model_name} | Head: {train_cfg.head_type} | Distributed: {dist_ctx.strategy} (world_size={dist_ctx.world_size})")

                    print("================================================================================")
                    print("STARTING STORY POINT PREDICTION PIPELINE TRAINING")
                    tune_info = f"{args.tune} (sampler={tune_cfg.sampler}, pruner={tune_cfg.use_pruner})" if args.tune else "False"
                    print(f"Backbone: {model_cfg.model_name} | Head: {train_cfg.head_type} | Distributed: {dist_ctx.strategy} | Hyperparameter Tuning: {tune_info}")
                    print("================================================================================")

                model, metrics = tune_and_fit(
                    train_stories=train_stories,
                    train_points=train_points,
                    val_stories=val_stories,
                    val_points=val_points,
                    model_cfg=model_cfg,
                    train_cfg=train_cfg,
                    tuning_space=tune_cfg,
                    run_tuning=args.tune,
                    tokenizer=tokenizer,
                    dist_cfg=dist_cfg,
                    dist_ctx=dist_ctx,
                    test_stories=test_stories,
                    test_points=test_points,
                    test_data_path=args.test_data,
                )

                if dist_ctx.is_main:
                    print("================================================================================")
                    summary_msg = (
                        f"TRAINING COMPLETE | Best epoch: {metrics.get('best_epoch')} | "
                        f"Val Loss: {metrics.get('val_loss', 0.0):.4f} | "
                        f"Val MAE (points): {metrics.get('val_mae', 0.0):.4f}"
                    )
                    if train_cfg.head_type == "coral":
                        summary_msg += f" | Val MAE (rank): {metrics.get('val_mae_rank', 0.0):.4f}"
                    print(summary_msg)
                    print(f"Output dir: {model_cfg.run_dir}")
                    print(f"Checkpoint: {metrics.get('best_model_path')}")
                    print("================================================================================")

                    print_metrics("VALIDATION", metrics["validation_metrics"])
                    print_metrics("TEST", metrics["test_metrics"])
            finally:
                cleanup_distributed(dist_ctx)

        elif args.story:
            if not weights_path:
                print("[!] Error: --checkpoints <path/to/best_model.pt> is required for inference or standalone evaluation.")
                sys.exit(1)
            predictor = TransformerPredictor.from_checkpoint(weights_path)
            raw_preds, snapped_preds = predictor.predict([args.story], return_raw=True)
            print(f"\n[+] Input Story: {args.story}")
            if raw_preds is not None:
                print(f"[+] Raw Predicted Score: {raw_preds[0]:.4f}")
                print(f"[+] Predicted Story Points (Snapped): {snapped_preds[0]}")
            else:
                print(f"[+] Predicted Story Points: {snapped_preds[0]}")
            if predictor.calibration_scores:
                low, high = predictor.predict_interval([args.story])[0]
                print(f"[+] {INTERVAL_COVERAGE:.0%} Prediction Interval: {low:g} to {high:g}\n")
            else:
                print("[*] No prediction interval: this checkpoint was trained before intervals were added.\n")

        elif args.test_data:
            if not weights_path:
                print("[!] Error: --checkpoints <path/to/best_model.pt> is required for inference or standalone evaluation.")
                sys.exit(1)
            predictor = TransformerPredictor.from_checkpoint(weights_path)
            print(f"[*] Loading test data from: {args.test_data}")
            test_stories, test_points = load_dataset_file(args.test_data)
            train_points = None
            if args.train_data:
                print(f"[*] Loading reference training data from: {args.train_data}")
                _, train_points = load_dataset_file(args.train_data)
            test_eval = predictor.evaluate(test_stories, test_points, train_points)
            if predictor.calibration_scores:
                test_eval.update(predictor.evaluate_intervals(test_stories, test_points, train_points))
            print_metrics("TEST", test_eval)
            parent = os.path.dirname(os.path.abspath(weights_path))
            if os.path.basename(parent) == "checkpoints":
                run_dir = os.path.dirname(parent)
                write_test_tables(run_dir, test_eval, predictor.model_cfg, predictor.train_cfg, args.test_data)

        else:
            print("[!] Error: Specify --train (with --train-data and --val-data), --story, or --test-data.")
            sys.exit(1)
    
    elif args.command == "generate":
        print("[!] Generative pipeline is not yet implemented.")
        sys.exit(1)
    
    elif args.command == "extract":
        print("================================================================================")
        print(f"STARTING DATA EXTRACTION PIPELINE | Source: {args.source.upper()}")
        print("================================================================================")
        run_extraction_pipeline(args)

    elif args.command == "mine":
        run_mining_pipeline(args)

    elif args.command == "probe":
        print(f"[*] Loading training data from: {args.train_data}")
        train_stories, train_points = load_dataset_file(args.train_data)
        print(f"[*] Loading validation data from: {args.val_data}")
        val_stories, val_points = load_dataset_file(args.val_data)
        print(f"[*] Loading test data from: {args.test_data}")
        test_stories, test_points = load_dataset_file(args.test_data)

        model_kwargs = {k: v for k, v in {
            "model_name": args.model,
            "max_length": args.max_length,
            "num_classes": args.num_classes,
            "seed": args.seed,
            "run_dir": args.run_dir,
        }.items() if v is not None}
        model_cfg = ModelConfig(**model_kwargs)

        probe_kwargs = {k: v for k, v in {
            "backend": args.backend,
            "task_type": args.task_type,
            "pooling": args.pooling,
            "regression_loss": args.regression_loss,
            "huber_delta": args.huber_delta,
            "target_transform": args.target_transform,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "patience": args.patience,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "ridge_alpha": args.ridge_alpha,
            "max_iter": args.max_iter,
        }.items() if v is not None}
        probe_cfg = ProbingConfig(**probe_kwargs)

        print("================================================================================")
        source_label = args.checkpoints if args.checkpoints else args.model
        print(f"STARTING LAYER-WISE PROBING | Source: {source_label} | Backend: {probe_cfg.backend} | Task: {probe_cfg.task_type}")
        print("================================================================================")

        res = run_probing(
            train_stories=train_stories,
            train_points=train_points,
            val_stories=val_stories,
            val_points=val_points,
            model_cfg=model_cfg,
            probe_cfg=probe_cfg,
            test_stories=test_stories,
            test_points=test_points,
            weights_path=args.checkpoints,
            test_data_path=args.test_data,
        )

        test_by_layer = {row["layer"]: row for row in (res["test_layers"] or [])}
        for row in res["validation_layers"]:
            t_mae = test_by_layer.get(row["layer"], {}).get("mae", float("nan"))
            print(f"Layer {row['layer']:>2} ({row['stage']:<10}) | Val Loss: {row['loss']:.4f} | Val MAE: {row['mae']:.4f} | Test MAE: {t_mae:.4f}")
        print("================================================================================")
        print(f"Best layer (val MAE): {res['best_layer_by_val_mae']} | Best layer (val loss): {res['best_layer_by_val_loss']}")
        print(f"Probing output dir: {res['probing_dir']}")
        print("================================================================================")

    elif args.command == "ablate":
        training = args.mode == "training"
        if not _in_torchrun_worker():
            prepare_gpus(args, training=training)
            if args.gpus > 1:
                launch_torchrun(args.gpus, args.distributed)
                return

        dist_cfg = DistributedConfig(strategy=args.distributed or "none")
        dist_ctx = setup_distributed(dist_cfg)
        try:
            output_dir, rows = run_ablation(
                mode=args.mode,
                weights_path=args.checkpoints,
                train_data=load_dataset_file(args.train_data) if training else None,
                val_data=load_dataset_file(args.val_data),
                test_data=load_dataset_file(args.test_data),
                run_dir=args.run_dir,
                dist_cfg=dist_cfg,
                dist_ctx=dist_ctx,
            )
            if dist_ctx.is_main:
                print("================================================================================")
                print(f"{args.mode.upper()} ABLATION COMPLETE | Baseline Val MAE: {rows[0]['validation']['mae']:.4f} | Test MAE: {rows[0]['test']['mae']:.4f}")
                for row in rows[1:]:
                    ci = row["test"]["delta_mae_ci"]
                    print(f"{row['name']:<20} | Test MAE: {row['test']['mae']:.4f} | Delta: {row['test']['delta_mae']:+.4f}{f' [{ci[0]:+.4f}, {ci[1]:+.4f}]' if ci else ''} | {row['contribution']:<7} | {row['description']}")
                print(f"Ablation output dir: {output_dir}")
                print("================================================================================")
        finally:
            cleanup_distributed(dist_ctx)

    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()