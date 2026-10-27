"""
Global Command Line Interface for Predictive Code Complexity.
Routes commands to the ranking, prediction, and generative pipelines.
"""
import argparse
import json
import os
import sys
from typing import List, Tuple, Dict
from src.dataloader.build_dataset import run_mining_pipeline

# Import pipeline runners
from src.models.ranking_pipeline.pipeline import run_ranking_pipeline
from src.models.transformer_pipeline.pipeline import TransformerPredictionPipeline
from src.models.transformer_pipeline.config import ModelConfig, TrainingConfig
from src.dataloader.extractor import run_extraction_pipeline


def print_metrics(title: str, m: Dict[str, float]) -> None:
    """Pretty-print the dict returned by StoryPointPredictionPipeline.evaluate()."""
    print(f"--- {title} (n={m['n']}) ---")
    print(f"MAE {m['mae']:.3f} | MdAE {m['mdae']:.3f} | macro-MAE {m['macro_mae']:.3f} | pred std {m['pred_std']:.3f}")
    if "baseline_median_mae" in m:
        print(f"Median baseline MAE {m['baseline_median_mae']:.3f} | Mean baseline MAE {m['baseline_mean_mae']:.3f} "
              f"| improvement vs median {m['improvement_vs_median_pct']:+.1f}% | SA {m['sa']:.1f}%")
 



def load_dataset_file(filepath: str) -> Tuple[List[str], List[float]]:
    """
    Loads user stories and target story points from a JSON or CSV file.
    Expected JSON format: [{"story": "...", "points": 3.0}, ...]
    Expected CSV columns: 'story', 'points'
    """
    if not os.path.exists(filepath):
        print(f"[!] Error: File not found at {filepath}")
        sys.exit(1)

    stories, points = [], []

    if filepath.endswith(".json") or filepath.endswith(".jsonl"):
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
            for item in data:
                stories.append(item["story"])
                points.append(float(item["points"]))

    elif filepath.endswith(".csv"):
        import pandas as pd
        df = pd.read_csv(filepath)
        stories = df["story"].astype(str).tolist()
        points = df["points"].astype(float).tolist()

    else:
        print(f"[!] Error: Unsupported file format '{filepath}'. Use .json or .csv.")
        sys.exit(1)

    return stories, points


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
    
    # NOTE: POSIX standard states to use separating long argument names with "-" --> Argpase automatically converts "-" to "_" for internal variable name separation.
    # SOURCE: https://pubs.opengroup.org/onlinepubs/9699919799/basedefs/V1_chap12.html
    # ---------------------------------------------------------
    # Core Pipeline Flags
    # ---------------------------------------------------------
    predict_parser.add_argument("--train", action="store_true", help="Trigger the training pipeline")
    predict_parser.add_argument("--train-data", type=str, help="Path to training dataset (.json, .jsonl or .csv)")
    predict_parser.add_argument("--val-data", type=str, help="Path to validation dataset (.json, .jsonl or .csv)")
    predict_parser.add_argument("--test-data", type=str, help="Optional held-out test set; evaluated ONCE after training")
    predict_parser.add_argument("--tune", action="store_true", help="Run hyperparameter tuning before training")
    predict_parser.add_argument("--tune-trials", type=int, default=6, help="Random-search trials when --tune is set")
    predict_parser.add_argument("--tune-seeds", type=int, default=2, help="Seeds averaged per tuning config")
    predict_parser.add_argument("--weights", type=str, default="binaries/story_point_model.pt", help="Path to save/load model weights")
    predict_parser.add_argument("--story", type=str, help="Single User Story text string to run inference on")

    # ---------------------------------------------------------
    # MODEL CONFIGURATION (Maps directly to ModelConfig)
    # ---------------------------------------------------------
    predict_parser.add_argument("--model", type=str, default="microsoft/codebert-base", help="Pre-trained Transformer backbone")
    predict_parser.add_argument("--num-classes", type=int, help="Number of ordinal classes (story points)")
    predict_parser.add_argument("--max-length", type=int, help="Max tokens per story")

    # Execution Context
    predict_parser.add_argument("--seed", type=int, help="Random seed for reproducibility")
    predict_parser.add_argument("--run-dir", type=str, help="Directory for checkpoints and artifacts")
    predict_parser.add_argument("--resume-path", type=str, help="Path to a checkpoint_latest.pt to resume training from")

    # ---------------------------------------------------------
    # TRAINING CONFIGURATION (Maps directly to TrainingConfig)
    # ---------------------------------------------------------
    # Structural Hyperparameters
    predict_parser.add_argument("--pooling", type=str, choices=["cls", "eos", "mean", "max"], help="Pooling over backbone outputs")
    predict_parser.add_argument("--mlp-head-width", type=int, help="Width of the hidden layer in the head")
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
    predict_parser.add_argument("--strategy", type=str, choices=["fullfreeze", "partialfreeze", "unfreeze"], help="Freezing strategy")
    predict_parser.add_argument("--unfreeze-layers-from", type=int, help="Layer index to unfreeze from (for partialfreeze)")
    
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
        weights_path = args.weights
        
        if args.train:
            if not args.train_data or not args.val_data:
                print("[!] Error: --train-data and --val-data paths are required for training.")
                sys.exit(1)
                
            # FIXED: Change args.resume to args.resume_path
            if args.resume_path and args.tune:
                print("[!] Error: --resume-path cannot be combined with --tune.")
                sys.exit(1)
 
            print(f"[*] Loading training data from: {args.train_data}")
            train_stories, train_points = load_dataset_file(args.train_data)
            
            print(f"[*] Loading validation data from: {args.val_data}")
            val_stories, val_points = load_dataset_file(args.val_data)
 
            #if args.head_type == "ordinal" and (
            #    args.target_transform != "none" or args.regression_loss or args.huber_delta is not None
            #):
            #    print("[!] --target-transform / --regression-loss / --huber-delta only apply to "
            #          "--head-type regression and are ignored.")
 
            print(f"[*] Initializing Prediction Pipeline Backbone: {args.model}") # | Head: {args.head_type}")
            pipeline = TransformerPredictionPipeline(
                model_name=args.model, max_length=args.max_length,
            )
 
            print("================================================================================")
            print("STARTING STORY POINT PREDICTION PIPELINE TRAINING")
            print(f"Backbone: {args.model} | Hyperparameter Tuning: {args.tune}")
            print("================================================================================")

            # Create configs, using argparse values only if explicitly provided
            model_kwargs = {k: v for k, v in {
                "model_name": args.model, 
                "max_length": args.max_length,
                "num_classes": args.num_classes,
                "seed": args.seed,
                "run_dir": args.run_dir, 
                "resume_path": args.resume_path,
            }.items() if v is not None}
            model_cfg = ModelConfig(**model_kwargs)

            train_kwargs = {k: v for k, v in {
                "pooling": args.pooling,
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
                "strategy": args.strategy,
                "unfreeze_layers_from": args.unfreeze_layers_from,
            }.items() if v is not None}
            train_cfg = TrainingConfig(**train_kwargs)

            metrics = pipeline.tune_and_fit(
                train_stories=train_stories,
                train_points=train_points,
                val_stories=val_stories,
                val_points=val_points,
                model_cfg=model_cfg,
                train_cfg=train_cfg,
                run_tuning=args.tune,
                tune_trials=args.tune_trials,
                tune_seeds=args.tune_seeds,
            )

            # AUTOMATIC WEIGHT SAVING ON TRAINING COMPLETION (the trainer has already restored the best epoch)
            pipeline.save_weights(weights_path)

            print("================================================================================")
            print(f"TRAINING COMPLETE | Best epoch: {metrics.get('best_epoch')} | "
                  f"Val Loss: {metrics.get('best_val_loss', 0.0):.4f} | "
                  f"Val MAE (points): {metrics.get('val_mae', 0.0):.4f} | "
                  f"Val MAE (rank): {metrics.get('val_mae_rank', 0.0):.4f}")
            print("================================================================================")
 
            print_metrics("VALIDATION", pipeline.evaluate(val_stories, val_points, train_points))
            if args.test_data:
                print(f"[*] Loading test data from: {args.test_data}")
                test_stories, test_points = load_dataset_file(args.test_data)
                print_metrics("TEST", pipeline.evaluate(test_stories, test_points, train_points))
    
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

    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()