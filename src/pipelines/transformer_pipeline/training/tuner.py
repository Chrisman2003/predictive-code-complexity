import random
import itertools
import torch
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import replace
from transformers import PretrainedConfig, PreTrainedTokenizerBase
from src.pipelines.transformer_pipeline.dataset.dataset import build_tokenizer, make_dataset
from src.pipelines.transformer_pipeline.models.architecture import TransformerArchitecture
from src.pipelines.transformer_pipeline.training.trainer import TransformerTrainer, fit
from src.pipelines.transformer_pipeline.config import ModelConfig, TrainingConfig, TuningSearchSpace


class HyperparameterTuner:
    """
    Two-stage tuner:
    Phase 1: Coarse Random Search over broad search space.
    Phase 2: Focused Grid Search centered around top Phase 1 candidates.
    """
    def __init__(
        self, 
        train_dataset, 
        val_dataset, 
        base_model_cfg: ModelConfig, 
        base_train_cfg: TrainingConfig,
        tuning_space: TuningSearchSpace,
        pretrained: bool = True,
        model_config: Optional[PretrainedConfig] = None,
        dist_cfg=None,
        dist_ctx=None,
    ):
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.base_model_cfg = base_model_cfg
        self.base_train_cfg = base_train_cfg
        self.tuning_space = tuning_space # Injected Search Space
        self.pretrained = pretrained
        self.model_config = model_config
        self.dist_cfg = dist_cfg
        self.dist_ctx = dist_ctx

    def sample_random_config(self, space: Dict[str, List[Any]]) -> Dict[str, Any]:
        """Samples a single random hyperparameter configuration from a search space.

        Iterates through the provided search space dictionary and selects exactly one candidate value for each hyperparameter key using the tuner's internal random number generator.

        Args:
            space (Dict[str, List[Any]]): A dictionary mapping hyperparameter names to lists of discrete permissible values.

        Returns:
            Dict[str, Any]: A finalized configuration dictionary containing exactly one randomly selected value for each hyperparameter key.
        """
        return {k: self.rng.choice(v) for k, v in space.items()}

    def execute_tuning(self, current_seed: int = 0) -> Dict[str, Any]:
        """Executes a two-phase hyperparameter optimization strategy.

        Performs an initial coarse random search over a predefined hyperparameter space, followed by a fine-grained grid search centered around the best configuration 
        discovered in the first phase. This hybrid approach efficiently explores the global parameter space before zeroing in on the optimal continuous values.

        Args:
            current_seed (int, optional): The deterministic seed for the random number generator to ensure reproducible configuration sampling.

        Returns:
            Dict[str, Any]: A dictionary containing two keys:
                - 'best_config' (Dict[str, Any]): The globally optimal hyperparameter configuration, merged with the fixed baseline parameters.
                - 'best_val_loss' (float): The corresponding lowest validation loss achieved.
        """
        self.rng = random.Random(current_seed)
        
        # Pull parameters dynamically from the dataclass
        search_space = self.tuning_space.get_search_space()
        trials = self.tuning_space.num_random_trials

        best_score = float("inf")
        best_config = None

        # =========================================================
        # PHASE 1: COARSE RANDOM SEARCH
        # =========================================================
        print(f"--- PHASE 1: Random Search ({trials} trials x seed = {current_seed}) ---")
        for i in range(trials):
            cfg = self.sample_random_config(search_space)
            score = self._evaluate_config(cfg, f"random_{i+1}", current_seed)
            print(f"Trial {i+1}/{trials} | Config: {cfg} | Val Loss: {score:.4f}")
            if score < best_score:
                best_score = score
                best_config = cfg

        # =========================================================
        # PHASE 2: FINE-Tuning GRID SEARCH
        # =========================================================
        print(f"--- PHASE 2: Focused Grid Search around Best Params ---")
        # 1. Dynamically building a tight grid around the Phase 1 winner
        grid_space = {}
        for key, best_val in best_config.items():
            if isinstance(best_val, float):
                if "lr" in key or "decay" in key:
                    # Learning rates & decay: Test exactly at, 25% lower, and 25% higher
                    grid_space[key] = [best_val * 0.75, best_val, best_val * 1.25]
                else:
                    # Dropout/Probabilities: Test exactly at, -0.05, and +0.05 (clamped to valid bounds)
                    grid_space[key] = [max(0.0, best_val - 0.05), best_val, min(1.0, best_val + 0.05)]
            else:
                # Integers (batch_size, mlp_width) & Strings: Lock them to the Phase 1 winner.
                grid_space[key] = [best_val]

        # 2. Generate all mathematical combinations (Cartesian Product)
        keys, values = zip(*grid_space.items())
        grid_combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
        grid_combinations = [g for g in grid_combinations if g != best_config]

        print(f"[*] Generated {len(grid_combinations)} new fine-tuned configurations.")

        # 3. Execute the Grid Search
        for i, grid_cfg in enumerate(grid_combinations):
            score = self._evaluate_config(grid_cfg, f"grid_{i+1}", current_seed)
            print(f"Grid Trial {i+1}/{len(grid_combinations)} | Config: {grid_cfg} | Val Loss: {score:.4f}")
            if score < best_score:
                best_score = score
                best_config = grid_cfg

        print(f"\n[+] FINAL WINNER: {best_config} (Loss: {best_score:.4f})")
        # Return the absolute best configuration mixed with the fixed constraints
        return {"best_config": best_config, "best_val_loss": best_score}

    def _evaluate_config(self, cfg: Dict[str, Any], trial_id: str, current_seed: int) -> float:
        """Evaluates a single hyperparameter configuration via a short training run.

        Merges the candidate configuration with the baseline parameters, remaps the tuning-specific epoch and patience limits, and triggers a partial training execution. 
        Upon completion, it extracts the validation loss, deletes the model from memory, and manually clears the GPU cache to prevent cumulative out-of-memory errors across 
        successive trials.

        Args:
            cfg (Dict[str, Any]): The candidate hyperparameter configuration to evaluate.
            trial_id (str): A string identifier for the trial (e.g., 'random_1' or 'grid_3') used to segregate the trial's checkpoint directory.
            current_seed (int): The deterministic seed used to initialize the model and data loaders for this specific trial.

        Returns:
            float: The lowest validation loss achieved by the model during the trial.
        """

        trial_model_cfg = replace(
            self.base_model_cfg,
            seed=current_seed,
            run_dir=f"binaries/tuning/trial_{trial_id}_seed{current_seed}"
        )

        trial_train_cfg = replace(
            self.base_train_cfg,
            epochs=self.tuning_space.tune_epochs,
            patience=self.tuning_space.tune_patience,
            **cfg
        )

        model, metrics = TransformerTrainer.run_training(
            model_cfg=trial_model_cfg,
            train_cfg=trial_train_cfg,
            train_ds=self.train_dataset,
            val_ds=self.val_dataset,
            pretrained=self.pretrained,
            model_config=self.model_config,
            dist_cfg=self.dist_cfg,
            dist_ctx=self.dist_ctx,
        )
        
        del model
        torch.cuda.empty_cache() 
        return metrics["best_val_loss"]


def tune_and_fit(
    train_stories: List[str],
    train_points: List[float],
    val_stories: List[str],
    val_points: List[float],
    model_cfg: ModelConfig,
    train_cfg: TrainingConfig,
    tuning_space: TuningSearchSpace,
    run_tuning: bool = False,
    tokenizer: Optional[PreTrainedTokenizerBase] = None,
    pretrained: bool = True,
    model_config: Optional[PretrainedConfig] = None,
    dist_cfg=None,
    dist_ctx=None,
) -> Tuple[TransformerArchitecture, Dict[str, Any]]:
    """Optionally tunes hyperparameters and trains the final model on the provided splits.

    Runs a two-phase hyperparameter search when tuning is enabled, updates `train_cfg` in-place
    with the winning hyperparameter values, and executes the final training run via `fit()`.

    Args:
        train_stories (List[str]): Training user story texts.
        train_points (List[float]): Training story point labels.
        val_stories (List[str]): Validation user story texts.
        val_points (List[float]): Validation story point labels.
        model_cfg (ModelConfig): Model and execution configuration.
        train_cfg (TrainingConfig): Training hyperparameters to use or tune (mutated in-place
            with winning values when `run_tuning=True`).
        tuning_space (TuningSearchSpace): Search space bounds and trial budget for tuning.
        run_tuning (bool, optional): Whether to run hyperparameter search before final training.
            Defaults to False.
        tokenizer (Optional[PreTrainedTokenizerBase], optional): Pre-built tokenizer to reuse.
        pretrained (bool, optional): Whether to load pretrained backbone weights. Defaults to True.
        model_config (Optional[PretrainedConfig], optional): Optional backbone config override.

    Returns:
        Tuple[TransformerArchitecture, Dict[str, Any]]: Trained model in eval mode and best-epoch
            validation metrics including `run_dir`.

    Raises:
        ValueError: If checkpoint resumption (`model_cfg.resume_path`) is combined with tuning.
    """
    if not run_tuning:
        return fit(
            train_stories=train_stories,
            train_points=train_points,
            val_stories=val_stories,
            val_points=val_points,
            model_cfg=model_cfg,
            train_cfg=train_cfg,
            tokenizer=tokenizer,
            pretrained=pretrained,
            model_config=model_config,
            dist_cfg=dist_cfg,
            dist_ctx=dist_ctx,
        )

    if model_cfg.resume_path:
        raise ValueError("--resume cannot be combined with --tune.")

    tok = tokenizer if tokenizer is not None else build_tokenizer(model_cfg.model_name)
    train_ds = make_dataset(train_stories, train_points, model_cfg, tokenizer=tok)
    val_ds = make_dataset(val_stories, val_points, model_cfg, tokenizer=tok)

    tuner = HyperparameterTuner(
        train_dataset=train_ds,
        val_dataset=val_ds,
        base_model_cfg=model_cfg,
        base_train_cfg=train_cfg,
        tuning_space=tuning_space,
        pretrained=pretrained,
        model_config=model_config,
        dist_cfg=dist_cfg,
        dist_ctx=dist_ctx,
    )
    tune_res = tuner.execute_tuning(current_seed=model_cfg.seed)

    # Update the TrainingConfig dataclass dynamically with the tuner's winning hyperparameters
    best = tune_res["best_config"]
    for key, value in best.items():
        if hasattr(train_cfg, key):
            setattr(train_cfg, key, value)

    if dist_ctx is None or dist_ctx.is_main:
        print(f"[*] Tuning finished | best val loss {tune_res['best_val_loss']:.4f} | config: {best}")
    return fit(
        train_stories=train_stories,
        train_points=train_points,
        val_stories=val_stories,
        val_points=val_points,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        tokenizer=tok,
        pretrained=pretrained,
        model_config=model_config,
        dist_cfg=dist_cfg,
        dist_ctx=dist_ctx,
    )


HyperparameterTuner.tune_and_fit = staticmethod(tune_and_fit)

